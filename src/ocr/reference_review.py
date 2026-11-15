"""Import a declared human review into a new, fingerprinted reference version."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unicodedata

from .reference_preflight import inventory


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def import_review(review: Path, images: Path, candidates: Path, output: Path,
                  reviewer: str, expected: int = 300, legacy_count: int = 30) -> dict:
    """Validate all approvals before writing; preserve legacy references and inputs.

    Authorship is declared by the caller, not inferred from the JSON. Candidates
    must be the exact version displayed by the review page. Image hashes bind
    each approval to the original screenshot. No missing approval is invented.
    """
    if not 0 <= legacy_count < expected:
        raise ValueError("Legacy count must be smaller than the expected image count")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    original = review.read_bytes()
    document = json.loads(original)
    if not reviewer.strip() or document.get("reviewer") != reviewer:
        raise ValueError("Review author must match the declared reviewer")
    frozen = {r["image_id"]: r for r in inventory(images, candidates, expected)}
    required = {f"real_{i:03d}" for i in range(legacy_count + 1, expected + 1)}
    rows = document.get("items", [])
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError("Review items must be a list of records")
    ids = [r.get("id") for r in rows]
    if any(not isinstance(i, str) for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Review IDs must be unique strings")
    if set(ids) != required:
        raise ValueError("Review IDs must match the complete new-reference set")
    texts = {ident: (candidates / f"{ident}.txt").read_bytes()
             for ident in frozen if ident not in required}
    accepted = []
    for row in sorted(rows, key=lambda r: r["id"]):
        ident = row["id"]
        base = frozen[ident]
        if row.get("approved") is not True:
            raise ValueError(f"Human approval is missing: {ident}")
        if row.get("base_sha") != base["reference_sha256"] or row.get("current_base_sha") != base["reference_sha256"]:
            raise ValueError(f"Candidate reference changed since review: {ident}")
        if row.get("img_sha") != base["image_sha256"]:
            raise ValueError(f"Image changed since review: {ident}")
        try:
            when = datetime.fromisoformat(row["at"].replace("Z", "+00:00"))
            if when.tzinfo is None:
                raise ValueError("Missing timezone")
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError(f"Review timestamp must include a timezone: {ident}") from exc
        text = row.get("text")
        if not isinstance(text, str) or not text.strip() or text.startswith("\ufeff") or not unicodedata.is_normalized("NFC", text):
            raise ValueError(f"Approved text must be nonempty NFC without BOM: {ident}")
        raw = text.encode("utf-8")
        texts[ident] = raw
        accepted.append({"image_id": ident, "reviewed_at": row["at"],
                         "candidate_sha256": base["reference_sha256"],
                         "reference_sha256": _sha(raw), "image_sha256": base["image_sha256"],
                         "edited": raw != (candidates / f"{ident}.txt").read_bytes()})
    result = {"reviewer": reviewer, "provenance": "human review declared by caller; not independently authenticated",
              "review_export_sha256": _sha(original), "legacy_count": legacy_count,
              "legacy_policy": "copied byte-for-byte from accepted candidates; not reapproved by this export",
              "reviewed_count": len(accepted), "items": accepted}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".reference-review-", dir=output.parent))
    try:
        refs = staging / "originals"
        refs.mkdir()
        for ident, raw in sorted(texts.items()):
            (refs / f"{ident}.txt").write_bytes(raw)
        result["inventory"] = inventory(images, refs, expected)
        (staging / "REVIEW_PROVENANCE.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        sums = "".join(f"{_sha(raw)}  originals/{ident}.txt\n" for ident, raw in sorted(texts.items()))
        (staging / "TRANSCRIPTS_SHA256SUMS").write_text(sums, encoding="utf-8")
        # Recheck before rename: never replace an existing deliverable.
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        os.rename(staging, output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    result = import_review(args.review, args.images, args.candidates, args.out, args.reviewer)
    print(f"Imported {result['reviewed_count']} declared human reviews; preserved {result['legacy_count']} legacy references")


if __name__ == "__main__":
    main()
