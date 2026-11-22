"""Import a declared human review into a new, fingerprinted reference version."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unicodedata

from .reference_preflight import inventory, require_contained, require_new_output


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def valid_reviewer_name(value: object) -> bool:
    """Accept a short Unicode name or identifier with at least one letter."""
    if not isinstance(value, str) or not 1 <= len(value) <= 64:
        return False
    categories = [unicodedata.category(char)[0] for char in value]
    return "L" in categories and all(
        category in {"L", "M"} or char in " .-_" for char, category in zip(value, categories)
    )


def parse_review_timestamp(value: object, ident: str, field: str) -> datetime:
    try:
        if not isinstance(value, str) or not any(sep in value for sep in ("T", "t", " ")):
            raise ValueError
        normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
        parsed = datetime.fromisoformat(normalized)
        if parsed.utcoffset() is None:
            raise ValueError
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise ValueError(f"Row {ident}: {field} must be a valid ISO-8601 timestamp with timezone") from None


def import_review(review: Path, images: Path, candidates: Path, output: Path,
                  reviewer: str, expected: int = 300, legacy_count: int = 30) -> dict:
    """Validate all approvals before writing; preserve legacy references and inputs.

    Authorship is declared by the caller, not inferred from the JSON. Candidates
    must be the exact version displayed by the review page. Image hashes bind
    each approval to the original screenshot. No missing approval is invented.
    """
    if not 0 <= legacy_count < expected:
        raise ValueError("Legacy count must be smaller than the expected image count")
    require_new_output(output)
    original = review.read_bytes()
    try:
        document = json.loads(original)
    except (ValueError, RecursionError):
        raise ValueError("Review export must be valid JSON") from None
    if not valid_reviewer_name(reviewer):
        raise ValueError("Declared reviewer must be a non-empty single-line name or identifier (1–64 characters)")
    if not isinstance(document, dict) or document.get("reviewer") != reviewer:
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
    texts = {}
    candidate_root = candidates.resolve()
    for ident in sorted(set(frozen) - required):
        path = candidates / f"{ident}.txt"
        require_contained(path, candidate_root, f"candidate transcript {ident}")
        raw = path.read_bytes()
        if _sha(raw) != frozen[ident]["reference_sha256"]:
            raise ValueError(f"Legacy reference changed during import: {ident}")
        texts[ident] = raw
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
        when = parse_review_timestamp(row.get("at"), ident, "review timestamp")
        text = row.get("text")
        if not isinstance(text, str) or not text.strip() or text.startswith("\ufeff") or not unicodedata.is_normalized("NFC", text):
            raise ValueError(f"Approved text must be nonempty NFC without BOM: {ident}")
        try:
            raw = text.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"Approved text must be valid UTF-8: {ident}") from None
        texts[ident] = raw
        approved_sha = _sha(raw)
        accepted.append({"image_id": ident, "reviewed_at": when.isoformat(),
                         "candidate_sha256": base["reference_sha256"],
                         "reference_sha256": approved_sha, "image_sha256": base["image_sha256"],
                         "edited": approved_sha != base["reference_sha256"]})
    result = {"distinct_reviewer_count": 1,
              "provenance": "human review declared by caller; not independently authenticated",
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
        approved_by_id = {item["image_id"]: item for item in accepted}
        result["inventory"] = inventory(images, refs, expected)
        for item in result["inventory"]:
            ident = item["image_id"]
            approved = approved_by_id.get(ident, frozen[ident])
            if item["image_sha256"] != approved["image_sha256"]:
                raise ValueError(f"Image changed during review import: {ident}")
            if item["reference_sha256"] != approved["reference_sha256"]:
                raise ValueError(f"Written reference does not match the verified approval: {ident}")
        (staging / "REVIEW_PROVENANCE.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        sums = "".join(f"{item['reference_sha256']}  originals/{item['image_id']}.txt\n"
                       for item in result["inventory"])
        (staging / "TRANSCRIPTS_SHA256SUMS").write_text(sums, encoding="utf-8")
        require_new_output(output)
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
