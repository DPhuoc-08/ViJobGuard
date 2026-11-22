"""Verify and merge D3 3-reviewer OCR transcript handoff packages (#46, #118, #119)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import unicodedata
import zipfile
import zlib

from .reference_preflight import (
    index_images as _index_images,
    require_contained,
    require_new_output,
    sha256_file,
    sha256_stream_counted,
    write_new_json,
)
from .reference_review import parse_review_timestamp, valid_reviewer_name

RANGES: dict[str, tuple[int, int]] = {
    "Dat": (31, 120),
    "Khang": (121, 210),
    "Phuc": (211, 300),
}

CSV_COLUMNS: list[str] = [
    "image_id",
    "assigned_reviewer",
    "reviewer",
    "reviewed_at",
    "transcript_sha256",
    "image_sha256",
]

MAX_PACKAGE_MEMBERS = 1_000
MAX_TEXT_MEMBER_BYTES = 5 * 1024 * 1024
MAX_RETAINED_BYTES = 50 * 1024 * 1024
MAX_STREAMED_MEMBER_BYTES = 20 * 1024 * 1024
MAX_TOTAL_STREAMED_BYTES = 100 * 1024 * 1024
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_SHA256SUM_LINE_RE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_reviewer(name: str, ranges: dict[str, tuple[int, int]] = RANGES) -> str:
    if not valid_reviewer_name(name):
        raise ValueError("Assigned reviewer must be a non-empty single-line name or identifier (1–64 characters)")
    cleaned = name.strip()
    for key in ranges:
        if key.lower() == cleaned.lower():
            return key
    return cleaned


def _validate_transcript_bytes(raw: bytes, label: str) -> str:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"Transcript {label} is not valid UTF-8") from None
    if text.startswith("\ufeff"):
        raise ValueError(f"Transcript {label} must not contain a UTF-8 BOM")
    if not text.strip():
        raise ValueError(f"Transcript {label} must be non-empty after stripping whitespace")
    if not unicodedata.is_normalized("NFC", text):
        raise ValueError(f"Transcript {label} must be Unicode NFC normalized")
    return text


def _validate_archive_relpath(raw_name: str, source_label: str) -> PurePosixPath:
    if "\x00" in raw_name or "\\" in raw_name:
        raise ValueError(f"Unsafe path inside {source_label}")
    rel = PurePosixPath(raw_name)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"Unsafe path inside {source_label}")
    if _DRIVE_PREFIX_RE.match(rel.parts[0]):
        raise ValueError(f"Unsafe drive-prefixed path inside {source_label}")
    return rel


def _is_package_junk(rel: PurePosixPath) -> bool:
    return "__MACOSX" in rel.parts or rel.name.startswith("._")


@contextmanager
def _package_files(package_path: Path):
    """Index package paths and sizes, leaving member contents unopened."""
    if package_path.is_symlink():
        raise ValueError("Symlink not allowed for package path")
    if not package_path.exists():
        raise FileNotFoundError(f"Package path does not exist: {package_path}")
    if package_path.is_file():
        try:
            with zipfile.ZipFile(package_path) as archive:
                infos = archive.infolist()
                if len(infos) > MAX_PACKAGE_MEMBERS:
                    raise ValueError("Package exceeds the member count limit")
                members = {}
                for info in infos:
                    rel = _validate_archive_relpath(info.orig_filename, "zip archive")
                    if stat.S_ISLNK(info.external_attr >> 16):
                        raise ValueError("Symlink entry not allowed inside zip archive")
                    if info.is_dir() or _is_package_junk(rel):
                        continue
                    if rel in members:
                        raise ValueError("Duplicate path inside zip archive")
                    members[rel] = info

                def open_member(rel):
                    return archive.open(members[rel])

                yield {rel: info.file_size for rel, info in members.items()}, open_member
        except (zipfile.BadZipFile, UnicodeDecodeError, zlib.error, EOFError, RuntimeError):
            raise ValueError("Package ZIP archive is invalid or unreadable") from None
    elif package_path.is_dir():
        root = package_path.resolve()
        directories = [package_path]
        members = {}
        count = 0
        while directories:
            with os.scandir(directories.pop()) as entries:
                for entry in entries:
                    count += 1
                    if count > MAX_PACKAGE_MEMBERS:
                        raise ValueError("Package exceeds the member count limit")
                    path = Path(entry.path)
                    require_contained(path, root, "package directory entry")
                    if entry.is_dir(follow_symlinks=False):
                        directories.append(path)
                    elif entry.is_file(follow_symlinks=False):
                        rel = PurePosixPath(path.relative_to(package_path).as_posix())
                        if not _is_package_junk(rel):
                            members[rel] = entry.stat(follow_symlinks=False).st_size

        def open_member(rel):
            path = package_path / rel
            require_contained(path, root, "package file")
            return path.open("rb")

        yield members, open_member
    else:
        raise ValueError("Package path must be a .zip file or directory")


def _is_review_csv(rel: PurePosixPath) -> bool:
    return rel.name.lower().startswith("review_") and rel.suffix.lower() == ".csv"


def _is_checksum_manifest(rel: PurePosixPath) -> bool:
    name = rel.name.lower()
    return name.startswith("reviewed_") and name.endswith("_sha256sums")


def _read_package_text(members, open_member) -> dict[PurePosixPath, bytes]:
    retained = {}
    total = 0
    for rel, size in members.items():
        if rel.suffix.lower() != ".txt" and not _is_review_csv(rel) and not _is_checksum_manifest(rel):
            continue
        if size > MAX_TEXT_MEMBER_BYTES:
            raise ValueError("Package text member exceeds the size limit")
        remaining = MAX_RETAINED_BYTES - total
        if size > remaining:
            raise ValueError("Package exceeds the total retained text size limit")
        with open_member(rel) as handle:
            raw = handle.read(min(remaining, MAX_TEXT_MEMBER_BYTES) + 1)
        if len(raw) != size:
            raise ValueError("Package text member size changed while reading")
        retained[rel] = raw
        total += len(raw)
    return retained


def _is_valid_txt_location(rel: PurePosixPath, assigned_lower: str) -> bool:
    parents = tuple(p.lower() for p in rel.parts[:-1])
    if not parents:
        return True
    if parents == (assigned_lower,) or parents == ("reviewed", assigned_lower):
        return True
    # Cho phép tối đa 1 thư mục bọc ngoài khi giải nén/đóng gói zip (ví dụ reviewed_dat_20261120/...)
    if len(parents) == 1 and parents[0] not in {"reviewed", "dat", "khang", "phuc"}:
        return True
    if len(parents) == 2 and parents[1] == assigned_lower and parents[0] != "reviewed":
        return True
    if len(parents) == 3 and parents[1:] == ("reviewed", assigned_lower):
        return True
    return False


def _verify_sha256sums_manifest(
    manifest_rel: PurePosixPath,
    retained: dict[PurePosixPath, bytes],
    txt_paths: dict[str, PurePosixPath],
    members,
    open_member,
) -> None:
    try:
        manifest_text = retained[manifest_rel].decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("Checksum manifest is not valid UTF-8") from None
    if manifest_text.startswith("\ufeff"):
        raise ValueError("Checksum manifest must not contain a UTF-8 BOM")

    manifest_entries: dict[PurePosixPath, tuple[str, int]] = {}
    for line_no, line in enumerate(io.StringIO(manifest_text, newline=None), start=1):
        if not line.strip():
            continue
        match = _SHA256SUM_LINE_RE.fullmatch(line.rstrip("\n"))
        if not match:
            raise ValueError(f"Malformed checksum manifest line {line_no}")
        target = manifest_rel.parent / _validate_archive_relpath(match[2], "checksum manifest")
        if target in manifest_entries:
            raise ValueError(f"Duplicate entry at checksum manifest line {line_no}")
        if target not in members:
            raise ValueError(f"Checksum manifest references a missing file at line {line_no}")
        manifest_entries[target] = (match[1], line_no)

    if not manifest_entries:
        raise ValueError("Checksum manifest is empty")
    if not set(txt_paths.values()).issubset(manifest_entries):
        raise ValueError("Checksum manifest does not cover all transcript files")

    streamed_total = 0
    for target, (expected_sha, line_no) in manifest_entries.items():
        if target in retained:
            actual_sha = _sha(retained[target])
        else:
            declared_size = members[target]
            if declared_size > MAX_STREAMED_MEMBER_BYTES:
                raise ValueError("Package streamed member exceeds the size limit")
            remaining_stream = MAX_TOTAL_STREAMED_BYTES - streamed_total
            if declared_size > remaining_stream:
                raise ValueError("Package exceeds the total streamed checksum size limit")
            limit = min(MAX_STREAMED_MEMBER_BYTES, remaining_stream)
            with open_member(target) as handle:
                actual_sha, actual_size = sha256_stream_counted(handle, max_bytes=limit)
            if actual_size != declared_size:
                raise ValueError("Package streamed member size changed while reading")
            streamed_total += actual_size
        if actual_sha != expected_sha:
            raise ValueError(f"Checksum manifest line {line_no} mismatch")


def _read_part_package(part_path: Path, assigned: str) -> tuple[bytes, dict[str, bytes]]:
    assigned_lower = assigned.lower()
    target_csv = f"review_{assigned_lower}.csv"
    target_sums = f"reviewed_{assigned_lower}_sha256sums"

    with _package_files(part_path) as (members, open_member):
        retained = _read_package_text(members, open_member)
        csv_matches = []
        sums_matches = []
        txt_paths: dict[str, PurePosixPath] = {}
        for rel in retained:
            if _is_review_csv(rel):
                if rel.name.lower() != target_csv:
                    raise ValueError("Unexpected review CSV in reviewer package")
                csv_matches.append(rel)
            elif _is_checksum_manifest(rel):
                if rel.name.lower() != target_sums:
                    raise ValueError("Unexpected checksum manifest in reviewer package")
                sums_matches.append(rel)
            else:
                if not _is_valid_txt_location(rel, assigned_lower):
                    raise ValueError("Unexpected transcript path in reviewer package")
                if rel.stem in txt_paths:
                    raise ValueError("Duplicate transcript file in reviewer package")
                txt_paths[rel.stem] = rel

        if not csv_matches:
            raise ValueError(f"Missing {target_csv} in reviewer package")
        if len(csv_matches) > 1:
            raise ValueError(f"Duplicate {target_csv} in reviewer package")
        if len(sums_matches) > 1:
            raise ValueError(f"Duplicate {target_sums.upper()} in reviewer package")
        if sums_matches:
            _verify_sha256sums_manifest(sums_matches[0], retained, txt_paths, members, open_member)

        return retained[csv_matches[0]], {ident: retained[rel] for ident, rel in txt_paths.items()}


def _load_candidates(candidates_path: Path) -> dict[str, bytes]:
    with _package_files(candidates_path) as (members, open_member):
        retained = _read_package_text(members, open_member)
    cand_by_id: dict[str, bytes] = {}
    for rel, raw in retained.items():
        if rel.suffix.lower() != ".txt":
            continue
        if rel.stem in cand_by_id:
            raise ValueError("Duplicate candidate transcript")
        cand_by_id[rel.stem] = raw
    return cand_by_id


def verify_part(
    part_path: Path,
    assigned: str,
    images_dir: Path,
    *,
    id_range: tuple[int, int] | None = None,
    candidates_zip: Path | None = None,
) -> tuple[dict[str, bytes], dict]:
    """Validate a single reviewer handoff (.zip or directory) against images and CSV metadata."""
    canonical_assigned = _canonical_reviewer(assigned)
    if id_range is None:
        if canonical_assigned not in RANGES:
            raise ValueError("Unknown assigned reviewer; provide an explicit ID range")
        id_range = RANGES[canonical_assigned]
    start_id, end_id = id_range
    if start_id < 1 or end_id < start_id:
        raise ValueError("Invalid reviewer ID range")

    expected_ids = {f"real_{i:03d}" for i in range(start_id, end_id + 1)}
    csv_bytes, txt_by_id = _read_part_package(part_path, canonical_assigned)
    try:
        csv_text = csv_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("Review CSV is not valid UTF-8") from None
    if csv_text.startswith("\ufeff"):
        raise ValueError("Review CSV must not contain a UTF-8 BOM")

    reader = csv.DictReader(io.StringIO(csv_text, newline=""), strict=True)
    rows_by_id: dict[str, dict[str, str]] = {}
    try:
        if reader.fieldnames != CSV_COLUMNS:
            raise ValueError(f"Review CSV columns must be exactly {', '.join(CSV_COLUMNS)}")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Malformed CSV row at line {reader.line_num}")
            ident = row["image_id"].strip()
            if ident not in expected_ids:
                raise ValueError(f"Extra unexpected image_id in CSV at line {reader.line_num}")
            if ident in rows_by_id:
                raise ValueError(f"Duplicate image_id in CSV: {ident}")
            rows_by_id[ident] = row
    except csv.Error:
        raise ValueError(f"Malformed review CSV near line {reader.line_num}") from None

    missing_csv = sorted(expected_ids - rows_by_id.keys())
    if missing_csv:
        raise ValueError(f"Missing expected image_id in CSV: {', '.join(missing_csv)}")
    missing_txt = sorted(expected_ids - txt_by_id.keys())
    if missing_txt:
        raise ValueError(f"Missing expected transcript TXT files: {', '.join(missing_txt)}")
    if txt_by_id.keys() - expected_ids:
        raise ValueError("Extra unexpected transcript TXT files")

    images_by_id = _index_images(images_dir)
    cand_by_id = _load_candidates(candidates_zip) if candidates_zip is not None else None

    texts_by_id: dict[str, bytes] = {}
    file_reports: list[dict] = []
    reviewers: set[str] = set()
    timestamps: set[datetime] = set()
    files_with_uncertain = 0
    total_uncertain_markers = 0
    changed_from_candidates = 0

    for ident in sorted(expected_ids):
        row = rows_by_id[ident]
        if row["image_id"] != ident:
            raise ValueError(f"Row {ident}: image_id must not contain leading/trailing whitespace")

        if row["assigned_reviewer"].strip().casefold() != canonical_assigned.casefold():
            raise ValueError(f"Row {ident}: assigned_reviewer does not match the assignment")

        if not valid_reviewer_name(row["reviewer"]):
            raise ValueError(f"Row {ident}: reviewer must be non-empty and be a single-line name or identifier (1–64 characters)")
        reviewers.add(unicodedata.normalize("NFC", row["reviewer"].strip()))

        parsed_dt = parse_review_timestamp(row["reviewed_at"].strip(), ident, "reviewed_at")
        timestamps.add(parsed_dt)

        raw_txt = txt_by_id[ident]
        text = _validate_transcript_bytes(raw_txt, f"{ident}.txt")
        actual_txt_sha = _sha(raw_txt)
        if row["transcript_sha256"].strip() != actual_txt_sha:
            raise ValueError(f"Row {ident}: transcript_sha256 mismatch")

        if ident not in images_by_id:
            raise ValueError(f"Missing original image for {ident}")
        actual_img_sha = sha256_file(images_by_id[ident])
        if row["image_sha256"].strip() != actual_img_sha:
            raise ValueError(f"Row {ident}: image_sha256 mismatch")

        uncertain_count = text.count("[?]")
        if uncertain_count > 0:
            files_with_uncertain += 1
            total_uncertain_markers += uncertain_count

        item_meta: dict = {
            "image_id": ident,
            "assigned_reviewer": canonical_assigned,
            "reviewed_at": parsed_dt.isoformat(),
            "transcript_sha256": actual_txt_sha,
            "image_sha256": actual_img_sha,
            "byte_length": len(raw_txt),
            "char_length": len(text),
            "line_count": len(text.splitlines()),
            "uncertain_markers": uncertain_count,
        }

        if cand_by_id is not None:
            if ident not in cand_by_id:
                raise ValueError(f"Missing candidate transcript for {ident}")
            cand_raw = cand_by_id[ident]
            changed = raw_txt != cand_raw
            if changed:
                changed_from_candidates += 1
            item_meta["candidate_sha256"] = _sha(cand_raw)
            item_meta["changed_from_candidate"] = changed

        texts_by_id[ident] = raw_txt
        file_reports.append(item_meta)

    report: dict = {
        "assigned_reviewer": canonical_assigned,
        "part_name": part_path.name,
        "part_sha256": sha256_file(part_path) if part_path.is_file() else None,
        "csv_sha256": _sha(csv_bytes),
        "id_range": [start_id, end_id],
        "count": len(texts_by_id),
        "distinct_reviewer_count": len(reviewers),
        "unique_reviewed_at_count": len(timestamps),
        "reviewed_at_min": min(timestamps).isoformat(),
        "reviewed_at_max": max(timestamps).isoformat(),
        "files_with_uncertain": files_with_uncertain,
        "total_uncertain_markers": total_uncertain_markers,
        "changed_from_candidates": changed_from_candidates if cand_by_id is not None else None,
        "files": file_reports,
    }
    return texts_by_id, report


def _load_base_refs(
    base_refs_dir: Path,
    images_by_id: dict[str, Path],
    base_range: tuple[int, int],
) -> tuple[dict[str, bytes], list[dict], int, int]:
    if not base_refs_dir.is_dir():
        raise FileNotFoundError(f"Base references directory does not exist: {base_refs_dir}")
    start_id, end_id = base_range
    if start_id < 1 or end_id < start_id:
        raise ValueError("Invalid base reference ID range")

    expected_base_ids = {f"real_{i:03d}" for i in range(start_id, end_id + 1)}
    root = base_refs_dir.resolve()
    require_contained(base_refs_dir, root, "base references directory")
    txt_files = sorted(p for p in base_refs_dir.iterdir() if p.suffix.lower() == ".txt")
    if not txt_files:
        originals = base_refs_dir / "originals"
        require_contained(originals, root, "base originals directory")
        if originals.is_dir():
            txt_files = sorted(p for p in originals.iterdir() if p.suffix.lower() == ".txt")

    found_by_id: dict[str, Path] = {}
    for path in txt_files:
        require_contained(path, root, "base transcript")
        if not path.is_file():
            continue
        if path.stem in found_by_id:
            raise ValueError("Duplicate base transcript file")
        found_by_id[path.stem] = path

    missing_base = sorted(expected_base_ids - found_by_id.keys())
    if missing_base:
        raise ValueError(f"Missing base reference transcripts: {', '.join(missing_base)}")
    if found_by_id.keys() - expected_base_ids:
        raise ValueError("Extra unexpected base reference transcripts")

    base_texts: dict[str, bytes] = {}
    base_meta: list[dict] = []
    files_with_uncertain = 0
    total_uncertain_markers = 0

    for ident in sorted(expected_base_ids):
        require_contained(found_by_id[ident], root, f"base transcript {ident}")
        raw = found_by_id[ident].read_bytes()
        text = _validate_transcript_bytes(raw, f"{ident}.txt")
        if ident not in images_by_id:
            raise ValueError(f"Missing original image for base reference {ident}")
        img_sha = sha256_file(images_by_id[ident])
        txt_sha = _sha(raw)
        uncertain = text.count("[?]")
        if uncertain > 0:
            files_with_uncertain += 1
            total_uncertain_markers += uncertain
        base_texts[ident] = raw
        base_meta.append(
            {
                "image_id": ident,
                "transcript_sha256": txt_sha,
                "image_sha256": img_sha,
                "byte_length": len(raw),
                "char_length": len(text),
                "line_count": len(text.splitlines()),
                "uncertain_markers": uncertain,
            }
        )

    return base_texts, base_meta, files_with_uncertain, total_uncertain_markers


def merge_handoffs(
    base_refs_dir: Path,
    images_dir: Path,
    parts: dict[str, Path],
    out_dir: Path,
    *,
    base_range: tuple[int, int] = (1, 30),
    ranges: dict[str, tuple[int, int]] = RANGES,
    candidates_zip: Path | None = None,
) -> dict:
    """Verify base references and all 3 reviewer parts before writing a frozen 300-reference directory."""
    require_new_output(out_dir)

    normalized_parts: dict[str, Path] = {}
    for raw_name, path in parts.items():
        canon = _canonical_reviewer(raw_name, ranges)
        if canon in normalized_parts:
            raise ValueError("Duplicate reviewer part specified")
        normalized_parts[canon] = Path(path)

    if set(normalized_parts) != set(ranges):
        raise ValueError("Reviewer parts must match the configured assignments")

    # Kiểm tra các khoảng ID hợp lệ, không giao nhau và liên tục từ real_001
    if base_range[0] < 1 or base_range[1] < base_range[0]:
        raise ValueError("Invalid base reference ID range")
    all_nums: set[int] = set(range(base_range[0], base_range[1] + 1))
    for reviewer, (lo, hi) in ranges.items():
        _canonical_reviewer(reviewer)
        if lo < 1 or hi < lo:
            raise ValueError("Invalid reviewer ID range")
        part_nums = set(range(lo, hi + 1))
        overlap = sorted(all_nums & part_nums)
        if overlap:
            raise ValueError(
                f"Overlapping ID range for {reviewer}: real_{overlap[0]:03d}..real_{overlap[-1]:03d}"
            )
        all_nums.update(part_nums)
    max_num = max(all_nums)
    if min(all_nums) != 1 or len(all_nums) != max_num:
        missing_nums = sorted(set(range(1, max_num + 1)) - all_nums)
        sample = ", ".join(f"real_{n:03d}" for n in missing_nums[:5])
        raise ValueError(f"Non-contiguous ID ranges (gaps starting at: {sample})")

    images_by_id = _index_images(images_dir)
    base_texts, base_meta, base_uncertain_files, base_uncertain_markers = _load_base_refs(
        base_refs_dir, images_by_id, base_range
    )

    all_texts: dict[str, bytes] = dict(base_texts)
    part_reports: dict[str, dict] = {}
    reviewed_count = 0
    total_uncertain_files = base_uncertain_files
    total_uncertain_markers = base_uncertain_markers
    total_changed_from_candidates = 0 if candidates_zip is not None else None

    for reviewer, id_range in ranges.items():
        part_texts, report = verify_part(
            normalized_parts[reviewer],
            reviewer,
            images_dir,
            id_range=id_range,
            candidates_zip=candidates_zip,
        )
        all_texts.update(part_texts)
        part_reports[reviewer] = report
        reviewed_count += report["count"]
        total_uncertain_files += report["files_with_uncertain"]
        total_uncertain_markers += report["total_uncertain_markers"]
        if total_changed_from_candidates is not None and report["changed_from_candidates"] is not None:
            total_changed_from_candidates += report["changed_from_candidates"]

    verified = {item["image_id"]: item for item in base_meta}
    for part_report in part_reports.values():
        verified.update({item["image_id"]: item for item in part_report["files"]})
    inventory_rows = [
        {
            "image_id": ident,
            "image_sha256": item["image_sha256"],
            "reference_sha256": item["transcript_sha256"],
            "uncertainty_markers": item["uncertain_markers"],
        }
        for ident, item in sorted(verified.items())
    ]

    provenance: dict = {
        "decision": "D3 3-reviewer split handoff merge (#46, #118, #119)",
        "provenance_note": (
            "Reviewer authorship and timestamps are declared in each handoff CSV and bound to "
            "transcript and image SHA-256 hashes; reviewer identity is not cryptographically verified by this tool."
        ),
        "total_count": len(all_texts),
        "base_count": len(base_texts),
        "base_range": [base_range[0], base_range[1]],
        "base_policy": "preserved byte-for-byte from base_refs_dir",
        "reviewed_count": reviewed_count,
        "total_files_with_uncertain": total_uncertain_files,
        "total_uncertain_markers": total_uncertain_markers,
        "changed_from_candidates": total_changed_from_candidates,
        "parts": part_reports,
        "base_files": base_meta,
        "inventory": inventory_rows,
    }

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".reference-merge-", dir=out_dir.parent))
    try:
        originals_dir = staging / "originals"
        originals_dir.mkdir()
        for ident, raw in sorted(all_texts.items()):
            (originals_dir / f"{ident}.txt").write_bytes(raw)

        sums = "".join(f"{item['reference_sha256']}  originals/{item['image_id']}.txt\n"
                       for item in inventory_rows)
        (staging / "TRANSCRIPTS_SHA256SUMS").write_text(sums, encoding="utf-8")
        current_images = _index_images(images_dir)
        for item in inventory_rows:
            ident = item["image_id"]
            if ident not in current_images or sha256_file(current_images[ident]) != item["image_sha256"]:
                raise ValueError(f"Image changed during reference merge: {ident}")
            if sha256_file(originals_dir / f"{ident}.txt") != item["reference_sha256"]:
                raise ValueError(f"Written reference does not match the verified transcript: {ident}")
        (staging / "REFERENCE_PROVENANCE.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )

        require_new_output(out_dir)
        os.rename(staging, out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    return provenance


def _parse_kv_spec(spec: str, flag_name: str) -> tuple[str, Path]:
    name, sep, raw_path = spec.partition("=")
    if not sep or not name.strip() or not raw_path.strip():
        raise ValueError(f"{flag_name} requires REVIEWER=PATH format")
    return name.strip(), Path(raw_path.strip())


def _parse_range_numbers(raw: str) -> tuple[int, int]:
    cleaned = raw.strip().replace(":", "-")
    lo_str, sep, hi_str = cleaned.partition("-")
    if not sep:
        raise ValueError("Expected START:END or START-END range")
    try:
        lo, hi = int(lo_str), int(hi_str)
    except ValueError:
        raise ValueError("Range bounds must be integers") from None
    if lo < 1 or hi < lo:
        raise ValueError("Invalid range bounds")
    return lo, hi


def _parse_ranges_override(specs: list[str] | None) -> dict[str, tuple[int, int]]:
    if not specs:
        return dict(RANGES)
    custom: dict[str, tuple[int, int]] = {}
    for spec in specs:
        name, sep, raw_range = spec.partition("=")
        if not sep or not name.strip() or not raw_range.strip():
            raise ValueError("--range requires REVIEWER=START:END format")
        canon = _canonical_reviewer(name.strip(), RANGES)
        if canon in custom:
            raise ValueError("Duplicate --range specified for one reviewer")
        custom[canon] = _parse_range_numbers(raw_range)
    return custom


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-part",
        action="append",
        metavar="REVIEWER=PATH",
        help="Verify one or more reviewer handoff packages (e.g. Dat=path/to/reviewed_dat.zip)",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge base references and all reviewer handoff parts into a new output directory",
    )
    parser.add_argument(
        "--part",
        action="append",
        metavar="REVIEWER=PATH",
        help="Reviewer handoff package for --merge (repeat for Dat, Khang, Phuc)",
    )
    parser.add_argument("--base-refs", type=Path, help="Directory with original base reference transcripts (1..30)")
    parser.add_argument("--images", type=Path, required=True, help="Directory containing original real_XXX images")
    parser.add_argument("--candidates-zip", type=Path, help="Optional candidate transcripts .zip/dir to count edits")
    parser.add_argument("--report-out", type=Path, help="Optional JSON report path for --verify-part")
    parser.add_argument("--out", type=Path, help="New output directory for --merge")
    parser.add_argument(
        "--range",
        action="append",
        dest="ranges",
        metavar="REVIEWER=START:END",
        help="Optional custom ID range override (default: Dat=31:120, Khang=121:210, Phuc=211:300)",
    )
    parser.add_argument(
        "--base-range",
        default="1:30",
        metavar="START:END",
        help="Base reference ID range for --merge (default: 1:30)",
    )
    args = parser.parse_args(argv)

    if bool(args.verify_part) == bool(args.merge):
        parser.error("Specify exactly one mode: --verify-part REVIEWER=PATH or --merge")

    active_ranges = _parse_ranges_override(args.ranges)

    if args.verify_part:
        if args.report_out is not None:
            require_new_output(args.report_out)
        reports: list[dict] = []
        seen_reviewers: set[str] = set()
        for spec in args.verify_part:
            reviewer, part_path = _parse_kv_spec(spec, "--verify-part")
            canon = _canonical_reviewer(reviewer, active_ranges)
            if canon in seen_reviewers:
                raise ValueError("Duplicate --verify-part specified for one reviewer")
            seen_reviewers.add(canon)
            id_range = active_ranges.get(canon)
            _, report = verify_part(
                part_path,
                canon,
                args.images,
                id_range=id_range,
                candidates_zip=args.candidates_zip,
            )
            reports.append(report)
            lo, hi = report["id_range"]
            cand_msg = (
                f", changed_from_candidates={report['changed_from_candidates']}"
                if report["changed_from_candidates"] is not None
                else ""
            )
            print(
                f"Verified {report['assigned_reviewer']} (real_{lo:03d}..real_{hi:03d}): "
                f"{report['count']} transcripts, distinct_reviewers={report['distinct_reviewer_count']}, "
                f"unique_timestamps={report['unique_reviewed_at_count']} "
                f"({report['reviewed_at_min']} to {report['reviewed_at_max']}), "
                f"uncertain={report['total_uncertain_markers']} markers in {report['files_with_uncertain']} files"
                f"{cand_msg}"
            )
        if args.report_out is not None:
            payload = reports[0] if len(reports) == 1 else {"parts": {r["assigned_reviewer"]: r for r in reports}}
            write_new_json(args.report_out, payload)
        return 0

    if not args.base_refs:
        parser.error("--merge requires --base-refs")
    if not args.out:
        parser.error("--merge requires --out")
    if not args.part:
        parser.error("--merge requires --part REVIEWER=PATH for each reviewer")

    parts_map: dict[str, Path] = {}
    for spec in args.part:
        reviewer, part_path = _parse_kv_spec(spec, "--part")
        canon = _canonical_reviewer(reviewer, active_ranges)
        if canon in parts_map:
            raise ValueError("Duplicate --part specified for one reviewer")
        parts_map[canon] = part_path

    base_range = _parse_range_numbers(args.base_range)
    provenance = merge_handoffs(
        args.base_refs,
        args.images,
        parts_map,
        args.out,
        base_range=base_range,
        ranges=active_ranges,
        candidates_zip=args.candidates_zip,
    )
    print(
        f"Merged {provenance['total_count']} reference transcripts into {args.out} "
        f"({provenance['base_count']} base preserved + {provenance['reviewed_count']} reviewed across "
        f"{', '.join(provenance['parts'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
