"""Verify and merge D3 3-reviewer OCR transcript handoff packages (#46, #118, #119)."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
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

IMAGE_SUFFIXES: set[str] = {".png", ".jpg", ".jpeg", ".webp"}
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_SHA256SUM_LINE_RE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_reviewer(name: str, ranges: dict[str, tuple[int, int]] = RANGES) -> str:
    cleaned = name.strip()
    for key in ranges:
        if key.lower() == cleaned.lower():
            return key
    return cleaned


def _validate_transcript_bytes(raw: bytes, label: str) -> str:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Transcript {label} is not valid UTF-8") from exc
    if text.startswith("\ufeff"):
        raise ValueError(f"Transcript {label} must not contain a UTF-8 BOM")
    if not text.strip():
        raise ValueError(f"Transcript {label} must be non-empty after stripping whitespace")
    if not unicodedata.is_normalized("NFC", text):
        raise ValueError(f"Transcript {label} must be Unicode NFC normalized")
    return text


def _parse_iso8601_tz(raw_value: str, ident: str) -> datetime:
    value = (raw_value or "").strip()
    if not value or ("T" not in value and "t" not in value and " " not in value):
        raise ValueError(f"Row {ident}: reviewed_at must be a full ISO-8601 timestamp with timezone, got {raw_value!r}")
    normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Row {ident}: invalid ISO-8601 reviewed_at timestamp {raw_value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"Row {ident}: reviewed_at timestamp must include a timezone offset, got {raw_value!r}")
    return parsed


def _index_images(images_dir: Path) -> dict[str, Path]:
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory does not exist: {images_dir}")
    grouped: dict[str, list[Path]] = {}
    for path in sorted(images_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            grouped.setdefault(path.stem, []).append(path)
    result: dict[str, Path] = {}
    for ident, matches in grouped.items():
        if len(matches) > 1:
            names = ", ".join(m.name for m in matches)
            raise ValueError(f"Duplicate original image files for {ident} in {images_dir}: {names}")
        result[ident] = matches[0]
    return result


def _validate_archive_relpath(raw_name: str, source_label: str) -> PurePosixPath:
    if "\x00" in raw_name or "\\" in raw_name:
        raise ValueError(f"Unsafe path inside {source_label}: {raw_name!r}")
    rel = PurePosixPath(raw_name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe path inside {source_label}: {raw_name!r}")
    if rel.parts and _DRIVE_PREFIX_RE.match(rel.parts[0]):
        raise ValueError(f"Unsafe drive-prefixed path inside {source_label}: {raw_name!r}")
    return rel


def _iter_package_files(package_path: Path) -> list[tuple[PurePosixPath, bytes]]:
    if not package_path.exists():
        raise FileNotFoundError(f"Package path does not exist: {package_path}")
    entries: list[tuple[PurePosixPath, bytes]] = []
    seen_rels: set[str] = set()
    if package_path.is_file():
        if not zipfile.is_zipfile(package_path):
            raise ValueError(f"Package file is not a valid .zip archive: {package_path}")
        with zipfile.ZipFile(package_path, "r") as zf:
            for info in zf.infolist():
                rel = _validate_archive_relpath(info.filename, "zip archive")
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"Symlink entry not allowed inside zip archive: {info.filename}")
                if info.is_dir():
                    continue
                if "__MACOSX" in rel.parts or rel.name.startswith("._"):
                    continue
                rel_key = rel.as_posix()
                if rel_key in seen_rels:
                    raise ValueError(f"Duplicate path inside zip archive: {rel_key}")
                seen_rels.add(rel_key)
                entries.append((rel, zf.read(info)))
    elif package_path.is_dir():
        root_resolved = package_path.resolve()
        for dirpath, dirnames, filenames in os.walk(package_path, followlinks=False):
            dirnames.sort()
            filenames.sort()
            current = Path(dirpath)
            for dname in dirnames:
                dpath = current / dname
                if dpath.is_symlink():
                    raise ValueError(f"Symlink not allowed inside package directory: {dpath.relative_to(package_path)}")
            for fname in filenames:
                file_path = current / fname
                if file_path.is_symlink():
                    raise ValueError(
                        f"Symlink not allowed inside package directory: {file_path.relative_to(package_path)}"
                    )
                if not file_path.is_file():
                    continue
                if not file_path.resolve().is_relative_to(root_resolved):
                    raise ValueError(f"Unsafe path escaping package directory: {file_path}")
                rel = PurePosixPath(file_path.relative_to(package_path).as_posix())
                if "__MACOSX" in rel.parts or rel.name.startswith("._"):
                    continue
                entries.append((rel, file_path.read_bytes()))
    else:
        raise ValueError(f"Package path must be a .zip file or directory: {package_path}")
    return entries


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
    manifest_raw: bytes,
    entries_by_rel: dict[str, bytes],
    txt_paths: dict[str, PurePosixPath],
) -> None:
    try:
        manifest_text = manifest_raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Checksum manifest {manifest_rel} is not valid UTF-8") from exc
    if manifest_text.startswith("\ufeff"):
        raise ValueError(f"Checksum manifest {manifest_rel} must not contain a UTF-8 BOM")

    lines = [line for line in manifest_text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Checksum manifest {manifest_rel} is empty")

    manifest_entries: dict[str, str] = {}
    for line_no, line in enumerate(lines, start=1):
        match = _SHA256SUM_LINE_RE.fullmatch(line)
        if not match:
            raise ValueError(f"Malformed line {line_no} in checksum manifest {manifest_rel}")
        expected_sha, raw_target = match.group(1), match.group(2)
        target_rel = _validate_archive_relpath(raw_target, f"checksum manifest {manifest_rel}")
        resolved_rel = (
            (manifest_rel.parent / target_rel).as_posix()
            if manifest_rel.parent != PurePosixPath(".")
            else target_rel.as_posix()
        )
        if resolved_rel in manifest_entries:
            raise ValueError(f"Duplicate entry {resolved_rel} in checksum manifest {manifest_rel}")
        manifest_entries[resolved_rel] = expected_sha

    for resolved_rel, expected_sha in manifest_entries.items():
        if resolved_rel not in entries_by_rel:
            raise ValueError(f"Checksum manifest {manifest_rel} references missing file: {resolved_rel}")
        actual_sha = _sha(entries_by_rel[resolved_rel])
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum manifest {manifest_rel} mismatch for {resolved_rel} "
                f"(expected {expected_sha}, actual {actual_sha})"
            )

    missing_from_manifest = sorted(
        p.as_posix() for p in txt_paths.values() if p.as_posix() not in manifest_entries
    )
    if missing_from_manifest:
        raise ValueError(
            f"Checksum manifest {manifest_rel} does not cover transcript files: {', '.join(missing_from_manifest)}"
        )


def _read_part_package(part_path: Path, assigned: str) -> tuple[bytes, dict[str, bytes]]:
    assigned_lower = assigned.strip().lower()
    target_csv = f"review_{assigned_lower}.csv"
    target_sums = f"reviewed_{assigned_lower}_sha256sums"
    entries = _iter_package_files(part_path)
    entries_by_rel = {rel.as_posix(): raw for rel, raw in entries}

    csv_matches: list[tuple[PurePosixPath, bytes]] = []
    sums_matches: list[tuple[PurePosixPath, bytes]] = []
    txt_by_id: dict[str, bytes] = {}
    txt_paths: dict[str, PurePosixPath] = {}

    for rel, raw in entries:
        name_lower = rel.name.lower()
        if name_lower == target_csv:
            csv_matches.append((rel, raw))
        elif name_lower.startswith("review_") and rel.suffix.lower() == ".csv":
            raise ValueError(f"Unexpected review CSV {rel} in {assigned} package (expected {target_csv})")
        elif name_lower == target_sums:
            sums_matches.append((rel, raw))
        elif name_lower.startswith("reviewed_") and name_lower.endswith("_sha256sums"):
            raise ValueError(
                f"Unexpected checksum manifest {rel} in {assigned} package (expected {target_sums.upper()})"
            )
        elif rel.suffix.lower() == ".txt":
            if not _is_valid_txt_location(rel, assigned_lower):
                raise ValueError(
                    f"Unexpected transcript path {rel} in {part_path} "
                    f"(expected directly or under reviewed/{assigned_lower}/)"
                )
            ident = rel.stem
            if ident in txt_by_id:
                raise ValueError(
                    f"Duplicate transcript file for {ident} in {part_path}: {txt_paths[ident]} and {rel}"
                )
            txt_by_id[ident] = raw
            txt_paths[ident] = rel

    if not csv_matches:
        raise ValueError(f"Missing {target_csv} in {part_path}")
    if len(csv_matches) > 1:
        paths = ", ".join(str(p) for p, _ in csv_matches)
        raise ValueError(f"Duplicate {target_csv} in {part_path}: {paths}")

    if len(sums_matches) > 1:
        paths = ", ".join(str(p) for p, _ in sums_matches)
        raise ValueError(f"Duplicate {target_sums.upper()} in {part_path}: {paths}")
    if len(sums_matches) == 1:
        _verify_sha256sums_manifest(sums_matches[0][0], sums_matches[0][1], entries_by_rel, txt_paths)

    return csv_matches[0][1], txt_by_id


def _load_candidates(candidates_path: Path) -> dict[str, bytes]:
    entries = _iter_package_files(candidates_path)
    cand_by_id: dict[str, bytes] = {}
    cand_paths: dict[str, PurePosixPath] = {}
    for rel, raw in entries:
        if rel.suffix.lower() != ".txt":
            continue
        ident = rel.stem
        if ident in cand_by_id:
            raise ValueError(
                f"Duplicate candidate transcript for {ident} in {candidates_path}: {cand_paths[ident]} and {rel}"
            )
        cand_by_id[ident] = raw
        cand_paths[ident] = rel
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
            raise ValueError(
                f"Unknown assigned reviewer {assigned!r}; expected one of {list(RANGES)} or explicit id_range"
            )
        id_range = RANGES[canonical_assigned]
    start_id, end_id = id_range
    if start_id < 1 or end_id < start_id:
        raise ValueError(f"Invalid id_range {id_range}")

    expected_ids = {f"real_{i:03d}" for i in range(start_id, end_id + 1)}
    csv_bytes, txt_by_id = _read_part_package(part_path, canonical_assigned)

    try:
        csv_text = csv_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Review CSV in {part_path} is not valid UTF-8") from exc
    if csv_text.startswith("\ufeff"):
        raise ValueError(f"Review CSV in {part_path} must not contain a UTF-8 BOM")

    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames != CSV_COLUMNS:
        raise ValueError(
            f"Review CSV columns in {part_path} must be exact {CSV_COLUMNS}, got {reader.fieldnames}"
        )

    rows: list[dict[str, str]] = []
    for line_no, row in enumerate(reader, start=2):
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"Malformed CSV row at line {line_no} in {part_path}")
        rows.append(row)

    csv_ids = [r["image_id"].strip() for r in rows]
    seen_csv: set[str] = set()
    dup_csv: list[str] = []
    for ident in csv_ids:
        if ident in seen_csv and ident not in dup_csv:
            dup_csv.append(ident)
        seen_csv.add(ident)
    if dup_csv:
        raise ValueError(f"Duplicate image_id in CSV: {', '.join(dup_csv)}")

    missing_csv = sorted(expected_ids - seen_csv)
    if missing_csv:
        raise ValueError(f"Missing expected image_id in CSV: {', '.join(missing_csv)}")
    extra_csv = sorted(seen_csv - expected_ids)
    if extra_csv:
        raise ValueError(f"Extra unexpected image_id in CSV: {', '.join(extra_csv)}")

    missing_txt = sorted(expected_ids - set(txt_by_id))
    if missing_txt:
        raise ValueError(f"Missing expected transcript TXT files: {', '.join(missing_txt)}")
    extra_txt = sorted(set(txt_by_id) - expected_ids)
    if extra_txt:
        raise ValueError(f"Extra unexpected transcript TXT files: {', '.join(extra_txt)}")

    images_by_id = _index_images(images_dir)
    cand_by_id = _load_candidates(candidates_zip) if candidates_zip is not None else None

    texts_by_id: dict[str, bytes] = {}
    file_reports: list[dict] = []
    reviewers: set[str] = set()
    raw_timestamps: set[str] = set()
    parsed_timestamps: list[tuple[datetime, str]] = []
    files_with_uncertain = 0
    total_uncertain_markers = 0
    changed_from_candidates = 0

    rows_by_id = {r["image_id"].strip(): r for r in rows}
    for ident in sorted(expected_ids):
        row = rows_by_id[ident]
        if row["image_id"] != ident:
            raise ValueError(f"Row {ident}: image_id must not contain leading/trailing whitespace")

        stored_assigned = row["assigned_reviewer"].strip()
        if stored_assigned.lower() != canonical_assigned.lower():
            raise ValueError(
                f"Row {ident}: assigned_reviewer {row['assigned_reviewer']!r} does not match expected {canonical_assigned!r}"
            )

        stored_reviewer = row["reviewer"].strip()
        if not stored_reviewer:
            raise ValueError(f"Row {ident}: reviewer must be non-empty")
        reviewers.add(stored_reviewer)

        stored_reviewed_at = row["reviewed_at"].strip()
        parsed_dt = _parse_iso8601_tz(stored_reviewed_at, ident)
        raw_timestamps.add(stored_reviewed_at)
        parsed_timestamps.append((parsed_dt.astimezone(timezone.utc), stored_reviewed_at))

        raw_txt = txt_by_id[ident]
        text = _validate_transcript_bytes(raw_txt, f"{ident}.txt")
        actual_txt_sha = _sha(raw_txt)
        csv_txt_sha = row["transcript_sha256"].strip()
        if not _HEX64_RE.fullmatch(csv_txt_sha) or csv_txt_sha != actual_txt_sha:
            raise ValueError(
                f"Row {ident}: transcript_sha256 mismatch (CSV has {csv_txt_sha!r}, actual is {actual_txt_sha!r})"
            )

        if ident not in images_by_id:
            raise ValueError(f"Missing original image for {ident} in {images_dir}")
        actual_img_sha = _sha(images_by_id[ident].read_bytes())
        csv_img_sha = row["image_sha256"].strip()
        if not _HEX64_RE.fullmatch(csv_img_sha) or csv_img_sha != actual_img_sha:
            raise ValueError(
                f"Row {ident}: image_sha256 mismatch (CSV has {csv_img_sha!r}, actual is {actual_img_sha!r})"
            )

        uncertain_count = text.count("[?]")
        if uncertain_count > 0:
            files_with_uncertain += 1
            total_uncertain_markers += uncertain_count

        item_meta: dict = {
            "image_id": ident,
            "assigned_reviewer": stored_assigned,
            "reviewer": stored_reviewer,
            "reviewed_at": stored_reviewed_at,
            "transcript_sha256": actual_txt_sha,
            "image_sha256": actual_img_sha,
            "byte_length": len(raw_txt),
            "char_length": len(text),
            "line_count": len(text.splitlines()),
            "uncertain_markers": uncertain_count,
        }

        if cand_by_id is not None:
            if ident not in cand_by_id:
                raise ValueError(f"Missing candidate transcript for {ident} in {candidates_zip}")
            cand_raw = cand_by_id[ident]
            changed = raw_txt != cand_raw
            if changed:
                changed_from_candidates += 1
            item_meta["candidate_sha256"] = _sha(cand_raw)
            item_meta["changed_from_candidate"] = changed

        texts_by_id[ident] = raw_txt
        file_reports.append(item_meta)

    min_ts = min(parsed_timestamps, key=lambda pair: pair[0])[1]
    max_ts = max(parsed_timestamps, key=lambda pair: pair[0])[1]

    report: dict = {
        "assigned_reviewer": canonical_assigned,
        "part_name": part_path.name,
        "part_sha256": _sha(part_path.read_bytes()) if part_path.is_file() else None,
        "csv_sha256": _sha(csv_bytes),
        "id_range": [start_id, end_id],
        "count": len(texts_by_id),
        "reviewers": sorted(reviewers),
        "unique_reviewed_at_count": len(raw_timestamps),
        "reviewed_at_min": min_ts,
        "reviewed_at_max": max_ts,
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
        raise ValueError(f"Invalid base_range {base_range}")

    expected_base_ids = {f"real_{i:03d}" for i in range(start_id, end_id + 1)}
    txt_files = sorted(p for p in base_refs_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
    if not txt_files and (base_refs_dir / "originals").is_dir():
        txt_files = sorted(
            p for p in (base_refs_dir / "originals").iterdir() if p.is_file() and p.suffix.lower() == ".txt"
        )

    found_by_id: dict[str, Path] = {}
    for path in txt_files:
        if path.stem in found_by_id:
            raise ValueError(f"Duplicate base transcript file for {path.stem} in {base_refs_dir}")
        found_by_id[path.stem] = path

    missing_base = sorted(expected_base_ids - set(found_by_id))
    if missing_base:
        raise ValueError(f"Missing base reference transcripts in {base_refs_dir}: {', '.join(missing_base)}")
    extra_base = sorted(set(found_by_id) - expected_base_ids)
    if extra_base:
        raise ValueError(f"Extra unexpected base reference transcripts in {base_refs_dir}: {', '.join(extra_base)}")

    base_texts: dict[str, bytes] = {}
    base_meta: list[dict] = []
    files_with_uncertain = 0
    total_uncertain_markers = 0

    for ident in sorted(expected_base_ids):
        raw = found_by_id[ident].read_bytes()
        text = _validate_transcript_bytes(raw, f"{ident}.txt")
        if ident not in images_by_id:
            raise ValueError(f"Missing original image for base reference {ident}")
        img_sha = _sha(images_by_id[ident].read_bytes())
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
    if os.path.lexists(out_dir):
        raise FileExistsError(f"Refusing to overwrite existing output path: {out_dir}")

    normalized_parts: dict[str, Path] = {}
    for raw_name, path in parts.items():
        canon = _canonical_reviewer(raw_name, ranges)
        if canon in normalized_parts:
            raise ValueError(f"Duplicate reviewer part specified for {canon}")
        normalized_parts[canon] = Path(path)

    if set(normalized_parts) != set(ranges):
        missing = sorted(set(ranges) - set(normalized_parts))
        extra = sorted(set(normalized_parts) - set(ranges))
        raise ValueError(
            f"Reviewer parts must match {sorted(ranges)} (missing={missing}, extra={extra})"
        )

    # Kiểm tra các khoảng ID hợp lệ, không giao nhau và liên tục từ real_001
    if base_range[0] < 1 or base_range[1] < base_range[0]:
        raise ValueError(f"Invalid base_range {base_range}")
    all_nums: set[int] = set(range(base_range[0], base_range[1] + 1))
    for reviewer, (lo, hi) in ranges.items():
        if lo < 1 or hi < lo:
            raise ValueError(f"Invalid ID range for {reviewer}: {(lo, hi)}")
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

    inventory_rows: list[dict] = []
    for ident in sorted(all_texts):
        raw = all_texts[ident]
        text = raw.decode("utf-8")
        inventory_rows.append(
            {
                "image_id": ident,
                "image_sha256": _sha(images_by_id[ident].read_bytes()),
                "reference_sha256": _sha(raw),
                "uncertainty_markers": text.count("[?]"),
            }
        )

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

        sums = "".join(f"{_sha(raw)}  originals/{ident}.txt\n" for ident, raw in sorted(all_texts.items()))
        (staging / "TRANSCRIPTS_SHA256SUMS").write_text(sums, encoding="utf-8")
        (staging / "REFERENCE_PROVENANCE.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )

        if os.path.lexists(out_dir):
            raise FileExistsError(f"Refusing to overwrite existing output path: {out_dir}")
        os.rename(staging, out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    return provenance


def _parse_kv_spec(spec: str, flag_name: str) -> tuple[str, Path]:
    name, sep, raw_path = spec.partition("=")
    if not sep or not name.strip() or not raw_path.strip():
        raise ValueError(f"{flag_name} requires REVIEWER=PATH format, got {spec!r}")
    return name.strip(), Path(raw_path.strip())


def _parse_range_numbers(raw: str) -> tuple[int, int]:
    cleaned = raw.strip().replace(":", "-")
    lo_str, sep, hi_str = cleaned.partition("-")
    if not sep:
        raise ValueError(f"Expected START:END or START-END range, got {raw!r}")
    lo, hi = int(lo_str), int(hi_str)
    if lo < 1 or hi < lo:
        raise ValueError(f"Invalid range bounds: {raw!r}")
    return lo, hi


def _parse_ranges_override(specs: list[str] | None) -> dict[str, tuple[int, int]]:
    if not specs:
        return dict(RANGES)
    custom: dict[str, tuple[int, int]] = {}
    for spec in specs:
        name, sep, raw_range = spec.partition("=")
        if not sep or not name.strip() or not raw_range.strip():
            raise ValueError(f"--range requires REVIEWER=START:END format, got {spec!r}")
        canon = _canonical_reviewer(name.strip(), RANGES)
        if canon in custom:
            raise ValueError(f"Duplicate --range specified for {canon}")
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
        reports: list[dict] = []
        seen_reviewers: set[str] = set()
        for spec in args.verify_part:
            reviewer, part_path = _parse_kv_spec(spec, "--verify-part")
            canon = _canonical_reviewer(reviewer, active_ranges)
            if canon in seen_reviewers:
                raise ValueError(f"Duplicate --verify-part specified for {canon}")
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
                f"{report['count']} transcripts, reviewers={report['reviewers']}, "
                f"unique_timestamps={report['unique_reviewed_at_count']} "
                f"({report['reviewed_at_min']} to {report['reviewed_at_max']}), "
                f"uncertain={report['total_uncertain_markers']} markers in {report['files_with_uncertain']} files"
                f"{cand_msg}"
            )
        if args.report_out is not None:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            payload = reports[0] if len(reports) == 1 else {"parts": {r["assigned_reviewer"]: r for r in reports}}
            args.report_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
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
            raise ValueError(f"Duplicate --part specified for {canon}")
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
