"""Unit tests for D3 3-reviewer handoff verifier and merger using synthetic fixtures only."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import traceback
import zipfile

import pytest

from src.ocr import reference_merge
from src.ocr.reference_merge import CSV_COLUMNS, main, merge_handoffs, verify_part
from src.ocr.reference_preflight import inventory as preflight_inventory

SMALL_RANGES = {
    "Dat": (3, 4),
    "Khang": (5, 6),
    "Phuc": (7, 8),
}
BASE_RANGE = (1, 2)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _build_csv_bytes(rows: list[dict[str, str]]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _make_part_rows_and_texts(
    assigned: str,
    id_range: tuple[int, int],
    images_dir: Path,
    *,
    reviewer: str | None = None,
    reviewed_at_prefix: str = "2026-11-20T10:0",
    tz_suffix: str = "+07:00",
    texts_override: dict[str, bytes] | None = None,
) -> tuple[list[dict[str, str]], dict[str, bytes]]:
    actual_reviewer = assigned if reviewer is None else reviewer
    rows: list[dict[str, str]] = []
    texts: dict[str, bytes] = {}
    for idx, num in enumerate(range(id_range[0], id_range[1] + 1)):
        ident = f"real_{num:03d}"
        raw_txt = (
            texts_override[ident]
            if texts_override and ident in texts_override
            else f"Bản chép chuẩn {ident} [?]\nDòng 2 của {assigned}\n".encode("utf-8")
        )
        img_matches = list(images_dir.glob(f"{ident}.*"))
        img_sha = _sha(img_matches[0].read_bytes())
        texts[ident] = raw_txt
        rows.append(
            {
                "image_id": ident,
                "assigned_reviewer": assigned,
                "reviewer": actual_reviewer,
                "reviewed_at": f"{reviewed_at_prefix}{idx}:00{tz_suffix}",
                "transcript_sha256": _sha(raw_txt),
                "image_sha256": img_sha,
            }
        )
    return rows, texts


def _write_part_zip(
    zip_path: Path,
    assigned: str,
    rows: list[dict[str, str]],
    texts: dict[str, bytes],
    *,
    nested: bool = True,
    csv_filename: str | None = None,
) -> Path:
    csv_name = csv_filename or f"review_{assigned.lower()}.csv"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(csv_name, _build_csv_bytes(rows))
        for ident, raw in sorted(texts.items()):
            arcname = f"reviewed/{assigned.lower()}/{ident}.txt" if nested else f"{ident}.txt"
            zf.writestr(arcname, raw)
    return zip_path


def _write_part_dir(
    dir_path: Path,
    assigned: str,
    rows: list[dict[str, str]],
    texts: dict[str, bytes],
    *,
    nested: bool = True,
    csv_filename: str | None = None,
) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    csv_name = csv_filename or f"Review_{assigned}.CSV"
    (dir_path / csv_name).write_bytes(_build_csv_bytes(rows))
    txt_root = (dir_path / "reviewed" / assigned.lower()) if nested else dir_path
    txt_root.mkdir(parents=True, exist_ok=True)
    for ident, raw in sorted(texts.items()):
        (txt_root / f"{ident}.txt").write_bytes(raw)
    return dir_path


@pytest.fixture
def synthetic_env(tmp_path: Path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    base_refs_dir = tmp_path / "base_refs"
    base_refs_dir.mkdir()
    candidates_zip = tmp_path / "candidates.zip"

    suffixes = [".png", ".jpg", ".jpeg", ".webp"]
    with zipfile.ZipFile(candidates_zip, "w") as cand_zf:
        for num in range(1, 9):
            ident = f"real_{num:03d}"
            ext = suffixes[(num - 1) % len(suffixes)]
            (images_dir / f"{ident}{ext}").write_bytes(f"synthetic-image-bytes-{num}".encode("utf-8"))
            cand_raw = f"Bản ứng viên ban đầu {ident}\n".encode("utf-8")
            cand_zf.writestr(f"originals/{ident}.txt", cand_raw)
            if BASE_RANGE[0] <= num <= BASE_RANGE[1]:
                base_raw = f"Bản gốc giữ nguyên byte {ident}\nKhông đổi\n".encode("utf-8")
                (base_refs_dir / f"{ident}.txt").write_bytes(base_raw)

    parts: dict[str, Path] = {}
    # Dat: zip package with nested reviewed/dat/real_XXX.txt; one file unchanged from candidate, one edited
    dat_cand_keep = "Bản ứng viên ban đầu real_003\n".encode("utf-8")
    dat_rows, dat_texts = _make_part_rows_and_texts(
        "Dat",
        SMALL_RANGES["Dat"],
        images_dir,
        texts_override={"real_003": dat_cand_keep},
    )
    parts["Dat"] = _write_part_zip(tmp_path / "reviewed_dat.zip", "Dat", dat_rows, dat_texts, nested=True)

    # Khang: extracted directory with case-insensitive Review_Khang.CSV and direct real_XXX.txt
    khang_rows, khang_texts = _make_part_rows_and_texts(
        "Khang",
        SMALL_RANGES["Khang"],
        images_dir,
        tz_suffix="Z",
    )
    parts["Khang"] = _write_part_dir(tmp_path / "reviewed_khang_dir", "Khang", khang_rows, khang_texts, nested=False)

    # Phuc: zip package with nested reviewed/phuc/real_XXX.txt
    phuc_rows, phuc_texts = _make_part_rows_and_texts("Phuc", SMALL_RANGES["Phuc"], images_dir)
    parts["Phuc"] = _write_part_zip(tmp_path / "reviewed_phuc.zip", "Phuc", phuc_rows, phuc_texts, nested=True)

    return {
        "tmp_path": tmp_path,
        "images_dir": images_dir,
        "base_refs_dir": base_refs_dir,
        "candidates_zip": candidates_zip,
        "parts": parts,
    }


def test_verify_part_zip_and_dir_with_candidates_diff(synthetic_env):
    images_dir = synthetic_env["images_dir"]
    candidates_zip = synthetic_env["candidates_zip"]

    dat_texts, dat_report = verify_part(
        synthetic_env["parts"]["Dat"],
        "Dat",
        images_dir,
        id_range=SMALL_RANGES["Dat"],
        candidates_zip=candidates_zip,
    )
    assert set(dat_texts) == {"real_003", "real_004"}
    assert dat_report["count"] == 2
    assert dat_report["distinct_reviewer_count"] == 1
    assert dat_report["unique_reviewed_at_count"] == 2
    assert dat_report["files_with_uncertain"] == 1
    assert dat_report["total_uncertain_markers"] == 1
    assert dat_report["changed_from_candidates"] == 1
    assert "Bản chép chuẩn" not in json.dumps(dat_report, ensure_ascii=False)

    khang_texts, khang_report = verify_part(
        synthetic_env["parts"]["Khang"],
        "Khang",
        images_dir,
        id_range=SMALL_RANGES["Khang"],
        candidates_zip=candidates_zip,
    )
    assert set(khang_texts) == {"real_005", "real_006"}
    assert khang_report["count"] == 2
    assert khang_report["changed_from_candidates"] == 2
    assert khang_report["files_with_uncertain"] == 2


def test_merge_handoffs_preserves_base_refs_and_leaks_zero_text(synthetic_env):
    tmp_path = synthetic_env["tmp_path"]
    base_refs_dir = synthetic_env["base_refs_dir"]
    images_dir = synthetic_env["images_dir"]
    parts = synthetic_env["parts"]
    out_dir = tmp_path / "merged_out"

    base_before = {p.name: p.read_bytes() for p in base_refs_dir.iterdir()}

    provenance = merge_handoffs(
        base_refs_dir,
        images_dir,
        parts,
        out_dir,
        base_range=BASE_RANGE,
        ranges=SMALL_RANGES,
        candidates_zip=synthetic_env["candidates_zip"],
    )

    assert provenance["total_count"] == 8
    assert provenance["base_count"] == 2
    assert provenance["reviewed_count"] == 6
    assert provenance["changed_from_candidates"] == 5

    # Base transcripts must be preserved byte-for-byte
    for name, raw in base_before.items():
        assert (out_dir / "originals" / name).read_bytes() == raw

    # All 8 transcripts must be written and listed in TRANSCRIPTS_SHA256SUMS
    sums_lines = (out_dir / "TRANSCRIPTS_SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert len(sums_lines) == 8
    for num in range(1, 9):
        ident = f"real_{num:03d}"
        file_path = out_dir / "originals" / f"{ident}.txt"
        assert file_path.is_file()
        expected_line = f"{_sha(file_path.read_bytes())}  originals/{ident}.txt"
        assert sums_lines[num - 1] == expected_line

    # REFERENCE_PROVENANCE.json must not leak any transcript content or local paths
    prov_raw = (out_dir / "REFERENCE_PROVENANCE.json").read_text(encoding="utf-8")
    assert "Bản chép chuẩn" not in prov_raw
    assert "Bản gốc giữ nguyên byte" not in prov_raw
    assert "Bản ứng viên ban đầu" not in prov_raw
    assert str(tmp_path) not in prov_raw
    prov_doc = json.loads(prov_raw)
    assert prov_doc["parts"]["Dat"]["part_name"] == "reviewed_dat.zip"
    assert "not cryptographically verified" in prov_doc["provenance_note"]


@pytest.mark.parametrize("target_kind", ["nonempty_dir", "empty_dir", "file", "dangling_symlink"])
def test_refuses_to_overwrite_existing_out_path(synthetic_env, target_kind: str):
    tmp_path = synthetic_env["tmp_path"]
    out_dir = tmp_path / f"existing_{target_kind}"
    if target_kind == "nonempty_dir":
        out_dir.mkdir()
        (out_dir / "keep.txt").write_text("do not touch", encoding="utf-8")
    elif target_kind == "empty_dir":
        out_dir.mkdir()
    elif target_kind == "file":
        out_dir.write_text("existing file", encoding="utf-8")
    elif target_kind == "dangling_symlink":
        os.symlink(tmp_path / "nonexistent_target", out_dir)

    with pytest.raises(FileExistsError, match="overwrite"):
        merge_handoffs(
            synthetic_env["base_refs_dir"],
            synthetic_env["images_dir"],
            synthetic_env["parts"],
            out_dir,
            base_range=BASE_RANGE,
            ranges=SMALL_RANGES,
        )
    if target_kind == "nonempty_dir":
        assert (out_dir / "keep.txt").read_text(encoding="utf-8") == "do not touch"
    elif target_kind == "file":
        assert out_dir.read_text(encoding="utf-8") == "existing file"
    elif target_kind == "dangling_symlink":
        assert out_dir.is_symlink() and not out_dir.exists()
    assert not list(tmp_path.glob(".reference-merge-*"))


@pytest.mark.parametrize(
    "case_name,match_pattern",
    [
        ("missing_id", "Missing expected image_id"),
        ("extra_id", "Extra unexpected image_id"),
        ("duplicate_id", "Duplicate image_id in CSV"),
        ("wrong_assigned", "assigned_reviewer"),
        ("blank_reviewer", "reviewer must be non-empty"),
        ("naive_reviewed_at", "timezone"),
        ("invalid_reviewed_at", "reviewed_at"),
        ("wrong_transcript_sha", "transcript_sha256 mismatch"),
        ("wrong_image_sha", "image_sha256 mismatch"),
        ("bom_transcript", "BOM"),
        ("nfd_transcript", "NFC"),
        ("empty_transcript", "non-empty"),
        ("duplicate_txt_in_zip", "Duplicate transcript file"),
        ("bad_csv_columns", "CSV columns"),
    ],
)
def test_verify_part_rejections(synthetic_env, case_name: str, match_pattern: str):
    tmp_path = synthetic_env["tmp_path"]
    images_dir = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images_dir)

    if case_name == "missing_id":
        rows.pop()
        texts.pop("real_004")
    elif case_name == "extra_id":
        extra_txt = "Bản thêm real_005\n".encode("utf-8")
        texts["real_005"] = extra_txt
        rows.append(
            {
                "image_id": "real_005",
                "assigned_reviewer": "Dat",
                "reviewer": "Dat",
                "reviewed_at": "2026-11-20T10:05:00+07:00",
                "transcript_sha256": _sha(extra_txt),
                "image_sha256": _sha((images_dir / "real_005.png").read_bytes()),
            }
        )
    elif case_name == "duplicate_id":
        rows.append(dict(rows[0]))
    elif case_name == "wrong_assigned":
        rows[0]["assigned_reviewer"] = "Khang"
    elif case_name == "blank_reviewer":
        rows[0]["reviewer"] = "   "
    elif case_name == "naive_reviewed_at":
        rows[0]["reviewed_at"] = "2026-11-20T10:00:00"
    elif case_name == "invalid_reviewed_at":
        rows[0]["reviewed_at"] = "2026-11-20"
    elif case_name == "wrong_transcript_sha":
        rows[0]["transcript_sha256"] = "0" * 64
    elif case_name == "wrong_image_sha":
        rows[0]["image_sha256"] = "f" * 64
    elif case_name == "bom_transcript":
        raw_bom = "\ufeffCó BOM\n".encode("utf-8")
        texts["real_003"] = raw_bom
        rows[0]["transcript_sha256"] = _sha(raw_bom)
    elif case_name == "nfd_transcript":
        raw_nfd = "Vie\u0323\u0302c làm\n".encode("utf-8")
        texts["real_003"] = raw_nfd
        rows[0]["transcript_sha256"] = _sha(raw_nfd)
    elif case_name == "empty_transcript":
        raw_empty = "   \n\t  ".encode("utf-8")
        texts["real_003"] = raw_empty
        rows[0]["transcript_sha256"] = _sha(raw_empty)

    bad_zip = tmp_path / f"bad_{case_name}.zip"
    if case_name == "duplicate_txt_in_zip":
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("review_dat.csv", _build_csv_bytes(rows))
            for ident, raw in texts.items():
                zf.writestr(f"reviewed/dat/{ident}.txt", raw)
            zf.writestr("real_003.txt", texts["real_003"])
    elif case_name == "bad_csv_columns":
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("review_dat.csv", b"image_id,reviewer\nreal_003,Dat\n")
            for ident, raw in texts.items():
                zf.writestr(f"reviewed/dat/{ident}.txt", raw)
    else:
        _write_part_zip(bad_zip, "Dat", rows, texts)

    with pytest.raises(ValueError, match=match_pattern):
        verify_part(bad_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])


def test_cli_verify_part_and_merge_modes(synthetic_env, capsys):
    tmp_path = synthetic_env["tmp_path"]
    images_dir = synthetic_env["images_dir"]
    base_refs_dir = synthetic_env["base_refs_dir"]
    parts = synthetic_env["parts"]
    report_json = tmp_path / "dat_report.json"
    merged_out = tmp_path / "cli_merged"

    rc1 = main(
        [
            "--verify-part",
            f"Dat={parts['Dat']}",
            "--images",
            str(images_dir),
            "--candidates-zip",
            str(synthetic_env["candidates_zip"]),
            "--report-out",
            str(report_json),
            "--range",
            "Dat=3:4",
        ]
    )
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "Verified Dat (real_003..real_004): 2 transcripts" in out1
    saved_report = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved_report["assigned_reviewer"] == "Dat"
    assert saved_report["changed_from_candidates"] == 1

    rc2 = main(
        [
            "--merge",
            "--base-refs",
            str(base_refs_dir),
            "--images",
            str(images_dir),
            "--part",
            f"Dat={parts['Dat']}",
            "--part",
            f"Khang={parts['Khang']}",
            "--part",
            f"Phuc={parts['Phuc']}",
            "--candidates-zip",
            str(synthetic_env["candidates_zip"]),
            "--base-range",
            "1:2",
            "--range",
            "Dat=3:4",
            "--range",
            "Khang=5:6",
            "--range",
            "Phuc=7:8",
            "--out",
            str(merged_out),
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Merged 8 reference transcripts" in out2
    assert (merged_out / "TRANSCRIPTS_SHA256SUMS").is_file()
    assert (merged_out / "REFERENCE_PROVENANCE.json").is_file()


@pytest.mark.parametrize(
    "bad_arcname,match_pattern",
    [
        ("../real_003.txt", "Unsafe path"),
        ("/real_003.txt", "Unsafe path"),
        ("..\\real_003.txt", "Unsafe path"),
        ("C:/review_dat.csv", "Unsafe drive-prefixed path"),
    ],
)
def test_rejects_unsafe_zip_paths(synthetic_env, bad_arcname: str, match_pattern: str):
    tmp_path = synthetic_env["tmp_path"]
    images_dir = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images_dir)
    bad_zip = tmp_path / "unsafe_path.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("review_dat.csv", _build_csv_bytes(rows))
        for ident, raw in texts.items():
            zf.writestr(f"reviewed/dat/{ident}.txt", raw)
        zf.writestr(bad_arcname, b"evil\n")

    with pytest.raises(ValueError, match=match_pattern):
        verify_part(bad_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])


def test_rejects_symlink_in_zip_and_dir(synthetic_env):
    tmp_path = synthetic_env["tmp_path"]
    images_dir = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images_dir)

    # ZIP symlink entry
    symlink_zip = tmp_path / "symlink_part.zip"
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        zf.writestr("review_dat.csv", _build_csv_bytes(rows))
        for ident, raw in texts.items():
            zf.writestr(f"reviewed/dat/{ident}.txt", raw)
        link_info = zipfile.ZipInfo("reviewed/dat/link.txt")
        link_info.external_attr = (0o120777 << 16)
        zf.writestr(link_info, b"/etc/passwd")

    with pytest.raises(ValueError, match="Symlink entry not allowed"):
        verify_part(symlink_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])

    # Directory symlink entry pointing outside package dir
    outside = tmp_path / "outside.txt"
    outside.write_text("outside secret\n", encoding="utf-8")
    part_dir = _write_part_dir(tmp_path / "dir_with_symlink", "Dat", rows, texts, nested=True)
    os.symlink(outside, part_dir / "reviewed" / "dat" / "escape.txt")

    with pytest.raises(ValueError, match="Symlink not allowed"):
        verify_part(part_dir, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])


def test_skips_macosx_junk_in_zip_and_dir(synthetic_env):
    tmp_path = synthetic_env["tmp_path"]
    images_dir = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images_dir)

    zip_path = tmp_path / "macosx_dat.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("review_dat.csv", _build_csv_bytes(rows))
        zf.writestr("__MACOSX/._review_dat.csv", b"\x00\x05\x16\x07junk")
        for ident, raw in texts.items():
            zf.writestr(f"reviewed/dat/{ident}.txt", raw)
            zf.writestr(f"reviewed/dat/._{ident}.txt", b"appledouble")

    verified_texts, report = verify_part(zip_path, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])
    assert set(verified_texts) == {"real_003", "real_004"}
    assert report["count"] == 2

    dir_path = _write_part_dir(tmp_path / "macosx_dat_dir", "Dat", rows, texts, nested=True)
    (dir_path / "__MACOSX").mkdir()
    (dir_path / "__MACOSX" / "._review_dat.csv").write_bytes(b"junk")
    (dir_path / "reviewed" / "dat" / "._real_003.txt").write_bytes(b"junk")
    verified_dir, _ = verify_part(dir_path, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])
    assert set(verified_dir) == {"real_003", "real_004"}


def test_sha256sums_manifest_valid_corrupted_foreign_and_duplicate(synthetic_env):
    tmp_path = synthetic_env["tmp_path"]
    images_dir = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images_dir)
    csv_raw = _build_csv_bytes(rows)

    valid_lines = [f"{_sha(raw)}  reviewed/dat/{ident}.txt" for ident, raw in sorted(texts.items())]
    valid_lines.append(f"{_sha(csv_raw)}  review_dat.csv")
    valid_manifest = ("\n".join(valid_lines) + "\n").encode("utf-8")

    valid_zip = tmp_path / "with_valid_sums.zip"
    with zipfile.ZipFile(valid_zip, "w") as zf:
        zf.writestr("review_dat.csv", csv_raw)
        zf.writestr("REVIEWED_DAT_SHA256SUMS", valid_manifest)
        for ident, raw in sorted(texts.items()):
            zf.writestr(f"reviewed/dat/{ident}.txt", raw)

    _, report = verify_part(valid_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])
    assert report["count"] == 2

    # Corrupted manifest digest
    corrupted_zip = tmp_path / "with_bad_sums.zip"
    with zipfile.ZipFile(corrupted_zip, "w") as zf:
        zf.writestr("review_dat.csv", csv_raw)
        zf.writestr(
            "REVIEWED_DAT_SHA256SUMS",
            (f"{'0' * 64}  reviewed/dat/real_003.txt\n{valid_lines[1]}\n").encode("utf-8"),
        )
        for ident, raw in sorted(texts.items()):
            zf.writestr(f"reviewed/dat/{ident}.txt", raw)

    with pytest.raises(ValueError, match="Checksum manifest .* mismatch"):
        verify_part(corrupted_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])

    # Foreign reviewer manifest
    foreign_zip = tmp_path / "with_foreign_sums.zip"
    with zipfile.ZipFile(foreign_zip, "w") as zf:
        zf.writestr("review_dat.csv", csv_raw)
        zf.writestr("REVIEWED_KHANG_SHA256SUMS", valid_manifest)
        for ident, raw in sorted(texts.items()):
            zf.writestr(f"reviewed/dat/{ident}.txt", raw)

    with pytest.raises(ValueError, match="Unexpected checksum manifest"):
        verify_part(foreign_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])

    # Duplicate reviewer manifest
    dup_zip = tmp_path / "with_dup_sums.zip"
    with zipfile.ZipFile(dup_zip, "w") as zf:
        zf.writestr("review_dat.csv", csv_raw)
        zf.writestr("REVIEWED_DAT_SHA256SUMS", valid_manifest)
        zf.writestr("nested/REVIEWED_DAT_SHA256SUMS", valid_manifest)
        for ident, raw in sorted(texts.items()):
            zf.writestr(f"reviewed/dat/{ident}.txt", raw)

    with pytest.raises(ValueError, match="Duplicate REVIEWED_DAT_SHA256SUMS"):
        verify_part(dup_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])


def test_additional_package_and_validation_edge_cases(synthetic_env):
    tmp_path = synthetic_env["tmp_path"]
    images_dir = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images_dir)

    # Unexpected foreign review CSV
    foreign_csv_zip = tmp_path / "foreign_csv.zip"
    with zipfile.ZipFile(foreign_csv_zip, "w") as zf:
        zf.writestr("review_dat.csv", _build_csv_bytes(rows))
        zf.writestr("review_khang.csv", _build_csv_bytes(rows))
        for ident, raw in texts.items():
            zf.writestr(f"reviewed/dat/{ident}.txt", raw)
    with pytest.raises(ValueError, match="Unexpected review CSV"):
        verify_part(foreign_csv_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])

    # Extra TXT outside expected range when CSV itself is exact
    extra_txt_zip = tmp_path / "extra_txt_only.zip"
    texts_with_extra = dict(texts)
    texts_with_extra["real_009"] = "Bản dư\n".encode("utf-8")
    _write_part_zip(extra_txt_zip, "Dat", rows, texts_with_extra)
    with pytest.raises(ValueError, match="Extra unexpected transcript TXT files"):
        verify_part(extra_txt_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])

    # Uppercase SHA-256 rejected
    upper_rows = [dict(r) for r in rows]
    upper_rows[0]["transcript_sha256"] = upper_rows[0]["transcript_sha256"].upper()
    upper_zip = _write_part_zip(tmp_path / "upper_sha.zip", "Dat", upper_rows, texts)
    with pytest.raises(ValueError, match="transcript_sha256 mismatch"):
        verify_part(upper_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])

    # CSV with UTF-8 BOM rejected
    bom_csv_zip = tmp_path / "bom_csv.zip"
    with zipfile.ZipFile(bom_csv_zip, "w") as zf:
        zf.writestr("review_dat.csv", b"\xef\xbb\xbf" + _build_csv_bytes(rows))
        for ident, raw in texts.items():
            zf.writestr(f"reviewed/dat/{ident}.txt", raw)
    with pytest.raises(ValueError, match="must not contain a UTF-8 BOM"):
        verify_part(bom_csv_zip, "Dat", images_dir, id_range=SMALL_RANGES["Dat"])

    # Missing candidate in candidates_zip rejected
    incomplete_cands = tmp_path / "incomplete_cands.zip"
    with zipfile.ZipFile(incomplete_cands, "w") as zf:
        zf.writestr("originals/real_003.txt", "Ứng viên 003\n".encode("utf-8"))
    with pytest.raises(ValueError, match="Missing candidate transcript for real_004"):
        verify_part(
            synthetic_env["parts"]["Dat"],
            "Dat",
            images_dir,
            id_range=SMALL_RANGES["Dat"],
            candidates_zip=incomplete_cands,
        )

    # Duplicate original image stems rejected
    dup_images_dir = tmp_path / "dup_images"
    dup_images_dir.mkdir()
    (dup_images_dir / "real_003.webp").write_bytes(b"img-a")
    (dup_images_dir / "real_003.png").write_bytes(b"img-b")
    with pytest.raises(ValueError, match="Duplicate original image files for real_003"):
        verify_part(synthetic_env["parts"]["Dat"], "Dat", dup_images_dir, id_range=SMALL_RANGES["Dat"])


def test_merge_atomicity_on_part_or_base_failure(synthetic_env):
    tmp_path = synthetic_env["tmp_path"]
    images_dir = synthetic_env["images_dir"]
    base_refs_dir = synthetic_env["base_refs_dir"]

    # Part 2 (Khang) fails -> out_dir and staging dirs must not exist
    bad_khang_rows, bad_khang_texts = _make_part_rows_and_texts("Khang", SMALL_RANGES["Khang"], images_dir)
    bad_khang_rows[0]["transcript_sha256"] = "0" * 64
    bad_khang_zip = _write_part_zip(tmp_path / "bad_khang.zip", "Khang", bad_khang_rows, bad_khang_texts)

    bad_parts = dict(synthetic_env["parts"])
    bad_parts["Khang"] = bad_khang_zip
    out_dir_1 = tmp_path / "atomic_fail_part"
    with pytest.raises(ValueError, match="transcript_sha256 mismatch"):
        merge_handoffs(base_refs_dir, images_dir, bad_parts, out_dir_1, base_range=BASE_RANGE, ranges=SMALL_RANGES)
    assert not out_dir_1.exists()
    assert not list(tmp_path.glob(".reference-merge-*"))

    # Base refs missing one file -> out_dir and staging dirs must not exist
    incomplete_base = tmp_path / "incomplete_base"
    incomplete_base.mkdir()
    (incomplete_base / "real_001.txt").write_text("Bản gốc 1\n", encoding="utf-8")
    out_dir_2 = tmp_path / "atomic_fail_base"
    with pytest.raises(ValueError, match="Missing base reference transcripts"):
        merge_handoffs(
            incomplete_base, images_dir, synthetic_env["parts"], out_dir_2, base_range=BASE_RANGE, ranges=SMALL_RANGES
        )
    assert not out_dir_2.exists()
    assert not list(tmp_path.glob(".reference-merge-*"))


def test_rejects_non_contiguous_ranges_and_duplicate_cli_flags(synthetic_env):
    tmp_path = synthetic_env["tmp_path"]
    gapped_ranges = {"Dat": (3, 4), "Khang": (6, 6), "Phuc": (7, 8)}
    with pytest.raises(ValueError, match="Non-contiguous ID ranges"):
        merge_handoffs(
            synthetic_env["base_refs_dir"],
            synthetic_env["images_dir"],
            synthetic_env["parts"],
            tmp_path / "gap_out",
            base_range=BASE_RANGE,
            ranges=gapped_ranges,
        )

    with pytest.raises(ValueError, match="Duplicate --range"):
        main(
            [
                "--verify-part",
                f"Dat={synthetic_env['parts']['Dat']}",
                "--images",
                str(synthetic_env["images_dir"]),
                "--range",
                "Dat=3:4",
                "--range",
                "dat=3:4",
            ]
        )

    with pytest.raises(ValueError, match="Duplicate --verify-part"):
        main(
            [
                "--verify-part",
                f"Dat={synthetic_env['parts']['Dat']}",
                "--verify-part",
                f"dat={synthetic_env['parts']['Dat']}",
                "--images",
                str(synthetic_env["images_dir"]),
                "--range",
                "Dat=3:4",
            ]
        )


def test_merged_output_compatible_with_reference_preflight(tmp_path: Path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    base_refs_dir = tmp_path / "base_refs"
    base_refs_dir.mkdir()
    suffixes = [".png", ".jpg", ".jpeg", ".webp"]
    for num in range(1, 9):
        ident = f"real_{num:03d}"
        (images_dir / f"{ident}{suffixes[(num - 1) % len(suffixes)]}").write_bytes(f"img-{num}".encode("utf-8"))
        if num <= 2:
            (base_refs_dir / f"{ident}.txt").write_text(f"Bản gốc {ident}\n", encoding="utf-8")

    parts = {}
    for name, rng in SMALL_RANGES.items():
        rows, texts = _make_part_rows_and_texts(name, rng, images_dir)
        parts[name] = _write_part_zip(tmp_path / f"{name.lower()}.zip", name, rows, texts)

    out_dir = tmp_path / "merged_preflight"
    merge_handoffs(base_refs_dir, images_dir, parts, out_dir, base_range=BASE_RANGE, ranges=SMALL_RANGES)

    inv = preflight_inventory(images_dir, out_dir / "originals", expected=8)
    assert len(inv) == 8
    assert [row["image_id"] for row in inv] == [f"real_{i:03d}" for i in range(1, 9)]


@pytest.mark.parametrize("target_kind", ["file", "directory", "dangling_symlink"])
def test_report_out_refuses_existing_paths(synthetic_env, target_kind):
    target = synthetic_env["tmp_path"] / "report.json"
    missing = target.with_suffix(".missing")
    if target_kind == "file":
        target.write_text("existing", encoding="utf-8")
    elif target_kind == "directory":
        target.mkdir()
    else:
        target.symlink_to(missing)

    with pytest.raises(FileExistsError, match="overwrite"):
        main(["--verify-part", f"Dat={synthetic_env['parts']['Dat']}", "--range", "Dat=3:4",
              "--images", str(synthetic_env["images_dir"]), "--report-out", str(target)])
    if target_kind == "file":
        assert target.read_text(encoding="utf-8") == "existing"
    elif target_kind == "dangling_symlink":
        assert target.is_symlink() and not missing.exists()
    else:
        assert target.is_dir()


def test_verified_reviewer_is_only_published_as_assignment(synthetic_env, capsys):
    root = synthetic_env["tmp_path"]
    images = synthetic_env["images_dir"]
    reviewer = "Nguyễn Thành Đạt"
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images, reviewer=reviewer)
    rows[0]["assigned_reviewer"] = "dat"
    rows[1]["reviewer"] = "Reviewer_Two"
    part = _write_part_zip(root / "review.zip", "Dat", rows, texts)
    report_out = root / "report.json"
    assert main(["--verify-part", f"dat={part}", "--images", str(images), "--range", "Dat=3:4",
                 "--report-out", str(report_out)]) == 0
    stdout = capsys.readouterr().out
    assert "distinct_reviewers=2" in stdout
    report = json.loads(report_out.read_bytes())
    assert report["assigned_reviewer"] == "Dat" and report["distinct_reviewer_count"] == 2
    assert all(item["assigned_reviewer"] == "Dat" and "reviewer" not in item for item in report["files"])

    parts = {**synthetic_env["parts"], "Dat": part}
    out = root / "merged"
    merge_handoffs(synthetic_env["base_refs_dir"], images, parts, out, base_range=BASE_RANGE, ranges=SMALL_RANGES)
    published = [stdout, json.dumps(report, ensure_ascii=False),
                 json.dumps(json.loads((out / "REFERENCE_PROVENANCE.json").read_bytes()), ensure_ascii=False)]
    assert all(reviewer not in text and "Reviewer_Two" not in text for text in published)


@pytest.mark.parametrize("reviewer", ["Name\n", "Name\r\nAnother", "Name@invalid.test", "https://name",
                                      "123456", "Name123", "---", "n" * 65])
def test_rejects_reviewers_outside_the_name_alphabet(synthetic_env, reviewer):
    images = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images, reviewer=reviewer)
    part = _write_part_zip(synthetic_env["tmp_path"] / "review.zip", "Dat", rows, texts)
    with pytest.raises(ValueError, match="reviewer must be non-empty"):
        verify_part(part, "Dat", images, id_range=SMALL_RANGES["Dat"])


@pytest.mark.parametrize("field", ["header", "image_id", "assigned_reviewer", "reviewed_at", "transcript_sha256",
                                  "image_sha256", "checksum_target", "checksum_digest", "csv_encoding", "txt_encoding"])
def test_invalid_package_diagnostics_omit_input_values(synthetic_env, field):
    token = "PRIVATECELL"
    images = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images)
    csv_raw = _build_csv_bytes(rows)
    if field == "header":
        csv_raw = csv_raw.replace(b"assigned_reviewer", token.encode(), 1)
    elif field == "csv_encoding":
        csv_raw += token.encode() + b"\xff"
    elif field == "txt_encoding":
        texts["real_003"] = token.encode() + b"\xff"
    elif not field.startswith("checksum_"):
        rows[0][field] = f"{token} timestamp" if field == "reviewed_at" else token
        csv_raw = _build_csv_bytes(rows)

    part = synthetic_env["tmp_path"] / "invalid.zip"
    digest = "f" * 64 if field == "checksum_digest" else _sha(texts["real_003"])
    with zipfile.ZipFile(part, "w") as archive:
        archive.writestr("review_dat.csv", csv_raw)
        for ident, raw in texts.items():
            archive.writestr(f"{ident}.txt", raw)
        if field == "checksum_target":
            archive.writestr("REVIEWED_DAT_SHA256SUMS", f"{digest}  {token}\n")
        elif field == "checksum_digest":
            archive.writestr("REVIEWED_DAT_SHA256SUMS",
                             f"{digest}  real_003.txt\n{_sha(texts['real_004'])}  real_004.txt\n")
    with pytest.raises(ValueError) as error:
        verify_part(part, "Dat", images, id_range=SMALL_RANGES["Dat"])
    formatted = "".join(traceback.format_exception(error.value))
    assert token not in formatted and "f" * 64 not in formatted
    assert "UnicodeDecodeError" not in formatted and "Invalid isoformat string" not in formatted


@pytest.mark.parametrize("location", ["image", "base transcript", "base originals directory"])
def test_merge_rejects_symlinks_outside_package(synthetic_env, location):
    root = synthetic_env["tmp_path"]
    images = synthetic_env["images_dir"]
    base = synthetic_env["base_refs_dir"]
    out = root / "output"
    if location == "base originals directory":
        relocated = root / "relocated"
        base.rename(relocated)
        base.mkdir()
        (base / "originals").symlink_to(relocated, target_is_directory=True)
    else:
        target = images / "real_003.jpeg" if location == "image" else base / "real_001.txt"
        outside = root / "relocated"
        target.rename(outside)
        target.symlink_to(outside)
    with pytest.raises(ValueError, match=f"Symlink not allowed for .*{location}"):
        merge_handoffs(base, images, synthetic_env["parts"], out, base_range=BASE_RANGE, ranges=SMALL_RANGES)
    assert not out.exists()


@pytest.mark.parametrize("ident", ["real_001", "real_003"])
def test_merge_refuses_image_changed_after_verification(synthetic_env, monkeypatch, ident):
    images = synthetic_env["images_dir"]
    out = synthetic_env["tmp_path"] / "output"
    original_verify = reference_merge.verify_part

    def verify_then_change(path, assigned, images_dir, **kwargs):
        result = original_verify(path, assigned, images_dir, **kwargs)
        if assigned == "Phuc":
            image, = images.glob(f"{ident}.*")
            image.write_bytes(b"changed after verification")
        return result

    monkeypatch.setattr(reference_merge, "verify_part", verify_then_change)
    with pytest.raises(ValueError, match=f"Image changed during reference merge: {ident}"):
        merge_handoffs(synthetic_env["base_refs_dir"], images, synthetic_env["parts"], out,
                       base_range=BASE_RANGE, ranges=SMALL_RANGES)
    assert not out.exists() and not list(out.parent.glob(".reference-merge-*"))


@pytest.mark.parametrize("package_kind", ["zip", "directory"])
@pytest.mark.parametrize("limit", ["member count", "text member", "total retained text"])
def test_package_limits(synthetic_env, monkeypatch, package_kind, limit):
    images = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images)
    entries = {"review_dat.csv": _build_csv_bytes(rows),
               **{f"{ident}.txt": raw for ident, raw in texts.items()}}
    if limit == "member count":
        monkeypatch.setattr(reference_merge, "MAX_PACKAGE_MEMBERS", len(entries))
        entries["unrelated.bin"] = b""
    elif limit == "text member":
        monkeypatch.setattr(reference_merge, "MAX_TEXT_MEMBER_BYTES", 1024)
        entries["too-large.txt"] = b"x" * 1025
    else:
        monkeypatch.setattr(reference_merge, "MAX_RETAINED_BYTES", sum(map(len, entries.values())) - 1)

    package = synthetic_env["tmp_path"] / "limited"
    if package_kind == "zip":
        with zipfile.ZipFile(package, "w") as archive:
            for name, raw in entries.items():
                archive.writestr(name, raw)
    else:
        package.mkdir()
        for name, raw in entries.items():
            (package / name).write_bytes(raw)
    with pytest.raises(ValueError, match=limit):
        verify_part(package, "Dat", images, id_range=SMALL_RANGES["Dat"])


def test_manifest_streams_only_referenced_nontext_members(synthetic_env, monkeypatch):
    images = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images)
    part = _write_part_zip(synthetic_env["tmp_path"] / "review.zip", "Dat", rows, texts, nested=False)
    chunk_size = 64 * 1024
    payload = b"x" * (2 * chunk_size + 1)
    with zipfile.ZipFile(part, "a") as archive:
        archive.writestr("unused.bin", payload)
        archive.writestr("checked.bin", payload)
        archive.writestr("REVIEWED_DAT_SHA256SUMS", f"{_sha(payload)}  checked.bin\n" +
                         "".join(f"{_sha(raw)}  {ident}.txt\n" for ident, raw in texts.items()))

    reads = []
    open_original = zipfile.ZipFile.open
    read_original = zipfile.ZipExtFile.read

    def inspect_open(archive, member, *args, **kwargs):
        assert member.filename != "unused.bin"
        return open_original(archive, member, *args, **kwargs)

    def inspect_read(handle, size=-1):
        if handle.name == "checked.bin":
            reads.append(size)
        return read_original(handle, size)

    monkeypatch.setattr(zipfile.ZipFile, "open", inspect_open)
    monkeypatch.setattr(zipfile.ZipExtFile, "read", inspect_read)
    _, report = verify_part(part, "Dat", images, id_range=SMALL_RANGES["Dat"])
    assert report["count"] == 2
    assert len(reads) >= 3 and set(reads) == {chunk_size}


def test_manifest_enforces_streamed_member_and_total_size_limits(synthetic_env, monkeypatch):
    images = synthetic_env["images_dir"]
    rows, texts = _make_part_rows_and_texts("Dat", SMALL_RANGES["Dat"], images)
    part = _write_part_zip(synthetic_env["tmp_path"] / "stream_limit.zip", "Dat", rows, texts, nested=False)
    payload = b"z" * 2048
    with zipfile.ZipFile(part, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("big.bin", payload)
        archive.writestr(
            "REVIEWED_DAT_SHA256SUMS",
            f"{_sha(payload)}  big.bin\n" + "".join(f"{_sha(raw)}  {ident}.txt\n" for ident, raw in texts.items()),
        )

    monkeypatch.setattr(reference_merge, "MAX_STREAMED_MEMBER_BYTES", 1024)
    with pytest.raises(ValueError, match="streamed member exceeds the size limit"):
        verify_part(part, "Dat", images, id_range=SMALL_RANGES["Dat"])

    monkeypatch.setattr(reference_merge, "MAX_STREAMED_MEMBER_BYTES", 4096)
    monkeypatch.setattr(reference_merge, "MAX_TOTAL_STREAMED_BYTES", 1024)
    with pytest.raises(ValueError, match="total streamed checksum size limit"):
        verify_part(part, "Dat", images, id_range=SMALL_RANGES["Dat"])
