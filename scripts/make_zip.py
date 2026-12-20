"""Đóng ZIP mã nguồn để nộp (#224, R4; minh chứng 2 của ml-project.md).

    python scripts/make_zip.py                  # ZIP của HEAD → dist/ViJobGuard_src_<sha>.zip
    python scripts/make_zip.py --ref main --no-preds
    python scripts/make_zip.py --list           # chỉ in danh sách file sẽ vào ZIP, không ghi gì

Nguồn file là `git archive <ref>`: chỉ file đã commit, nên data/, checkpoints/, models/, .env và mọi thứ
.gitignore chặn không bao giờ vào ZIP, kể cả khi đang nằm trong thư mục làm việc. Trên đó script lọc thêm:

- loại theo đường dẫn: data/, checkpoints/, models/, vncorenlp/, notebooks/ có output, trọng số
  (*.safetensors, *.joblib, *.pt, *.bin, *.pkl), file nén, .env;
- ảnh chỉ được nằm trong reports/ hoặc docs/ (hình biểu đồ của báo cáo); ảnh ở nơi khác bị loại vì có thể
  là ảnh chụp tin tuyển dụng chưa che;
- preds/ (id + xác suất, không có văn bản hay nhãn) được giữ để tái lập bảng không cần GPU; bỏ bằng --no-preds.

Script DỪNG, không ghi ZIP, nếu gặp: file .csv/.tsv/.json/.jsonl có cột/khóa của ViReCAX (văn bản hoặc nhãn),
hoặc chuỗi giống token (Hugging Face, GitHub, Kaggle, khóa riêng). Không tự bỏ qua những file đó: phải xóa khỏi git trước.
In ra số file, dung lượng và SHA-256 của ZIP.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = ("data/", "checkpoints/", "models/", "vncorenlp/", "dist/", "qa-private/")
EXCLUDE_SUFFIXES = {".safetensors", ".joblib", ".pt", ".pth", ".bin", ".pkl", ".ckpt", ".onnx",
                    ".zip", ".tar", ".gz", ".7z", ".parquet", ".xlsx"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
IMAGE_DIRS = ("reports/", "docs/")
# cột có văn bản hoặc nhãn của ViReCAX (docs/data_card.md, mục "Các cột"); preds/ chỉ có id + xác suất
VIRECAX_COLUMNS = {"title", "body", "benefit", "company_name", "location", "phone", "contact_name",
                   "text", "text_base", "text_orig", "label", "explanation",
                   "title_aspect", "desc_aspect", "company_aspect", "other_aspect"}
SECRET_PATTERNS = [
    ("huggingface token", re.compile(rb"\bhf_[A-Za-z0-9]{30,}")),
    ("github token", re.compile(rb"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}")),
    ("kaggle key", re.compile(rb"\"key\"\s*:\s*\"[0-9a-f]{32}\"|\bKGAT_[A-Za-z0-9]{20,}")),
    ("private key", re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]


def exclusion_reason(path: str, keep_preds: bool = True) -> str | None:
    """Lý do loại một file khỏi ZIP, hoặc None nếu giữ."""
    p = PurePosixPath(path)
    low = path.lower()
    if low.startswith(EXCLUDE_DIRS):
        return "excluded folder"
    if p.name.startswith(".env") or p.name == "kaggle.json":
        return "credentials file"
    if p.suffix.lower() in EXCLUDE_SUFFIXES:
        return "weights or archive"
    if p.suffix.lower() in IMAGE_SUFFIXES and not low.startswith(IMAGE_DIRS):
        return "image outside reports/ and docs/"
    if not keep_preds and low.startswith("preds/"):
        return "--no-preds"
    if p.suffix.lower() == ".ipynb":
        return "notebook (may hold output cells)"
    return None


def _json_keys(obj) -> set[str]:
    """Mọi khóa dict (chữ thường) trong cấu trúc JSON lồng nhau."""
    keys: set[str] = set()
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str):
                    keys.add(k.strip().lower())
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            stack.extend(x for x in cur if isinstance(x, (dict, list)))
    return keys


def blocking_problems(path: str, data: bytes) -> list[str]:
    """Vấn đề khiến script dừng hẳn (không được lọc lặng lẽ)."""
    out = []
    low = path.lower()
    if low.endswith((".csv", ".tsv")):
        header = data.split(b"\n", 1)[0].decode("utf-8-sig", errors="replace").strip().lower()
        cols = {c.strip().strip('"') for c in re.split(r"[,\t]", header)}
        hit = sorted(cols & VIRECAX_COLUMNS)
        if hit:
            out.append(f"{path}: csv has ViReCAX text/label columns {hit}")
    elif low.endswith(".json"):
        try:
            obj = json.loads(data.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            obj = None
        hit = sorted(_json_keys(obj) & VIRECAX_COLUMNS) if obj is not None else []
        if hit:
            out.append(f"{path}: json has ViReCAX text/label keys {hit}")
    elif low.endswith(".jsonl"):
        keys: set[str] = set()
        for line in data.decode("utf-8-sig", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                keys |= _json_keys(json.loads(s))
            except json.JSONDecodeError:
                continue
        hit = sorted(keys & VIRECAX_COLUMNS)
        if hit:
            out.append(f"{path}: jsonl has ViReCAX text/label keys {hit}")
    for name, pat in SECRET_PATTERNS:
        if pat.search(data):
            out.append(f"{path}: looks like a {name}")
    return out


def archive_members(ref: str) -> list[tuple[str, bytes]]:
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", ref], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        return [(m.name, tar.extractfile(m).read()) for m in tar.getmembers() if m.isfile()]


def build(members: list[tuple[str, bytes]], keep_preds: bool = True):
    keep, dropped, problems = [], [], []
    for path, data in members:
        why = exclusion_reason(path, keep_preds)
        if why:
            dropped.append((path, why))
            continue
        problems += blocking_problems(path, data)
        keep.append((path, data))
    return keep, dropped, problems


def write_zip(keep: list[tuple[str, bytes]], out: Path, prefix: str) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path, data in sorted(keep):
            info = zipfile.ZipInfo(f"{prefix}/{path}", date_time=(2026, 1, 1, 0, 0, 0))   # ngày cố định: ZIP tái lập được
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data)
    return hashlib.sha256(out.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the source ZIP for submission (#224).")
    ap.add_argument("--ref", default="HEAD", help="git ref to package (default HEAD; only committed files)")
    ap.add_argument("--no-preds", action="store_true", help="leave out preds/ (ids + probabilities)")
    ap.add_argument("--out", type=Path, help="output path (default dist/ViJobGuard_src_<sha>.zip)")
    ap.add_argument("--list", action="store_true", help="print the file list only, write nothing")
    a = ap.parse_args(argv)
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", a.ref], capture_output=True, text=True,
                         check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty and a.ref == "HEAD":
        print("warning: uncommitted changes are NOT in the ZIP (it is built from the last commit)")
    keep, dropped, problems = build(archive_members(a.ref), keep_preds=not a.no_preds)
    for path, why in dropped:
        print(f"skip  {path}  ({why})")
    if problems:
        print("\nREFUSED, nothing written. Remove these from git first:")
        for p in problems:
            print("  " + p)
        return 1
    if a.list:
        for path, _ in sorted(keep):
            print(path)
        print(f"\n{len(keep)} files would be packed, {len(dropped)} skipped")
        return 0
    out = a.out or REPO / "dist" / f"ViJobGuard_src_{sha}.zip"
    digest = write_zip(keep, out, prefix=f"ViJobGuard_{sha}")
    size = sum(len(d) for _, d in keep)
    print(f"\nwrote {out}: {len(keep)} files ({size / 2**20:.1f} MiB before compression, "
          f"{out.stat().st_size / 2**20:.1f} MiB zipped), {len(dropped)} skipped")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
