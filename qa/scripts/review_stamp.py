"""Phát hiện kết quả chấm đã cũ (STALE). Phỏng theo IntroSE/qa/scripts/review_stamp.py.

Một kết quả chấm chỉ đúng với đúng các file nó đã chấm. `stamp` lưu SHA-256 của từng file trong bộ tài liệu ngay sau
khi chấm; `check` tính lại, file nào đổi thì lượt chấm đó STALE và phải chấm lại trước khi báo kết quả.

Dùng:
  python -m qa.scripts.review_stamp stamp <review.json> <file> [<file> ...]
  python -m qa.scripts.review_stamp check [--require <review.json> ...]
Stamp nằm ở qa-private/stamps/. Exit 0 chỉ khi không có stamp STALE và mọi review bắt buộc đều có stamp.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

from qa.scripts.common import PRIVATE

STAMPS = PRIVATE / "stamps"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stamp_path(review: Path) -> Path:
    name = review.name.replace(".verified.json", ".json")
    return STAMPS / name


def stamp(review: Path, files: list[Path]) -> int:
    if not review.exists():
        print(f"no review file {review}")
        return 1
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        print(f"REFUSED: files not found {missing}")
        return 1
    STAMPS.mkdir(parents=True, exist_ok=True)
    rec = {"review": str(review.resolve()), "stamped_at": dt.datetime.now().isoformat(timespec="seconds"),
           "files": {str(f.resolve()): sha(f) for f in files}}
    stamp_path(review).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"stamped {review.name} ({len(files)} files)")
    return 0


def check(required: list[Path]) -> int:
    bad = 0
    for sp in sorted(STAMPS.glob("*.json")):
        rec = json.loads(sp.read_text(encoding="utf-8"))
        changed = [f for f, h in rec["files"].items() if not Path(f).exists() or sha(Path(f)) != h]
        if changed:
            bad += 1
            print(f"STALE {Path(rec['review']).name}: changed since review: {changed}")
        else:
            print(f"ok    {Path(rec['review']).name}")
    for r in required:
        if not stamp_path(r).exists():
            bad += 1
            print(f"MISSING stamp for {r}")
    return 1 if bad else 0


def main(argv=None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    if a[:1] == ["stamp"] and len(a) >= 3:
        return stamp(Path(a[1]), [Path(x) for x in a[2:]])
    if a[:1] == ["check"]:
        req = [Path(a[i + 1]) for i, x in enumerate(a) if x == "--require" and i + 1 < len(a)]
        return check(req)
    print("Usage: python -m qa.scripts.review_stamp (stamp <review.json> <file>... | check [--require <review.json>...])")
    return 2


if __name__ == "__main__":
    sys.exit(main())
