"""Xác minh trích dẫn của file verdict (tầng Q-V). Phỏng theo IntroSE/qa/scripts/verify_evidence.py.

Với mỗi verdict PASS: `evidence` phải tìm thấy nguyên văn (sau norm()) trong tài liệu mà `location` gọi tên.
`location` bắt đầu bằng một khóa tài liệu khai báo ở mục `documents:` của file tiêu chí (ví dụ "REPORT §5.2").
Trích dẫn có thể cắt bằng "…" hoặc "..."; mọi đoạn ≥ 6 ký tự phải xuất hiện theo đúng thứ tự.
PASS không tìm thấy trích dẫn → đổi thành UNVERIFIED kèm `revoked`.

Kiểm schema: mỗi tiêu chí đúng một verdict; verdict ∈ {PASS, FAIL, UNVERIFIED}; UNVERIFIED phải có `checked`;
FAIL không có evidence thì phải có `checked`.

Dùng: python -m qa.scripts.verify_evidence <verdicts.json> <criteria.yaml> --doc KEY=PATH [...] [--write OUT]
  --doc ghi đè đường dẫn của một khóa tài liệu (ví dụ REPORT=qa-private/mutants/run1/report.txt).
Exit 0 chỉ khi schema đủ và không PASS nào bị hủy.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

from qa.scripts.common import REPO, load_text, norm

_cache: dict[Path, str | None] = {}


def doc_text(path: Path) -> str | None:
    if path not in _cache:
        _cache[path] = norm(load_text(path)) if path.exists() else None
    return _cache[path]


def found_in(evidence: str, path: Path) -> bool:
    t = doc_text(path)
    if t is None:
        return False
    frags = [norm(f).strip(" \"'") for f in re.split(r"…|\.\.\.", evidence)]
    frags = [f for f in frags if len(f) >= 6]
    if not frags:
        return False
    pos = 0
    for f in frags:
        i = t.find(f, pos)
        if i < 0:
            return False
        pos = i + len(f)
    return True


def resolve_docs(criteria: dict, overrides: list[str]) -> dict[str, Path]:
    docs = {k: (REPO / v) if not Path(v).is_absolute() else Path(v)
            for k, v in (criteria.get("documents") or {}).items()}
    for o in overrides:
        k, v = o.split("=", 1)
        docs[k] = Path(v).resolve()
    return docs


def verify(verdicts: list, criteria: dict, docs: dict[str, Path]):
    ids = [c["id"] for c in criteria["criteria"]]
    problems, revoked = [], []
    seen = [v.get("criterion") for v in verdicts]
    for i in ids:
        if seen.count(i) != 1:
            problems.append(f"{i}: {seen.count(i)} verdicts (expected 1)")
    for s in sorted(set(seen) - set(ids), key=str):
        problems.append(f"unknown criterion {s}")
    for v in verdicts:
        vd = v.get("verdict")
        if vd not in ("PASS", "FAIL", "UNVERIFIED"):
            problems.append(f"{v.get('criterion')}: verdict {vd!r}")
            continue
        if vd == "UNVERIFIED" and not v.get("checked"):
            problems.append(f"{v['criterion']}: UNVERIFIED without 'checked'")
        if vd == "FAIL" and not v.get("evidence") and not v.get("checked"):
            problems.append(f"{v['criterion']}: FAIL without evidence or 'checked'")
        if vd != "PASS":
            continue
        ev, loc = (v.get("evidence") or "").strip(), (v.get("location") or "").strip()
        key = loc.split()[0].rstrip(",:;") if loc else ""
        if not ev:
            why = "PASS without evidence"
        elif key not in docs:
            why = f"location must start with a document key {sorted(docs)}, got {loc!r}"
        elif not found_in(ev, docs[key]):
            why = f"evidence not found verbatim in {key} ({docs[key].name})"
        else:
            why = None
        if why:
            revoked.append((v["criterion"], why))
            v["verdict"], v["revoked"] = "UNVERIFIED", f"PASS revoked by verify_evidence.py: {why}"
    return problems, revoked


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("verdicts", type=Path)
    ap.add_argument("criteria", type=Path)
    ap.add_argument("--doc", action="append", default=[])
    ap.add_argument("--write", type=Path)
    a = ap.parse_args(argv)
    data = json.loads(a.verdicts.read_text(encoding="utf-8"))
    verdicts = data["verdicts"] if isinstance(data, dict) else data
    criteria = yaml.safe_load(a.criteria.read_text(encoding="utf-8"))
    problems, revoked = verify(verdicts, criteria, resolve_docs(criteria, a.doc))
    n = {k: sum(1 for v in verdicts if v.get("verdict") == k) for k in ("PASS", "FAIL", "UNVERIFIED")}
    print(f"criteria {len(criteria['criteria'])}, verdicts {len(verdicts)}; after verification "
          f"PASS {n['PASS']}, FAIL {n['FAIL']}, UNVERIFIED {n['UNVERIFIED']}")
    for p in problems:
        print("SCHEMA", p)
    for c, why in revoked:
        print("REVOKED", c, "-", why)
    out = a.write or a.verdicts.with_suffix(".verified.json")
    out.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)
    return 0 if not problems and not revoked else 1


if __name__ == "__main__":
    sys.exit(main())
