"""Tóm tắt kết quả chấm. Agent phải dán nguyên văn output của script này, không tự diễn đạt lại (qa/README.md §1).

Thứ tự luôn là FAIL → UNVERIFIED → PASS, để vấn đề không bị chìm dưới các mục đạt.

Dùng: python -m qa.scripts.summarize <file.json> [<file.json> ...]
  Nhận file của mech_check (kind=mech) hoặc file verdict đã qua verify_evidence (danh sách verdict).
"""
from __future__ import annotations

import json
import sys
from collections import Counter

ORDER = {"FAIL": 0, "UNVERIFIED": 1, "PASS": 2}


def summarize_mech(out: dict, max_items: int = 15) -> str:
    checks = sorted(out["checks"], key=lambda c: ORDER.get(c["status"], -1))
    n = Counter(c["status"] for c in checks)
    g = out.get("git", {})
    head = (f"MECH CHECK {out['run_at']} on {g.get('branch')}@{(g.get('sha') or '')[:7]}"
            f"{' (DIRTY working tree)' if g.get('dirty') else ''}: "
            f"FAIL {n['FAIL']}, UNVERIFIED {n['UNVERIFIED']}, PASS {n['PASS']}")
    lines = [head]
    for c in checks:
        lines.append(f"[{c['status']}] {c['id']}: {c['detail']}")
        for it in c["items"][:max_items]:
            lines.append(f"    - {it}")
        if len(c["items"]) > max_items:
            lines.append(f"    … {len(c['items']) - max_items} more in the JSON file")
    return "\n".join(lines)


def summarize_verdicts(verdicts: list, name: str) -> str:
    vs = sorted(verdicts, key=lambda v: ORDER.get(v.get("verdict"), -1))
    n = Counter(v.get("verdict") for v in vs)
    lines = [f"VERDICTS {name}: FAIL {n['FAIL']}, UNVERIFIED {n['UNVERIFIED']}, PASS {n['PASS']} "
             f"(total {len(vs)})"]
    for v in vs:
        why = v.get("revoked") or v.get("checked") or v.get("evidence") or ""
        lines.append(f"[{v.get('verdict')}] {v.get('criterion')}: {why[:200]}")
    return "\n".join(lines)


def main(argv=None) -> int:
    paths = argv if argv is not None else sys.argv[1:]
    if not paths:
        print("Usage: python -m qa.scripts.summarize <file.json> [<file.json> ...]")
        return 2
    for p in paths:
        data = json.load(open(p, encoding="utf-8"))
        if isinstance(data, dict) and data.get("kind") == "mech":
            print(summarize_mech(data))
        else:
            vs = data["verdicts"] if isinstance(data, dict) else data
            print(summarize_verdicts(vs, p))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
