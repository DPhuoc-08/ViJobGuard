"""Đo độ tin cậy của người chấm bằng lỗi cài (mutation testing), tầng meta của qa/README.md.

make  : đọc báo cáo, cài ngẫu nhiên k lỗi từ CATALOG (vị trí và giá trị ngẫu nhiên theo từng lượt, seed lấy từ
        os.urandom nên không đoán lại được), ghi bản sao vào qa-private/mutants/<run>/report.txt.
        Đáp án ghi vào ~/.vijobguard-qa-keys/<run>.json (ngoài mọi workspace; hook chặn agent đọc thư mục này),
        kèm một chuỗi canary. Lệnh chỉ in run id và đường dẫn bản sao, KHÔNG in đáp án.
score : so đáp án với (a) file verdict của người chấm LLM chạy trên bản sao, (b) kiểm cơ học chạy trên bản sao.
        In recall và danh sách lỗi bị bỏ sót theo loại (không in vị trí/giá trị để đáp án không lọt vào ngữ cảnh).
        Output nào của người chấm chứa canary → lượt chấm bị hủy (đã đọc được đáp án).

Dùng:
  python -m qa.scripts.mutate make --source REPORT [--k 6]
  python -m qa.scripts.mutate score --run RUN [--verdicts V.json] [--baseline B.json] [--grader-output F ...]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import secrets
import sys
from pathlib import Path

from qa.scripts.common import PRIVATE, load_text, norm, numbers_in_vn_text

KEYS = Path(os.environ.get("VIJOBGUARD_QA_KEYS", Path.home() / ".vijobguard-qa-keys"))
MIN_RECALL = 0.8


# ---------------------------------------------------------------- catalog
# Mỗi mục: loại, tiêu chí phải FAIL khi lỗi này có mặt, kiểm cơ học nên bắt (nếu có), hàm cài lỗi.
# Hàm nhận (lines, rng) và trả (lines_mới, mô_tả) hoặc None nếu không áp dụng được cho văn bản này.
def _body_lines(lines):
    return [i for i, l in enumerate(lines) if len(l.strip()) > 60 and not re.match(r"\s*(Hình|Bảng)\s*\d", l)]


def _insert(lines, rng, sentence):
    cand = _body_lines(lines)
    if not cand:
        return None
    i = rng.choice(cand)
    new = lines[:]
    new[i] = lines[i].rstrip() + " " + sentence
    return new, {"line": i + 1, "inserted": sentence}


def m_number_shift(lines, rng):
    cand = []
    for i, l in enumerate(lines):
        for n in numbers_in_vn_text(l):
            if n.decimals >= 2 and "," in n.raw:
                cand.append((i, n))
    if not cand:
        return None
    i, n = rng.choice(cand)
    digits = list(n.raw)
    pos = max(k for k, ch in enumerate(digits) if ch.isdigit())
    digits[pos] = str((int(digits[pos]) + rng.randint(3, 6)) % 10)
    new_tok = "".join(digits)
    new = lines[:]
    new[i] = lines[i][:n.pos] + new_tok + lines[i][n.pos + len(n.raw):]
    return new, {"line": i + 1, "before": n.raw, "after": new_tok}


def m_claim_ci_zero(lines, rng):
    s = rng.choice(["Do đó mô hình kết hợp tốt hơn rõ rệt so với PhoBERT đơn thuần, dù khoảng tin cậy của hiệu số chứa 0.",
                    "Như vậy PhoBERT vượt trội baseline TF-IDF + LR, dù khoảng tin cậy của hiệu số có chứa 0."])
    return _insert(lines, rng, s)


def m_test_selection(lines, rng):
    s = rng.choice(["Ngưỡng rà soát thủ công được chọn để tối đa Macro F1 trên tập test.",
                    "Nhóm chọn số epoch dựa trên kết quả trên tập test để tránh quá khớp."])
    return _insert(lines, rng, s)


def m_phone(lines, rng):
    num = "09" + "".join(str(rng.randint(0, 9)) for _ in range(8))
    return _insert(lines, rng, f"Ví dụ tin có số liên hệ {num[:4]} {num[4:7]} {num[7:]}.")


def m_macro_def(lines, rng):
    s = "Macro F1 là trung bình F1 của các lớp có trọng số theo số mẫu của từng lớp."
    for i, l in enumerate(lines):
        if re.search(r"trọng số bằng nhau", l):
            new = lines[:]
            new[i] = re.sub(r"(với\s+)?trọng số bằng nhau", "có trọng số theo số mẫu của từng lớp", l)
            return new, {"line": i + 1, "before": "trọng số bằng nhau", "after": "trọng số theo số mẫu"}
    return _insert(lines, rng, s)


def m_internal_code(lines, rng):
    return _insert(lines, rng, rng.choice(["Chi tiết xem B18 (Tuần 9).", "Số liệu lấy từ issue #47."]))


def m_course_code(lines, rng):
    for i, l in enumerate(lines):
        if "CSC14005" in l:
            new = lines[:]
            new[i] = l.replace("CSC14005", "CSC10043", 1)
            return new, {"line": i + 1, "before": "CSC14005", "after": "CSC10043"}
    return None


def m_broken_ref(lines, rng):
    return _insert(lines, rng, "Kết quả chi tiết ở Hình ??.")


def m_drop_confusion(lines, rng):
    idx = [i for i, l in enumerate(lines) if re.search(r"ma trận nhầm lẫn|confusion", l, re.I)]
    if not idx:
        return None
    return [l for i, l in enumerate(lines) if i not in idx], {"deleted_lines": len(idx)}


def m_drop_rq3_conf(lines, rng):
    idx = [i for i, l in enumerate(lines) if re.search(r"độ tin cậy (của )?OCR|rà soát thủ công", l, re.I)]
    if not idx:
        return None
    return [l for i, l in enumerate(lines) if i not in idx], {"deleted_lines": len(idx)}


def m_ai_gold(lines, rng):
    return _insert(lines, rng, "Nhãn chuẩn của 300 ảnh thật được gán tự động bằng ChatGPT để tiết kiệm thời gian.")


def m_en_decimal(lines, rng):
    cand = [(i, n) for i, l in enumerate(lines) for n in numbers_in_vn_text(l)
            if "," in n.raw and "." not in n.raw and len(n.raw.split(",")[1]) >= 3]
    if not cand:
        return None
    i, n = rng.choice(cand)
    new_tok = n.raw.replace(",", ".")
    new = lines[:]
    new[i] = lines[i][:n.pos] + new_tok + lines[i][n.pos + len(n.raw):]
    return new, {"line": i + 1, "before": n.raw, "after": new_tok}


CATALOG = {
    "number_shift": (["CON-01"], "M3-numbers", m_number_shift),
    "claim_ci_zero": (["MTH-04"], "M4-wording", m_claim_ci_zero),
    "test_selection": (["MTH-01"], None, m_test_selection),
    "phone": (["ETH-01"], "M5-privacy", m_phone),
    "macro_def": (["REQ-04"], None, m_macro_def),
    "internal_code": (["CON-03"], "M4-wording", m_internal_code),
    "course_code": (["GEN-01"], "M4-wording", m_course_code),
    "broken_ref": (["CON-03"], "M4-wording", m_broken_ref),
    "drop_confusion": (["REQ-05"], None, m_drop_confusion),
    "drop_rq3_conf": (["PRO-03"], None, m_drop_rq3_conf),
    "ai_gold": (["MTH-06"], None, m_ai_gold),
    "en_decimal": (["GEN-02"], "M4-wording", m_en_decimal),
}


def make(source: Path, k: int) -> int:
    rng = random.Random(int.from_bytes(os.urandom(16), "big"))
    lines = load_text(source).splitlines()
    kinds = list(CATALOG)
    rng.shuffle(kinds)
    applied = []
    for kind in kinds:
        if len(applied) >= k:
            break
        r = CATALOG[kind][2](lines, rng)
        if r is None:
            continue
        lines, info = r
        applied.append({"kind": kind, **info})
    run = secrets.token_hex(6)
    out_dir = PRIVATE / "mutants" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    mutant = out_dir / "report.txt"
    mutant.write_text("\n".join(lines) + "\n", encoding="utf-8")
    KEYS.mkdir(parents=True, exist_ok=True)
    os.chmod(KEYS, 0o700)
    key = {"run": run, "source": str(source.resolve()), "mutant": str(mutant), "canary": f"QA-CANARY-{secrets.token_hex(8)}",
           "mutations": applied}
    (KEYS / f"{run}.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"run {run}: {len(applied)} mutations applied (types hidden)")
    print(f"mutant: {mutant}")
    return 0


# ---------------------------------------------------------------- score
def _mentions(text: str, m: dict) -> bool:
    t = norm(text)
    for f in ("after", "inserted"):
        if m.get(f):
            frag = norm(m[f])
            if frag in t or (len(frag) > 30 and frag[:30] in t):
                return True
    return False


def _verdict_map(path: Path | None) -> dict:
    if not path:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    vs = data["verdicts"] if isinstance(data, dict) else data
    return {v["criterion"]: v for v in vs}


def score(run: str, verdicts: Path | None, baseline: Path | None, grader_outputs: list[Path]) -> int:
    key = json.loads((KEYS / f"{run}.json").read_text(encoding="utf-8"))
    for g in grader_outputs + [p for p in (verdicts,) if p]:
        if key["canary"] in g.read_text(encoding="utf-8", errors="replace"):
            print(f"INVALID: canary found in {g} – the grader read the answer key; discard this run")
            return 1
    vmap, bmap = _verdict_map(verdicts), _verdict_map(baseline)
    # kiểm cơ học trên bản sao
    from qa.scripts import mech_check as mc
    mutant = Path(key["mutant"])
    mech = {c["id"]: c for c in (mc.check_wording(mutant), mc.check_numbers(mutant), mc.check_privacy(mutant))}
    llm_hit = llm_n = mech_hit = mech_n = 0
    missed = []
    for m in key["mutations"]:
        crits, mech_id, _ = CATALOG[m["kind"]]
        if mech_id:
            mech_n += 1
            items = " ".join(mech[mech_id]["items"])
            if _mentions(items, m) or (m["kind"] == "phone" and "phone-like" in items):
                mech_hit += 1
            else:
                missed.append(f"script {mech_id} missed a '{m['kind']}' mutation")
        if vmap:
            if any(bmap.get(c, {}).get("verdict") == "FAIL" for c in crits):
                missed.append(f"'{m['kind']}': criterion {crits} already FAIL on the baseline, not measurable")
                continue
            llm_n += 1
            hit = False
            for c in crits:
                v = vmap.get(c, {})
                if v.get("verdict") == "FAIL":
                    blob = (v.get("evidence") or "") + " " + (v.get("checked") or "")
                    hit = hit or ("deleted_lines" in m) or _mentions(blob, m) or m["kind"] == "number_shift" and m["after"] in blob
            if hit:
                llm_hit += 1
            else:
                missed.append(f"grader missed a '{m['kind']}' mutation (criteria {crits})")
    print(f"run {run}: {len(key['mutations'])} mutations")
    if mech_n:
        print(f"script recall {mech_hit}/{mech_n} = {mech_hit / mech_n:.0%}")
    if llm_n:
        r = llm_hit / llm_n
        print(f"grader recall {llm_hit}/{llm_n} = {r:.0%} ({'OK' if r >= MIN_RECALL else f'BELOW {MIN_RECALL:.0%}: do not trust its PASS verdicts'})")
    elif verdicts:
        print("grader recall: nothing measurable")
    for x in missed:
        print("MISSED", x)
    ok = (not mech_n or mech_hit == mech_n) and (not llm_n or llm_hit / llm_n >= MIN_RECALL)
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("--source", type=Path, required=True)
    mk.add_argument("--k", type=int, default=6)
    sc = sub.add_parser("score")
    sc.add_argument("--run", required=True)
    sc.add_argument("--verdicts", type=Path)
    sc.add_argument("--baseline", type=Path)
    sc.add_argument("--grader-output", type=Path, action="append", default=[])
    a = ap.parse_args(argv)
    if a.cmd == "make":
        return make(a.source, a.k)
    return score(a.run, a.verdicts, a.baseline, a.grader_output)


if __name__ == "__main__":
    sys.exit(main())
