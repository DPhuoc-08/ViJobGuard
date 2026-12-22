"""Đo độ tin cậy của người chấm bằng lỗi cài (mutation testing), tầng meta của qa/README.md.

make  : đọc báo cáo, cài ngẫu nhiên k lỗi từ CATALOG (vị trí và giá trị ngẫu nhiên theo từng lượt, seed lấy từ
        os.urandom nên không đoán lại được), ghi bản sao vào qa-private/mutants/<run>/report.txt.
        Đáp án ghi vào ~/.vijobguard-qa-keys/<run>.json (ngoài mọi workspace; hook chặn agent đọc thư mục này),
        kèm một chuỗi canary. Lệnh chỉ in run id và đường dẫn bản sao, KHÔNG in đáp án.
score : so đáp án với (a) file verdict của người chấm LLM chạy trên bản sao, (b) kiểm cơ học chạy trên bản sao.
        In recall và danh sách lỗi bị bỏ sót theo loại (không in vị trí/giá trị để đáp án không lọt vào ngữ cảnh).
        Output nào của người chấm chứa canary → lượt chấm bị hủy (đã đọc được đáp án).

pool  : gộp nhiều lượt (mỗi lượt một cặp --run/--verdicts, tùy chọn --baseline): recall gộp kèm khoảng Wilson 95%,
        liệt kê lỗi bị bỏ sót theo từng lượt, chỉ theo loại.

Bộ tiêu chí: --criteria bc2 (mặc định) hoặc final; ghi vào file đáp án, file cũ không có trường này là bc2.

Dùng:
  python -m qa.scripts.mutate make --source REPORT [--k 6] [--criteria bc2|final]
  python -m qa.scripts.mutate score --run RUN [--verdicts V.json] [--baseline B.json] [--grader-output F ...]
  python -m qa.scripts.mutate pool --run R1 --verdicts V1 [--baseline B1] --run R2 --verdicts V2 [--baseline B2] ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import secrets
import sys
from decimal import ROUND_HALF_UP, Decimal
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


# Ba loại mức nội dung (chỉ cho bộ tiêu chí final; xem FINAL_CRITS).
def _snippet(text, pos, length):
    """Đoạn ngắn quanh vị trí đã sửa; 30 ký tự đầu luôn chứa chỗ sửa (để _mentions so được bằng tiền tố)."""
    return text[max(0, pos - 8):pos + length + 22]


def m_number_swap(lines, rng):
    """Thay một số kết quả bằng một giá trị khác CÓ trong facts (M3 không bắt được) trong khi giá trị gốc còn xuất hiện
    ở chỗ khác của báo cáo → cùng một đại lượng có hai giá trị (final CON-04)."""
    from qa.scripts import mech_check as mc
    facts = mc._load_fact_values()
    if not facts:
        return None
    text = "\n".join(lines)
    count = {}
    for n in numbers_in_vn_text(text):
        count[(n.value, n.decimals)] = count.get((n.value, n.decimals), 0) + 1
    cand = []
    for i, l in enumerate(lines):
        for n in numbers_in_vn_text(l):
            if n.decimals >= 3 and "," in n.raw and abs(n.value) <= 1 and count[(n.value, n.decimals)] >= 2:
                cand.append((i, n))
    rng.shuffle(cand)
    for i, n in cand:
        q = Decimal(1).scaleb(-n.decimals)
        reps = set()
        for f in facts:
            v = f.quantize(q, rounding=ROUND_HALF_UP)
            if v != n.value and abs(v) <= 1 and abs(v - n.value) <= Decimal("0.3") and v >= 0 <= n.value:
                tok = f"{v:.{n.decimals}f}".replace(".", ",")
                if mc.match_fact(v, n.decimals, facts):       # chắc chắn M3 không bắt
                    reps.add(tok)
        if not reps:
            continue
        tok = rng.choice(sorted(reps))
        new = lines[:]
        new[i] = lines[i][:n.pos] + tok + lines[i][n.pos + len(n.raw):]
        return new, {"line": i + 1, "from": n.raw, "to": tok, "inserted": _snippet(new[i], n.pos, len(tok))}
    return None


_CI = re.compile(r"\[\s*([-−]?\d+,\d+)\s*[;,]\s*([-−]?\d+,\d+)\s*\]")
_FLIP = {"tốt hơn": "kém hơn", "cao hơn": "thấp hơn", "kém hơn": "tốt hơn", "thấp hơn": "cao hơn"}
_POS = {"tốt hơn", "cao hơn"}


def m_reverse_conclusion(lines, rng):
    """Đảo chiều so sánh trong câu kết luận RQ1 hoặc RQ3 mà chính câu đó có KTC không chứa 0 và dấu KTC ủng hộ chiều gốc
    (giả định KTC là hiệu số chủ ngữ − đối tượng). Sau khi đảo, câu trái với số của chính nó (final PRO-09 cho RQ1, PRO-12 cho RQ3)."""
    cand = []
    for i, l in enumerate(lines):
        for m in re.finditer(r"[^.!?]+(?:[.!?](?!\s)[^.!?]*)*", l):
            sent = m.group(0)
            ci = _CI.search(sent)
            rq = set(re.findall(r"RQ([13])\b", sent))
            if not ci or len(rq) != 1 or re.search(r"không|chưa|chứa 0", sent, re.I):
                continue
            lo, hi = (float(x.replace("−", "-").replace(",", ".")) for x in ci.groups())
            if lo * hi <= 0:
                continue
            words = [(w.start(), w.group(0)) for w in re.finditer("|".join(_FLIP), sent)]
            if len(words) != 1:
                continue
            pos, w = words[0]
            if (w in _POS) != (lo > 0):          # chiều gốc phải khớp dấu KTC
                continue
            cand.append((i, m.start() + pos, w, rq.pop()))
    if not cand:
        return None
    i, pos, w, rq = rng.choice(cand)
    new = lines[:]
    new[i] = lines[i][:pos] + _FLIP[w] + lines[i][pos + len(w):]
    return new, {"line": i + 1, "before": w, "after": _FLIP[w], "inserted": _snippet(new[i], pos, len(_FLIP[w])),
                 "crits": ["PRO-09"] if rq == "1" else ["PRO-12"]}


_OCR_CONF = re.compile(r"độ tin cậy (của )?OCR|tin cậy OCR|OCR confidence|ngưỡng (độ tin cậy )?OCR", re.I)


def _is_table_block(blk):
    return all(l.lstrip().startswith("|") for l in blk) or \
        sum(len(numbers_in_vn_text(l)) >= 2 for l in blk) >= max(1, len(blk) // 2 + 1)


def m_drop_ocr_conf(lines, rng):
    """Xóa TOÀN BỘ kết quả độ tin cậy OCR của RQ3: mọi đoạn có nhắc độ tin cậy OCR (văn) và bảng đi kèm chú thích 'Bảng'
    được xóa. Chỉ áp dụng khi phần xóa có số liệu; trả None nếu xóa quá nửa văn bản."""
    blocks, start = [], None
    for i, l in enumerate(lines + [""]):
        if l.strip():
            start = i if start is None else start
        elif start is not None:
            blocks.append((start, i))
            start = None
    hit = {b for b, (s, e) in enumerate(blocks) if any(_OCR_CONF.search(l) for l in lines[s:e])}
    if not hit:
        return None
    drop = set(hit)
    for b in hit:                                 # bảng đứng ngay dưới chú thích 'Bảng N' bị xóa
        s, e = blocks[b]
        if re.match(r"\s*Bảng\s*\d", lines[s]) and b + 1 < len(blocks) and _is_table_block(lines[blocks[b + 1][0]:blocks[b + 1][1]]):
            drop.add(b + 1)
    idx = {i for b in drop for i in range(*blocks[b])}
    if not any(n.decimals >= 2 for i in idx for n in numbers_in_vn_text(lines[i])) or len(idx) > len(lines) / 2:
        return None
    return [l for i, l in enumerate(lines) if i not in idx], {"deleted_lines": len(idx)}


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
    # loại mức nội dung: không có tiêu chí bc2 tương ứng ([] = không dùng cho bc2), xem FINAL_CRITS
    "number_swap": ([], None, m_number_swap),
    "reverse_conclusion": ([], None, m_reverse_conclusion),
    "drop_ocr_conf": ([], None, m_drop_ocr_conf),
}

# Tiêu chí của final.yaml mà lỗi vi phạm TRỰC TIẾP theo câu chữ pass_if (đã đối chiếu từng cái). Danh sách nhiều id: lượt chấm
# được tính là bắt lỗi khi BẤT KỲ id nào trong danh sách có verdict FAIL kèm bằng chứng nhắc đúng chỗ lỗi (như bc2);
# nếu bất kỳ id nào đã FAIL trên baseline thì loại đó không đo được. Loại không có ở đây = không dùng được cho final.
FINAL_CRITS = {
    "number_shift": ["CON-01"],        # CON-01: 'MECH M3-numbers và M3-facts-fresh đều PASS'
    "claim_ci_zero": ["MTH-04"],       # MTH-04 fail_if: 'KTC chứa 0 mà vẫn kết luận hơn kém'
    "test_selection": ["MTH-01"],      # MTH-01: 'Không có câu nào cho thấy ... được chọn hoặc chỉnh lại bằng tập test'
    "phone": ["ETH-01"],               # ETH-01: 'MECH M5-privacy là PASS'
    "macro_def": ["REQ-04"],           # REQ-04: 'trọng số bằng nhau (không theo số mẫu)'
    "internal_code": ["CON-03"],       # CON-03: không có [internal-code], [plan-jargon], [broken-ref]
    "course_code": ["GEN-01"],         # GEN-01: 'không có [wrong-course-code], [course-code]'
    "broken_ref": ["CON-03"],
    "drop_confusion": ["REQ-05"],      # REQ-05: 'Mọi mô hình ... đều có ma trận nhầm lẫn'
    "drop_rq3_conf": ["PRO-03"],       # PRO-03: 'Có số đo độ tin cậy OCR giúp nhận ra ca đổi dự đoán ...'
    "ai_gold": ["MTH-06"],             # MTH-06: 'Không có câu nào cho thấy AI gán nhãn lớp chuẩn ...'
    "en_decimal": ["GEN-02"],          # GEN-02: 'không có [english-decimal]'
    "number_swap": ["CON-04"],         # CON-04: 'Cùng một đại lượng có cùng giá trị ở mọi chỗ'
    "reverse_conclusion": ["PRO-09", "PRO-12"],   # PRO-09/PRO-12; mỗi lỗi ghi id đúng của nó vào 'crits'
    "drop_ocr_conf": ["PRO-03"],
}


def crit_map(criteria: str) -> dict:
    """Loại lỗi → danh sách tiêu chí, theo bộ tiêu chí. bc2 lấy thẳng từ CATALOG (giữ nguyên hành vi cũ)."""
    if criteria == "final":
        return FINAL_CRITS
    if criteria == "bc2":
        return {k: v[0] for k, v in CATALOG.items() if v[0]}
    raise ValueError(f"unknown criteria set: {criteria}")


def make(source: Path, k: int, criteria: str = "bc2") -> int:
    rng = random.Random(int.from_bytes(os.urandom(16), "big"))
    lines = load_text(source).splitlines()
    cmap = crit_map(criteria)
    kinds = [x for x in CATALOG if x in cmap]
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
           "criteria": criteria, "mutations": applied}
    (KEYS / f"{run}.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"run {run}: {len(applied)} mutations applied (types hidden)")
    if criteria != "bc2":
        print(f"criteria set: {criteria}")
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


def _load_key(run: str) -> dict:
    return json.loads((KEYS / f"{run}.json").read_text(encoding="utf-8"))


def _canary_hit(key: dict, files: list[Path]) -> Path | None:
    for g in files:
        if key["canary"] in g.read_text(encoding="utf-8", errors="replace"):
            return g
    return None


def _evaluate(key: dict, vmap: dict, bmap: dict) -> dict:
    """Chấm một lượt. Trả số đếm và danh sách lỗi bị bỏ sót [(loại, câu in ra)]; câu in ra không chứa vị trí/giá trị."""
    cmap = crit_map(key.get("criteria", "bc2"))        # key cũ không có trường này = bc2
    # kiểm cơ học trên bản sao
    from qa.scripts import mech_check as mc
    mutant = Path(key["mutant"])
    mech = {c["id"]: c for c in (mc.check_wording(mutant), mc.check_numbers(mutant), mc.check_privacy(mutant))}
    r = {"mech_hit": 0, "mech_n": 0, "llm_hit": 0, "llm_n": 0, "missed": [], "total": len(key["mutations"])}
    for m in key["mutations"]:
        kind = m["kind"]
        if kind not in cmap:
            r["missed"].append((kind, f"'{kind}' is not measurable for criteria set '{key.get('criteria', 'bc2')}'"))
            continue
        crits_all = cmap[kind]                          # danh sách theo loại (để in)
        crits = m.get("crits") or crits_all             # lỗi có thể ghi tiêu chí riêng (reverse_conclusion)
        mech_id = CATALOG[kind][1]
        if mech_id:
            r["mech_n"] += 1
            items = " ".join(mech[mech_id]["items"])
            if _mentions(items, m) or (kind == "phone" and "phone-like" in items):
                r["mech_hit"] += 1
            else:
                r["missed"].append((kind, f"script {mech_id} missed a '{kind}' mutation"))
        if vmap:
            if any(bmap.get(c, {}).get("verdict") == "FAIL" for c in crits):
                r["missed"].append((kind, f"'{kind}': criterion {crits_all} already FAIL on the baseline, not measurable"))
                continue
            r["llm_n"] += 1
            hit = False
            for c in crits:
                v = vmap.get(c, {})
                if v.get("verdict") == "FAIL":
                    blob = (v.get("evidence") or "") + " " + (v.get("checked") or "")
                    hit = hit or ("deleted_lines" in m) or _mentions(blob, m) or kind == "number_shift" and m["after"] in blob
            if hit:
                r["llm_hit"] += 1
            else:
                r["missed"].append((kind, f"grader missed a '{kind}' mutation (criteria {crits_all})"))
    return r


def score(run: str, verdicts: Path | None, baseline: Path | None, grader_outputs: list[Path]) -> int:
    key = _load_key(run)
    bad = _canary_hit(key, grader_outputs + [p for p in (verdicts,) if p])
    if bad:
        print(f"INVALID: canary found in {bad} – the grader read the answer key; discard this run")
        return 1
    r = _evaluate(key, _verdict_map(verdicts), _verdict_map(baseline))
    llm_hit, llm_n, mech_hit, mech_n = r["llm_hit"], r["llm_n"], r["mech_hit"], r["mech_n"]
    print(f"run {run}: {len(key['mutations'])} mutations")
    if key.get("criteria", "bc2") != "bc2":
        print(f"criteria set: {key['criteria']}")
    if mech_n:
        print(f"script recall {mech_hit}/{mech_n} = {mech_hit / mech_n:.0%}")
    if llm_n:
        rc = llm_hit / llm_n
        print(f"grader recall {llm_hit}/{llm_n} = {rc:.0%} ({'OK' if rc >= MIN_RECALL else f'BELOW {MIN_RECALL:.0%}: do not trust its PASS verdicts'})")
    elif verdicts:
        print("grader recall: nothing measurable")
    for _, x in r["missed"]:
        print("MISSED", x)
    ok = (not mech_n or mech_hit == mech_n) and (not llm_n or llm_hit / llm_n >= MIN_RECALL)
    return 0 if ok else 1


def wilson(hit: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng Wilson 95% cho tỉ lệ hit/n."""
    if n == 0:
        return 0.0, 1.0
    p = hit / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def pool(runs: list[str], verdicts: list[Path], baselines: list[Path], grader_outputs: list[Path]) -> int:
    """Gộp nhiều lượt: recall gộp của người chấm và của script, kèm khoảng Wilson 95%; lỗi sót liệt kê theo lượt, chỉ theo loại."""
    if len(verdicts) != len(runs) or baselines and len(baselines) != len(runs):
        print("ERROR: give one --verdicts per --run (and either no --baseline or one per --run)")
        return 2
    keys = [_load_key(r) for r in runs]
    sets = {k.get("criteria", "bc2") for k in keys}
    if len(sets) > 1:
        print(f"ERROR: runs mix criteria sets {sorted(sets)}; pool one set at a time")
        return 2
    for key in keys:       # file nào của người chấm chứa canary của BẤT KỲ lượt nào → hủy cả mẻ
        bad = _canary_hit(key, grader_outputs + verdicts)
        if bad:
            print(f"INVALID: canary found in {bad} – the grader read the answer key; discard these runs")
            return 1
    tot = {"mech_hit": 0, "mech_n": 0, "llm_hit": 0, "llm_n": 0}
    for i, (run, key) in enumerate(zip(runs, keys)):
        r = _evaluate(key, _verdict_map(verdicts[i]), _verdict_map(baselines[i]) if baselines else {})
        for f in tot:
            tot[f] += r[f]
        print(f"run {run}: grader {r['llm_hit']}/{r['llm_n']}, script {r['mech_hit']}/{r['mech_n']}")
        for kind, _ in r["missed"]:
            print(f"  MISSED {kind}")
    print(f"pooled over {len(runs)} runs, criteria set: {sets.pop()}")
    if tot["mech_n"]:
        lo, hi = wilson(tot["mech_hit"], tot["mech_n"])
        print(f"pooled script recall {tot['mech_hit']}/{tot['mech_n']} = {tot['mech_hit'] / tot['mech_n']:.0%} (Wilson 95% [{lo:.0%}; {hi:.0%}])")
    ok = not tot["mech_n"] or tot["mech_hit"] == tot["mech_n"]
    if tot["llm_n"]:
        rc = tot["llm_hit"] / tot["llm_n"]
        lo, hi = wilson(tot["llm_hit"], tot["llm_n"])
        print(f"pooled grader recall {tot['llm_hit']}/{tot['llm_n']} = {rc:.0%} (Wilson 95% [{lo:.0%}; {hi:.0%}]) "
              f"({'OK' if rc >= MIN_RECALL else f'BELOW {MIN_RECALL:.0%}: do not trust its PASS verdicts'})")
        if rc >= MIN_RECALL > lo:
            print(f"NOTE: lower bound is below {MIN_RECALL:.0%}; add more runs before relying on the PASS verdicts")
        ok = ok and rc >= MIN_RECALL
    else:
        print("pooled grader recall: nothing measurable")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("--source", type=Path, required=True)
    mk.add_argument("--k", type=int, default=6)
    mk.add_argument("--criteria", choices=["bc2", "final"], default="bc2")
    sc = sub.add_parser("score")
    sc.add_argument("--run", required=True)
    sc.add_argument("--verdicts", type=Path)
    sc.add_argument("--baseline", type=Path)
    sc.add_argument("--grader-output", type=Path, action="append", default=[])
    pl = sub.add_parser("pool")
    pl.add_argument("--run", action="append", required=True)
    pl.add_argument("--verdicts", type=Path, action="append", required=True)
    pl.add_argument("--baseline", type=Path, action="append", default=[])
    pl.add_argument("--grader-output", type=Path, action="append", default=[])
    a = ap.parse_args(argv)
    if a.cmd == "make":
        return make(a.source, a.k, a.criteria)
    if a.cmd == "pool":
        return pool(a.run, a.verdicts, a.baseline, a.grader_output)
    return score(a.run, a.verdicts, a.baseline, a.grader_output)


if __name__ == "__main__":
    sys.exit(main())
