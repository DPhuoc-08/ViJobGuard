"""P2 (#127): độ tin cậy nhãn bằng confident learning trên xác suất OOF (B23).

Đăng ký trước: reports/progress2/registry.csv, dòng ma=P2 (22/11/2026, commit 4a42206), trước khi có code này.
Chỉ đọc train và file OOF (preds/<id>/oof.csv); không đọc val hay test. Chỉ gắn cờ: không xóa tin,
không huấn luyện lại.

Phương pháp (Northcutt, Jiang và Chuang 2021, JAIR 70):
- Ngưỡng theo lớp t_j = trung bình p_j(x) trên các tin mang nhãn j (xác suất OOF chưa hiệu chuẩn).
- Tin x nhãn i rơi vào ô (i, j) của ma trận chung tin cậy C nếu j = argmax p_l(x) trên các lớp l có p_l(x) ≥ t_l;
  không lớp nào đạt ngưỡng thì không đếm. Cờ = tin ở ô ngoài đường chéo (j ≠ i); j là nhãn gợi ý.
- Ước lượng phân bố chung Q (hiệu chỉnh hàng của C về số tin mỗi nhãn rồi chia n), để báo tỉ lệ nhiễu ước lượng.

Đối chiếu với BC1 (P6): nhóm A = tin train thuộc ít nhất một cặp gần trùng khác nhãn (data/interim/near_pairs.csv,
cả hai tin ở train, độ giống ≥ 0,7); nhóm B = các tin train còn lại. Hiệu tỉ lệ bị gắn cờ A − B, KTC bootstrap
theo cụm (`cluster_id`, cùng đơn vị với chia fold), vì các tin đăng lại trong một cụm không độc lập.

Đọc tay mù: 50 tin bị gắn cờ (B8, ngẫu nhiên, seed 42). File đọc không có nhãn gốc, nhãn gợi ý hay xác suất;
khóa nằm ở file riêng. Cả hai ở data/interim/ (gitignored).

    python -m src.eval.label_quality run --models b8_lr            # B23 + danh sách cờ (data/interim/)
    python -m src.eval.label_quality blind --model b8_lr           # file đọc mù 50 tin
    python -m src.eval.label_quality score                         # sau khi đọc: thêm kết quả đọc tay vào B23
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dedup import INTERIM_DIR
from src.data.load import LABELS
from src.data.review import wilson
from src.data.split import load_data
from src.data.text import build_texts
from src.eval.evaluate import N_BOOT, SEED
from src.eval.preds import PREDS_DIR, PROB_COLS, read_preds

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "progress2" / "figures" / "B23_label_quality.md"
NEAR_PAIRS = INTERIM_DIR / "near_pairs.csv"
NEAR_SIM = 0.7
N_BLIND = 50
BLIND = INTERIM_DIR / "p2_blind.csv"
BLIND_HTML = INTERIM_DIR / "p2_blind.html"
BLIND_KEY = INTERIM_DIR / "p2_blind_key.csv"
UNSURE = "khong_ro"
READER_LABELS = (*LABELS, UNSURE)
# Ngưỡng của dự đoán đã đăng ký (registry P2); chỉ dùng để ghi đúng/sai, không chọn gì theo kết quả.
PRED_MIN_FLAG_RATE = 0.05
PRED_MIN_WS_SHARE = 0.50
PRED_MIN_READER_DIFF = 0.30
# Mốc tham chiếu (không phải mẫu đối chứng): độ đồng thuận người gán của ViReCAX (paper mục IAA, 250 mẫu) và
# số tin mỗi nhãn của toàn bộ ViReCAX (train + dev + test của paper). Xem paper_summary.md mục 3.6, 3.7.
VIRECAX_KAPPA = 0.60
VIRECAX_KAPPA_PAIRS = (0.41, 0.77)        # κ giữa từng cặp người gán
VIRECAX_LABEL_COUNTS = {"clean": 5188, "warning": 3950, "seeding": 2916}


# ---------------------------------------------------------------- confident learning
def per_class_thresholds(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    """t_j = trung bình p_j trên các tin có nhãn j; y là chỉ số lớp theo LABELS."""
    k = proba.shape[1]
    missing = [LABELS[j] for j in range(k) if not (y == j).any()]
    if missing:
        raise ValueError(f"no post with label {missing}; cannot set per-class thresholds")
    return np.array([proba[y == j, j].mean() for j in range(k)])


def suggested_labels(proba: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Chỉ số lớp gợi ý: argmax trong các lớp đạt ngưỡng; -1 nếu không lớp nào đạt."""
    masked = np.where(proba >= thresholds, proba, -np.inf)
    out = masked.argmax(axis=1)
    out[~np.isfinite(masked.max(axis=1))] = -1
    return out


def confident_joint(y: np.ndarray, suggested: np.ndarray, k: int = len(LABELS)) -> np.ndarray:
    """C[i, j] = số tin nhãn i có nhãn gợi ý j (bỏ tin không đạt ngưỡng nào)."""
    c = np.zeros((k, k), dtype=int)
    keep = suggested >= 0
    np.add.at(c, (y[keep], suggested[keep]), 1)
    return c


def estimate_joint(c: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Q ≈ P(nhãn quan sát i, nhãn đúng j): mỗi hàng của C được co về số tin nhãn i, rồi chia tổng (Northcutt mục 3.2)."""
    counts = np.bincount(y, minlength=c.shape[0]).astype(float)
    rows = c.sum(axis=1, keepdims=True).astype(float)
    cal = np.divide(c * counts[:, None], rows, out=np.zeros_like(c, dtype=float), where=rows > 0)
    return cal / cal.sum()


def label_index(labels) -> np.ndarray:
    idx = {lab: i for i, lab in enumerate(LABELS)}
    return np.array([idx[str(v)] for v in labels])


def analyse(train: pd.DataFrame, proba: np.ndarray) -> dict:
    y = label_index(train["label"])
    t = per_class_thresholds(proba, y)
    s = suggested_labels(proba, t)
    c = confident_joint(y, s)
    flag = (s >= 0) & (s != y)
    # Thứ tự rà: tin có độ chắc của nhãn gốc thấp nhất trước (self-confidence, Northcutt mục 3.3).
    self_conf = proba[np.arange(len(y)), y]
    return {"y": y, "thresholds": t, "suggested": s, "joint": c, "q": estimate_joint(c, y), "flag": flag,
            "self_conf": self_conf, "n": len(y)}


# ---------------------------------------------------------------- đối chiếu với cặp gần trùng (P6)
def mismatched_pair_posts(train: pd.DataFrame, pairs: pd.DataFrame, min_sim: float = NEAR_SIM) -> np.ndarray:
    """Mặt nạ: tin train thuộc ít nhất một cặp (cả hai ở train, sim ≥ min_sim) mang hai nhãn khác nhau."""
    ids = train["recruitment_id"].astype(str)
    idset = set(ids)
    p = pairs.assign(id_a=pairs["id_a"].astype(str), id_b=pairs["id_b"].astype(str))
    p = p[p["id_a"].isin(idset) & p["id_b"].isin(idset) & (p["sim"] >= min_sim)]
    lab = dict(zip(ids, train["label"].astype(str)))
    p = p[[lab[a] != lab[b] for a, b in zip(p["id_a"], p["id_b"])]]     # nhãn lấy từ train hiện hành
    members = set(p["id_a"]) | set(p["id_b"])
    return ids.isin(members).to_numpy()


def cluster_bootstrap_diff(flag: np.ndarray, group: np.ndarray, cluster: np.ndarray,
                           n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Hiệu tỉ lệ cờ (nhóm A − nhóm B), KTC 95% bootstrap lấy lại theo cụm."""
    codes, cl = np.unique(cluster, return_inverse=True)
    n_cl = len(codes)
    fa = np.bincount(cl, weights=flag & group, minlength=n_cl)
    na = np.bincount(cl, weights=group, minlength=n_cl)
    fb = np.bincount(cl, weights=flag & ~group, minlength=n_cl)
    nb = np.bincount(cl, weights=~group, minlength=n_cl)
    point = fa.sum() / na.sum() - fb.sum() / nb.sum()
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_cl, n_cl), minlength=n_cl)
        diffs[b] = (w @ fa) / max(w @ na, 1) - (w @ fb) / max(w @ nb, 1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")


def chance_jaccard(k_a: int, k_b: int, n: int) -> float:
    """Jaccard kỳ vọng (xấp xỉ) nếu hai tập cùng cỡ k_a, k_b được chọn ngẫu nhiên độc lập trong n tin."""
    inter = k_a * k_b / n
    return inter / (k_a + k_b - inter)


# ---------------------------------------------------------------- đọc tay mù
def blind_sample(train: pd.DataFrame, res: dict, n: int = N_BLIND, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bảng đọc, khóa). Bảng đọc chỉ có số thứ tự và nội dung tin (dạng trang, bỏ trường trống)."""
    idx = np.flatnonzero(res["flag"])
    if len(idx) < n:
        raise ValueError(f"only {len(idx)} flagged posts, need {n}")
    pick = np.sort(np.random.default_rng(seed).choice(idx, size=n, replace=False))
    order = np.random.default_rng(seed + 1).permutation(n)          # thứ tự đọc không theo thứ tự trong file train
    pick = pick[order]
    rows = train.iloc[pick]
    sheet = pd.DataFrame({"stt": range(1, n + 1), "noi_dung": build_texts(rows, input_format="page").to_numpy(),
                          "nhan_nguoi_doc": "", "ghi_chu": ""})
    key = pd.DataFrame({"stt": range(1, n + 1), "recruitment_id": rows["recruitment_id"].astype(str).to_numpy(),
                        "nhan_goc": rows["label"].astype(str).to_numpy(),
                        "nhan_goi_y": [LABELS[j] for j in res["suggested"][pick]]})
    return sheet, key


# Tiêu chí ngắn cho người đọc, rút từ định nghĩa nhãn và guideline của ViReCAX (paper_summary.md mục 3.3–3.4).
CRITERIA = (
    ("clean", "CLEAN", "Đủ và rõ: việc cụ thể, công ty + địa chỉ rõ, lương/hợp đồng rõ. Không thổi phồng."),
    ("warning", "WARNING", "Thiếu, mơ hồ, mâu thuẫn hoặc không xác minh được: công ty/địa chỉ không rõ, mô tả quá sơ sài, "
                           "lương thỏa thuận không có mức, đòi phí/giữ giấy tờ, thông tin lệch nhau."),
    ("seeding", "SEEDING", "Thông tin có đủ nhưng phóng đại để câu: tiêu đề nhấn lương/thưởng, \"thu nhập khủng\", "
                           "kể BHXH/BHYT như quyền lợi đặc biệt, hứa hẹn quá mức."),
    (UNSURE, "Không rõ", "Phân vân thật giữa hai nhãn, hoặc tin quá ngắn để xét."),
)
TIE_RULE = "Vừa thiếu/mâu thuẫn vừa phóng đại → WARNING."


def _display_blocks(text: str) -> list[tuple[str, str]]:
    """Tách văn bản dạng trang thành (tên trường, giá trị) theo MARKERS; phần không có tên trường giữ nguyên."""
    from src.data.text import MARKERS
    names = sorted({m.rstrip(": ") for m in MARKERS.values()}, key=len, reverse=True)
    out = []
    for part in text.split(" | "):
        name = next((n for n in names if part.startswith(n + ":")), None)
        if name is None and out:
            out[-1] = (out[-1][0], out[-1][1] + " | " + part)       # " | " nằm trong nội dung, không phải phân cách
        elif name is None:
            out.append(("", part))
        else:
            out.append((name, part[len(name) + 1:].strip()))
    return out


def blind_html(sheet: pd.DataFrame, storage_key: str = "vijobguard-p2-blind") -> str:
    """Trang đọc mù có nút chọn nhãn. Lưu thẳng vào p2_blind.csv (Chrome/Edge, File System Access API) hoặc tải CSV.
    Trang tự nhớ lựa chọn (localStorage). Không có nhãn gốc, nhãn gợi ý hay xác suất."""
    import json

    posts = [{"stt": str(r.stt), "text": r.noi_dung, "fields": _display_blocks(r.noi_dung),
              "label": r.nhan_nguoi_doc, "note": r.ghi_chu} for r in sheet.itertuples()]
    crit = "".join(f"<div class='crit c-{k}'><b>{html.escape(t)}</b> {html.escape(d)}</div>" for k, t, d in CRITERIA)
    data = json.dumps({"posts": posts, "labels": [k for k, _, _ in CRITERIA],
                       "names": {k: t for k, t, _ in CRITERIA}, "key": storage_key}, ensure_ascii=False)
    return TEMPLATE.replace("__CRITERIA__", crit).replace("__TIE__", html.escape(TIE_RULE)).replace("__DATA__", data)


TEMPLATE = r"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>P2 đọc mù</title>
<style>
:root{--bg:#fafaf9;--card:#fff;--ink:#1c1917;--mute:#78716c;--line:#e7e5e4;--clean:#15803d;--warning:#b45309;--seeding:#7c3aed;--khong_ro:#57534e}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--card:#292524;--ink:#f5f5f4;--mute:#a8a29e;--line:#44403c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px}
.bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;max-width:980px;margin:auto}
.bar .grow{flex:1}button{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);cursor:pointer}
button.primary{background:var(--ink);color:var(--card)}#status{color:var(--mute);font-size:13px}
.crits{max-width:980px;margin:8px auto 0;display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:6px;font-size:13px}
.crit{border-left:4px solid;padding:4px 8px;background:var(--bg);border-radius:4px}
.c-clean{border-color:var(--clean)}.c-warning{border-color:var(--warning)}.c-seeding{border-color:var(--seeding)}.c-khong_ro{border-color:var(--khong_ro)}
.tie{max-width:980px;margin:4px auto 0;font-size:13px;color:var(--mute)}
main{max-width:980px;margin:auto;padding:12px 16px 80px}
.post{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0;scroll-margin-top:190px}
.post.done{opacity:.72}.post.active{outline:2px solid var(--ink)}
.post h3{margin:0 0 6px;font-size:15px}.f{margin:2px 0;white-space:pre-wrap;word-break:break-word}.f b{color:var(--mute);font-weight:600}
.choices{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}
.choices label{border:1.5px solid var(--line);border-radius:999px;padding:5px 12px;cursor:pointer;user-select:none}
.choices input{display:none}
.choices label.on{color:#fff}.on.l-clean{background:var(--clean);border-color:var(--clean)}.on.l-warning{background:var(--warning);border-color:var(--warning)}
.on.l-seeding{background:var(--seeding);border-color:var(--seeding)}.on.l-khong_ro{background:var(--khong_ro);border-color:var(--khong_ro)}
.note{width:100%;margin-top:8px;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);font:inherit}
kbd{border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:12px}
</style></head><body>
<header><div class="bar"><b>Đọc mù 50 tin</b><span id="count"></span><span class="grow"></span>
<button id="link" class="primary">Chọn p2_blind.csv để lưu thẳng</button><button id="dl">Tải CSV</button>
<span id="status"></span></div>
<div class="crits">__CRITERIA__</div><div class="tie">__TIE__ Phím tắt: <kbd>1</kbd> CLEAN <kbd>2</kbd> WARNING
<kbd>3</kbd> SEEDING <kbd>0</kbd> Không rõ, <kbd>J</kbd>/<kbd>K</kbd> tin sau/trước. Không mở p2_blind_key.csv trước khi đọc xong.</div>
</header><main id="list"></main>
<script>
const D = __DATA__;
let state = {};
try { state = JSON.parse(localStorage.getItem(D.key) || "{}"); } catch (e) { state = {}; }
for (const p of D.posts) { if (!state[p.stt]) state[p.stt] = {label: p.label || "", note: p.note || ""}; }
let handle = null, active = 0, saving = Promise.resolve();
const $ = s => document.querySelector(s), list = $("#list");
function esc(s) { const d = document.createElement("div"); d.textContent = s; return d.innerHTML; }
function render() {
  list.innerHTML = D.posts.map((p, i) => `<section class="post" id="p${i}" data-i="${i}"><h3>Tin ${p.stt}</h3>` +
    p.fields.map(([k, v]) => `<div class="f">${k ? `<b>${esc(k)}:</b> ` : ""}${esc(v)}</div>`).join("") +
    `<div class="choices">` + D.labels.map((l, j) => `<label class="l-${l}" data-l="${l}"><input type="radio" name="r${i}" value="${l}">` +
    `${esc(D.names[l])} <kbd>${j < 3 ? j + 1 : 0}</kbd></label>`).join("") + `</div>` +
    `<input class="note" placeholder="Ghi chú (tùy chọn)" value="${esc(state[p.stt].note)}"></section>`).join("");
  list.querySelectorAll(".post").forEach(sec => {
    const i = +sec.dataset.i, stt = D.posts[i].stt;
    sec.querySelectorAll(".choices label").forEach(lb => lb.addEventListener("click", ev => { ev.preventDefault(); choose(i, lb.dataset.l); }));
    sec.querySelector(".note").addEventListener("input", ev => { state[stt].note = ev.target.value; persist(); });
    sec.addEventListener("click", () => setActive(i, false));
  });
  D.posts.forEach((_, i) => paint(i)); setActive(0, false);
}
function paint(i) {
  const sec = $("#p" + i), cur = state[D.posts[i].stt].label;
  sec.querySelectorAll(".choices label").forEach(lb => lb.classList.toggle("on", lb.dataset.l === cur));
  sec.classList.toggle("done", !!cur);
  const n = D.posts.filter(p => state[p.stt].label).length;
  $("#count").textContent = `${n}/${D.posts.length} đã chọn`;
}
function setActive(i, scroll) {
  active = Math.max(0, Math.min(D.posts.length - 1, i));
  document.querySelectorAll(".post.active").forEach(e => e.classList.remove("active"));
  const sec = $("#p" + active); sec.classList.add("active");
  if (scroll) sec.scrollIntoView({behavior: "smooth", block: "start"});
}
function choose(i, l) {
  const st = state[D.posts[i].stt]; st.label = st.label === l ? "" : l;
  paint(i); persist(); setActive(i, false);
  if (st.label && i + 1 < D.posts.length) setTimeout(() => setActive(i + 1, true), 150);
}
function csv() {
  const q = s => /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  const rows = [["stt", "noi_dung", "nhan_nguoi_doc", "ghi_chu"]].concat(D.posts.map(p => [p.stt,
    p.text, state[p.stt].label, state[p.stt].note]));
  return "﻿" + rows.map(r => r.map(q).join(",")).join("\n") + "\n";
}
function persist() {
  try { localStorage.setItem(D.key, JSON.stringify(state)); } catch (e) {}
  if (!handle) { $("#status").textContent = "Đã nhớ trong trình duyệt (chưa ghi file)"; return; }
  saving = saving.then(async () => {
    try { const w = await handle.createWritable(); await w.write(csv()); await w.close();
          $("#status").textContent = "Đã lưu vào " + handle.name + " lúc " + new Date().toLocaleTimeString(); }
    catch (e) { $("#status").textContent = "Lỗi ghi file: " + e.message + " (dùng Tải CSV)"; }
  });
}
$("#link").addEventListener("click", async () => {
  if (!window.showSaveFilePicker) { alert("Trình duyệt này không ghi thẳng được file. Dùng Chrome/Edge, hoặc bấm Tải CSV rồi chép đè data/interim/p2_blind.csv."); return; }
  try { handle = await window.showSaveFilePicker({suggestedName: "p2_blind.csv", types: [{description: "CSV", accept: {"text/csv": [".csv"]}}]});
        $("#link").textContent = "Đang lưu thẳng: " + handle.name; persist(); } catch (e) {}
});
$("#dl").addEventListener("click", () => {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv()], {type: "text/csv"}));
  a.download = "p2_blind.csv"; a.click(); URL.revokeObjectURL(a.href);
});
document.addEventListener("keydown", ev => {
  if (ev.target.tagName === "INPUT") return;
  const k = ev.key.toLowerCase(), m = {"1": 0, "2": 1, "3": 2, "0": 3};
  if (k in m) { ev.preventDefault(); choose(active, D.labels[m[k]]); }
  else if (k === "j") setActive(active + 1, true); else if (k === "k") setActive(active - 1, true);
});
render();
</script></body></html>
"""


def implied_disagreement(kappa: float, counts: dict = VIRECAX_LABEL_COUNTS) -> float:
    """Tỉ lệ bất đồng giữa hai người gán ứng với Cohen's κ, giả sử cả hai có phân bố nhãn như `counts`:
    p_o = κ(1 − p_e) + p_e, p_e = Σ_k π_k², nên 1 − p_o = (1 − κ)(1 − p_e)."""
    total = sum(counts.values())
    p_e = sum((v / total) ** 2 for v in counts.values())
    return (1 - kappa) * (1 - p_e)


def score_review(sheet: pd.DataFrame, key: pd.DataFrame) -> dict:
    m = sheet.merge(key, on="stt", validate="one_to_one")
    lab = m["nhan_nguoi_doc"].astype(str).str.strip().str.lower()
    bad = sorted(set(lab) - set(READER_LABELS))
    if bad:
        raise ValueError(f"nhan_nguoi_doc must be one of {READER_LABELS}; got {bad}")
    n = len(m)
    diff = int(((lab != m["nhan_goc"]) & (lab != UNSURE)).sum())          # "không rõ" không tính là khác (thận trọng)
    unsure = int((lab == UNSURE).sum())
    agree_sugg = int((lab == m["nhan_goi_y"]).sum())
    differs = (lab != m["nhan_goc"]) & (lab != UNSURE)
    return {"n": n, "diff": diff, "unsure": unsure, "agree_suggested": agree_sugg, "ci": wilson(diff, n),
            "ci_sugg": wilson(agree_sugg, n), "diff_to_suggested": int((differs & (lab == m["nhan_goi_y"])).sum()),
            "reader_counts": {k: int((lab == k).sum()) for k in READER_LABELS}}


# ---------------------------------------------------------------- báo cáo
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def _ei(x) -> str:
    """Số nguyên trong bảng figures: kiểu Anh (8,437), vì facts.py đọc bảng theo kiểu Anh."""
    return f"{int(x):,}"


def _ef(x: float, d: int = 4) -> str:
    """Số thập phân trong bảng figures: kiểu Anh (0.6548)."""
    return f"{x:.{d}f}"


def _ep(x: float) -> str:
    """Tỉ lệ trong bảng figures: kiểu Anh (19.8%)."""
    return f"{100 * x:.1f}%"


def _n(x) -> str:
    """Số nguyên kiểu Việt: dấu chấm ngăn hàng nghìn (8.437)."""
    return f"{int(x):,}".replace(",", ".")


def _f(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def _verdict(ok: bool) -> str:
    return "đúng dự đoán" if ok else "sai dự đoán"


def model_section(model_id: str, res: dict, group: np.ndarray, cluster: np.ndarray) -> tuple[str, dict]:
    n, flag, c, q = res["n"], res["flag"], res["joint"], res["q"]
    ws = ((res["y"] == 1) & (res["suggested"] == 2)) | ((res["y"] == 2) & (res["suggested"] == 1))   # warning=1, seeding=2
    rate = flag.mean()
    ws_share = (flag & ws).sum() / max(flag.sum(), 1)
    diff, lo, hi = cluster_bootstrap_diff(flag, group, cluster)
    lines = [f"## {model_id}", "",
             "Ngưỡng theo lớp t: " + ", ".join(f"{lab} {_f(t, 3)}" for lab, t in zip(LABELS, res["thresholds"])) + ".",
             f"Tin không đạt ngưỡng lớp nào (không đếm): {_n((res['suggested'] < 0).sum())} / {_n(n)}.", "",
             "Ma trận chung tin cậy C (hàng: nhãn gốc, cột: nhãn gợi ý; số tin):", "",
             "| Nhãn gốc | " + " | ".join(f"gợi ý {lab}" for lab in LABELS) + " | Bị gắn cờ |",
             "|---|" + "---:|" * (len(LABELS) + 1)]
    for i, lab in enumerate(LABELS):
        off = c[i].sum() - c[i, i]
        lines.append(f"| {lab} | " + " | ".join(_ei(v) for v in c[i]) + f" | {_ei(off)} |")
    noise = 1 - np.trace(q)
    lines += ["", f"Bị gắn cờ: **{_n(flag.sum())} / {_n(n)} tin ({_pct(rate)})**; trong đó cặp WARNING↔SEEDING "
              f"{_n((flag & ws).sum())} ({_pct(ws_share)} số cờ).",
              f"Tỉ lệ nhiễu ước lượng từ Q (tổng ngoài đường chéo): {_pct(noise)}.", "",
              f"Đối chiếu cặp gần trùng khác nhãn (sim ≥ {_f(NEAR_SIM, 1)}, cả hai tin ở train): nhóm A {_n(group.sum())} tin, "
              f"bị gắn cờ {_pct(flag[group].mean())}; nhóm B {_n((~group).sum())} tin, {_pct(flag[~group].mean())}. "
              f"Hiệu A − B = {_f(diff)} [{_f(lo)}; {_f(hi)}] (bootstrap theo cụm, {N_BOOT} lần).", ""]
    checks = {"rate": rate >= PRED_MIN_FLAG_RATE, "ws": ws_share >= PRED_MIN_WS_SHARE, "pairs": lo > 0}
    pairs = {(LABELS[i], LABELS[j]): int(c[i, j]) for i in range(len(LABELS)) for j in range(len(LABELS)) if i != j}
    summary = {"n": n, "flagged": int(flag.sum()), "rate": rate, "ws_n": int((flag & ws).sum()), "ws_share": ws_share,
               "noise": float(noise), "a_n": int(group.sum()), "a_rate": float(flag[group].mean()),
               "b_n": int((~group).sum()), "b_rate": float(flag[~group].mean()), "diff": (diff, lo, hi), "pairs": pairs}
    return "\n".join(lines), {"checks": checks, **summary}


def reference_lines(review: dict, train_shares: dict) -> list[str]:
    """Mốc tham chiếu từ κ của ViReCAX và các hạn chế của phần đọc tay."""
    lo, _ = review["ci"]
    ref = implied_disagreement(VIRECAX_KAPPA)
    r_lo, r_hi = sorted(implied_disagreement(k) for k in VIRECAX_KAPPA_PAIRS)
    seeding = review["reader_counts"]["seeding"] / review["n"]
    return ["## Mốc tham chiếu (không phải mẫu đối chứng)", "",
            f"- Người gán của ViReCAX đạt κ = {_f(VIRECAX_KAPPA, 2)} trên 250 mẫu; với phân bố nhãn của toàn bộ ViReCAX "
            f"({', '.join(f'{k} {_n(v)}' for k, v in VIRECAX_LABEL_COUNTS.items())}), mức này ứng với khoảng "
            f"**{_pct(ref)}** tin bị hai người gán bất đồng: 1 − p_o = (1 − κ)(1 − Σπ_k²). Với κ giữa từng cặp người gán "
            f"({_f(VIRECAX_KAPPA_PAIRS[0], 2)}–{_f(VIRECAX_KAPPA_PAIRS[1], 2)}): {_pct(r_lo)}–{_pct(r_hi)}.",
            f"- Cận dưới KTC của tỉ lệ khác nhãn trên tin bị gắn cờ ({_pct(lo)}) "
            f"{'cao hơn' if lo > r_hi else 'không cao hơn'} cận trên của khoảng này ({_pct(r_hi)}).",
            f"- Trong {review['diff']} tin người đọc khác nhãn gốc, {review['diff_to_suggested']} tin người đọc chọn đúng "
            "nhãn mô hình gợi ý.", "",
            "## Hạn chế", "",
            "- Một người đọc; không có mẫu đối chứng gồm tin không bị gắn cờ, nên chưa so trực tiếp được với chọn ngẫu nhiên. "
            "Mốc κ ở trên là của người gán khác, theo guideline của ViReCAX, chỉ để tham chiếu.",
            f"- Người đọc gán SEEDING cho {_pct(seeding)} số tin, so với {_pct(train_shares['seeding'])} tin SEEDING trong train "
            "(mẫu đọc lấy từ tin bị gắn cờ nên phân bố có thể khác train).",
            "- Cờ có thể đến từ lỗi của mô hình chứ không phải nhãn sai; đối chiếu cặp tin đăng lại khác nhãn ở trên "
            "không phụ thuộc người đọc.", ""]


def summary_tables(summaries: dict, jac: dict, review: dict | None, train_shares: dict | None) -> list[str]:
    """Các số chính của B23 đặt trong bảng (kiểu Anh) để facts.py lấy được và báo cáo dẫn được."""
    out = ["## Bảng tóm tắt", "",
           "| Mô hình | Số tin | Bị gắn cờ | Tỉ lệ gắn cờ | Cờ WARNING↔SEEDING | Tỉ lệ WARNING↔SEEDING trong số cờ | "
           "Nhiễu ước lượng (Q) | Nhóm A (tin) | Tỉ lệ cờ nhóm A | Nhóm B (tin) | Tỉ lệ cờ nhóm B | Hiệu A − B | "
           "KTC 95% thấp | KTC 95% cao |",
           "|---|" + "---:|" * 13]
    for m, v in summaries.items():
        d, lo, hi = v["diff"]
        out.append(f"| {m} | {_ei(v['n'])} | {_ei(v['flagged'])} | {_ep(v['rate'])} | {_ei(v['ws_n'])} | "
                   f"{_ep(v['ws_share'])} | {_ep(v['noise'])} | {_ei(v['a_n'])} | {_ep(v['a_rate'])} | {_ei(v['b_n'])} | "
                   f"{_ep(v['b_rate'])} | {_ef(d)} | {_ef(lo)} | {_ef(hi)} |")
    out += ["", "Số tin bị gắn cờ theo cặp nhãn (nhãn gốc → nhãn gợi ý):", "",
            "| Nhãn gốc → gợi ý | " + " | ".join(summaries) + " |", "|---|" + "---:|" * len(summaries)]
    for pair in next(iter(summaries.values()))["pairs"]:
        out.append(f"| {pair[0]} → {pair[1]} | " + " | ".join(_ei(v["pairs"][pair]) for v in summaries.values()) + " |")
    if jac:
        out += ["", "| Cặp mô hình | Jaccard | Cùng gắn cờ (tin) | Mốc ngẫu nhiên |", "|---|---:|---:|---:|"]
        out += [f"| {a} – {b} | {_ef(v['j'], 3)} | {_ei(v['both'])} | {_ef(v['chance'], 3)} |" for (a, b), v in jac.items()]
    if review:
        lo, hi = review["ci"]
        seed_reader = review["reader_counts"]["seeding"] / review["n"]
        out += ["", "| Đọc tay mù | Số tin | Khác nhãn gốc | Tỉ lệ khác | KTC Wilson thấp | KTC Wilson cao | "
                "Khác nhãn gốc và trùng nhãn gợi ý | Tỉ lệ SEEDING của người đọc | Tỉ lệ SEEDING trong train |",
                "|---|" + "---:|" * 8,
                f"| b8_lr | {review['n']} | {review['diff']} | {_ep(review['diff'] / review['n'])} | {_ep(lo)} | {_ep(hi)} | "
                f"{review['diff_to_suggested']} | {_ep(seed_reader)} | "
                f"{_ep(train_shares['seeding']) if train_shares else ''} |",
                "", "Mốc tham chiếu từ κ của ViReCAX (tỉ lệ bất đồng suy ra = (1 − κ)(1 − Σπ_k²)):", "",
                "| κ | Nguồn | Bất đồng suy ra |", "|---:|---|---:|",
                f"| {_ef(VIRECAX_KAPPA, 2)} | κ cuối, 250 mẫu | {_ep(implied_disagreement(VIRECAX_KAPPA))} |"]
        out += [f"| {_ef(k, 2)} | κ giữa từng cặp người gán | {_ep(implied_disagreement(k))} |" for k in VIRECAX_KAPPA_PAIRS]
    return out + [""]


def report(sections: list[str], checks: dict, jac: dict, review: dict | None,
           train_shares: dict | None = None, summaries: dict | None = None) -> str:
    out = ["# B23. Độ tin cậy nhãn (confident learning trên xác suất OOF của train)", "",
           "Sinh bằng `python -m src.eval.label_quality`. Đăng ký trước: registry.csv dòng P2. Chỉ train và OOF; "
           "không đọc val/test. Chỉ gắn cờ, không xóa, không huấn luyện lại. Bảng chỉ có số đếm, không có nội dung tin.", ""]
    if summaries:
        out += summary_tables(summaries, jac, review, train_shares)
    out += sections
    if jac:
        out += ["## Trùng giữa các mô hình", ""]
        for (a, b), v in jac.items():
            out.append(f"- Jaccard tập cờ {a} và {b}: **{_f(v['j'], 3)}**; cả hai cùng gắn cờ {_n(v['both'])} tin. "
                       f"Mốc nếu hai tập cùng cỡ chọn ngẫu nhiên: {_f(v['chance'], 3)}.")
        out.append("")
    out += ["## Đọc tay mù (50 tin bị gắn cờ của b8_lr, seed 42)", ""]
    if review:
        lo, hi = review["ci"]
        slo, shi = review["ci_sugg"]
        out += [f"- Nhãn người đọc khác nhãn gốc: **{review['diff']} / {review['n']} ({_pct(review['diff'] / review['n'])})**, "
                f"KTC Wilson 95% [{_pct(lo)}; {_pct(hi)}]. \"Không rõ\" ({review['unsure']} tin) không tính là khác.",
                f"- Nhãn người đọc trùng nhãn gợi ý của mô hình: {review['agree_suggested']} / {review['n']} "
                f"[{_pct(slo)}; {_pct(shi)}].", ""]
    else:
        out += ["Chưa đọc. Chạy `python -m src.eval.label_quality score` sau khi điền `data/interim/p2_blind.csv`.", ""]
    if review and train_shares:
        out += reference_lines(review, train_shares)
    out += ["## Đối chiếu với dự đoán đã đăng ký", ""]
    for model_id, ch in checks.items():
        out += [f"- {model_id}: (1) ≥ {_pct(PRED_MIN_FLAG_RATE)} tin bị gắn cờ: {_verdict(ch['rate'])}. "
                f"(2) ≥ {_pct(PRED_MIN_WS_SHARE)} số cờ ở WARNING↔SEEDING: {_verdict(ch['ws'])}. "
                f"(3) Nhóm A bị gắn cờ nhiều hơn B, KTC không chứa 0: {_verdict(ch['pairs'])}."]
    if review:
        out.append(f"- (4) ≥ {_pct(PRED_MIN_READER_DIFF)} tin đọc tay khác nhãn gốc: "
                   f"{_verdict(review['diff'] / review['n'] >= PRED_MIN_READER_DIFF)}.")
    return "\n".join(out) + "\n"


def run(models: list[str], preds_dir: Path = PREDS_DIR, pairs_path: Path = NEAR_PAIRS, fig: Path = FIG,
        review: dict | None = None) -> dict:
    train = load_data("train")
    pairs = pd.read_csv(pairs_path, dtype={"id_a": str, "id_b": str})
    group = mismatched_pair_posts(train, pairs)
    cluster = train["cluster_id"].to_numpy()
    ids = train["recruitment_id"].astype(str)
    sections, checks, flags, results, summaries = [], {}, {}, {}, {}
    for model_id in models:
        df = read_preds(model_id, "oof", expected_ids=ids, preds_dir=preds_dir).set_index("recruitment_id")
        proba = df.loc[ids, list(PROB_COLS)].to_numpy(dtype=float)
        res = analyse(train, proba)
        text, summary = model_section(model_id, res, group, cluster)
        sections.append(text)
        checks[model_id] = summary["checks"]
        summaries[model_id] = summary
        flags[model_id] = res["flag"]
        results[model_id] = res
        out = INTERIM_DIR / f"p2_flags_{model_id}.csv"                       # id + nhãn, không có nội dung; gitignored
        pd.DataFrame({"recruitment_id": ids.to_numpy(), "label": train["label"].to_numpy(),
                      "suggested": [LABELS[j] if j >= 0 else "" for j in res["suggested"]],
                      "self_confidence": res["self_conf"].round(6), "flag": res["flag"].astype(int)}).to_csv(out, index=False)
        print(f"{model_id}: {int(res['flag'].sum())} / {res['n']} flagged; wrote {out}")
    jac = {(a, b): {"j": jaccard(flags[a], flags[b]), "both": int((flags[a] & flags[b]).sum()),
                    "chance": chance_jaccard(int(flags[a].sum()), int(flags[b].sum()), len(ids))}
           for i, a in enumerate(models) for b in models[i + 1:]}
    shares = train["label"].value_counts(normalize=True).to_dict()
    fig.write_text(report(sections, checks, jac, review, shares, summaries), encoding="utf-8")
    print(f"wrote {fig}")
    return {"train": train, "results": results}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="P2: confident learning on OOF probabilities (B23).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="flag suspicious labels and write B23")
    r.add_argument("--models", nargs="+", default=["b8_lr"])
    b = sub.add_parser("blind", help="write the blind review sheet (50 flagged posts)")
    b.add_argument("--model", default="b8_lr")
    sub.add_parser("page", help="rebuild the review page from the existing p2_blind.csv (same 50 posts)")
    s = sub.add_parser("score", help="score the filled blind sheet and rewrite B23")
    s.add_argument("--models", nargs="+", default=["b8_lr"])
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.models)
    elif a.cmd == "blind":
        if BLIND.exists():
            raise SystemExit(f"{BLIND} already exists; it may hold the reader's labels, not overwriting")
        out = run([a.model])
        sheet, key = blind_sample(out["train"], out["results"][a.model])
        sheet.to_csv(BLIND, index=False, encoding="utf-8-sig")
        key.to_csv(BLIND_KEY, index=False, encoding="utf-8")
        BLIND_HTML.write_text(blind_html(sheet), encoding="utf-8")
        print(f"wrote {BLIND}, {BLIND_HTML} (reader) and {BLIND_KEY} (key: do not open before reading)")
    elif a.cmd == "page":
        sheet = pd.read_csv(BLIND, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        BLIND_HTML.write_text(blind_html(sheet), encoding="utf-8")
        print(f"wrote {BLIND_HTML} from {BLIND} ({len(sheet)} posts, no resampling)")
    else:
        sheet = pd.read_csv(BLIND, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        key = pd.read_csv(BLIND_KEY, dtype=str, keep_default_na=False)
        run(a.models, review=score_review(sheet, key))


if __name__ == "__main__":
    main()
