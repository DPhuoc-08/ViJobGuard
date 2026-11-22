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


def blind_html(sheet: pd.DataFrame) -> str:
    """Trang đọc: mỗi tin một khối, chỉ có nội dung (để đọc dễ hơn CSV)."""
    blocks = "\n".join(f"<h3>Tin {r.stt}</h3><pre>{html.escape(r.noi_dung)}</pre>" for r in sheet.itertuples())
    return ("<!doctype html><meta charset='utf-8'><title>P2 blind review</title>"
            "<style>body{font-family:sans-serif;max-width:900px;margin:auto}pre{white-space:pre-wrap;"
            "background:#f6f6f6;padding:8px}</style>"
            f"<p>Ghi nhãn vào cột <b>nhan_nguoi_doc</b> của p2_blind.csv: {', '.join(READER_LABELS)}. "
            "Không mở p2_blind_key.csv trước khi đọc xong.</p>" + blocks)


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
    return {"n": n, "diff": diff, "unsure": unsure, "agree_suggested": agree_sugg, "ci": wilson(diff, n),
            "ci_sugg": wilson(agree_sugg, n)}


# ---------------------------------------------------------------- báo cáo
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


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
        lines.append(f"| {lab} | " + " | ".join(_n(v) for v in c[i]) + f" | {_n(off)} |")
    noise = 1 - np.trace(q)
    lines += ["", f"Bị gắn cờ: **{_n(flag.sum())} / {_n(n)} tin ({_pct(rate)})**; trong đó cặp WARNING↔SEEDING "
              f"{_n((flag & ws).sum())} ({_pct(ws_share)} số cờ).",
              f"Tỉ lệ nhiễu ước lượng từ Q (tổng ngoài đường chéo): {_pct(noise)}.", "",
              f"Đối chiếu cặp gần trùng khác nhãn (sim ≥ {_f(NEAR_SIM, 1)}, cả hai tin ở train): nhóm A {_n(group.sum())} tin, "
              f"bị gắn cờ {_pct(flag[group].mean())}; nhóm B {_n((~group).sum())} tin, {_pct(flag[~group].mean())}. "
              f"Hiệu A − B = {_f(diff)} [{_f(lo)}; {_f(hi)}] (bootstrap theo cụm, {N_BOOT} lần).", ""]
    checks = {"rate": rate >= PRED_MIN_FLAG_RATE, "ws": ws_share >= PRED_MIN_WS_SHARE, "pairs": lo > 0}
    return "\n".join(lines), {"checks": checks, "rate": rate, "ws_share": ws_share, "diff": (diff, lo, hi)}


def report(sections: list[str], checks: dict, jac: dict, review: dict | None) -> str:
    out = ["# B23. Độ tin cậy nhãn (confident learning trên xác suất OOF của train)", "",
           "Sinh bằng `python -m src.eval.label_quality`. Đăng ký trước: registry.csv dòng P2. Chỉ train và OOF; "
           "không đọc val/test. Chỉ gắn cờ, không xóa, không huấn luyện lại. Bảng chỉ có số đếm, không có nội dung tin.", ""]
    out += sections
    if jac:
        out += ["## Trùng giữa các mô hình", ""] + [f"- Jaccard tập cờ {a} và {b}: {_f(v, 3)}" for (a, b), v in jac.items()] + [""]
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
    sections, checks, flags, results = [], {}, {}, {}
    for model_id in models:
        df = read_preds(model_id, "oof", expected_ids=ids, preds_dir=preds_dir).set_index("recruitment_id")
        proba = df.loc[ids, list(PROB_COLS)].to_numpy(dtype=float)
        res = analyse(train, proba)
        text, summary = model_section(model_id, res, group, cluster)
        sections.append(text)
        checks[model_id] = summary["checks"]
        flags[model_id] = res["flag"]
        results[model_id] = res
        out = INTERIM_DIR / f"p2_flags_{model_id}.csv"                       # id + nhãn, không có nội dung; gitignored
        pd.DataFrame({"recruitment_id": ids.to_numpy(), "label": train["label"].to_numpy(),
                      "suggested": [LABELS[j] if j >= 0 else "" for j in res["suggested"]],
                      "self_confidence": res["self_conf"].round(6), "flag": res["flag"].astype(int)}).to_csv(out, index=False)
        print(f"{model_id}: {int(res['flag'].sum())} / {res['n']} flagged; wrote {out}")
    jac = {(a, b): jaccard(flags[a], flags[b]) for i, a in enumerate(models) for b in models[i + 1:]}
    fig.write_text(report(sections, checks, jac, review), encoding="utf-8")
    print(f"wrote {fig}")
    return {"train": train, "results": results}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="P2: confident learning on OOF probabilities (B23).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="flag suspicious labels and write B23")
    r.add_argument("--models", nargs="+", default=["b8_lr"])
    b = sub.add_parser("blind", help="write the blind review sheet (50 flagged posts)")
    b.add_argument("--model", default="b8_lr")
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
    else:
        sheet = pd.read_csv(BLIND, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        key = pd.read_csv(BLIND_KEY, dtype=str, keep_default_na=False)
        run(a.models, review=score_review(sheet, key))


if __name__ == "__main__":
    main()
