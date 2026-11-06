"""Đánh giá dùng chung cho cả nhóm (#15): Macro F1, F1 từng lớp, confusion matrix, khoảng tin cậy bootstrap.

Mọi chỉ số tính trên đúng 3 nhãn theo thứ tự LABELS (clean, warning, seeding), kể cả khi một mẫu
bootstrap thiếu hẳn một lớp: lớp đó có F1 = 0 thay vì bị bỏ khỏi trung bình.

    from src.eval.evaluate import evaluate, append_result
    report = evaluate(val["label"], pred)                  # macro_f1, ktc95, f1 từng lớp, confusion
    append_result(report, nguoi="Hiệp", ma="B5", mo_ta="TF-IDF + LR", phien_ban_du_lieu="v2", che_do="val")

    python -m src.eval.evaluate preds.csv                  # cột label, pred; in báo cáo
    python -m src.eval.evaluate preds.csv --base base.csv --fig B5_confusion.png
"""
import argparse
import csv
import sys
from datetime import date
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from src.data.load import LABELS

ROOT = Path(__file__).resolve().parents[2]
RESULTS_CSV = ROOT / "reports" / "progress1" / "results.csv"
N_BOOT = 1000
ALPHA = 0.05
SEED = 42

K = len(LABELS)
LABEL_INDEX = {label: i for i, label in enumerate(LABELS)}


def encode(y: Sequence[str]) -> np.ndarray:
    """Đổi nhãn chữ thành chỉ số 0..K-1 theo LABELS; báo lỗi nếu có nhãn lạ."""
    y = pd.Series(np.asarray(y, dtype=object))
    codes = y.map(LABEL_INDEX)
    if codes.isna().any():
        raise ValueError(f"unknown labels {sorted(set(y[codes.isna()].astype(str)))}")
    return codes.to_numpy(dtype=np.int64)


def _encode_pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    t, p = encode(y_true), encode(y_pred)
    if len(t) != len(p):
        raise ValueError(f"length mismatch: {len(t)} true vs {len(p)} pred")
    if len(t) == 0:
        raise ValueError("empty input")
    return t, p


def _confusion_counts(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.bincount(t * K + p, minlength=K * K).reshape(K, K)


def _f1_from_confusion(cm: np.ndarray) -> np.ndarray:
    """F1 từng lớp từ một hoặc nhiều confusion matrix (..., K, K); mẫu số 0 thì F1 = 0."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    denom = cm.sum(axis=-1) + cm.sum(axis=-2)          # (TP+FN) + (TP+FP) = 2TP+FP+FN
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def confusion(y_true, y_pred, normalize: str | None = None) -> pd.DataFrame:
    """Confusion matrix: hàng là nhãn thật, cột là nhãn dự đoán, theo thứ tự LABELS.

    normalize: None (đếm), "true" (chia theo hàng = recall), "pred" (chia theo cột = precision), "all".
    """
    cm = _confusion_counts(*_encode_pair(y_true, y_pred)).astype(float)
    if normalize == "true":
        cm = np.divide(cm, cm.sum(1, keepdims=True), out=np.zeros_like(cm), where=cm.sum(1, keepdims=True) > 0)
    elif normalize == "pred":
        cm = np.divide(cm, cm.sum(0, keepdims=True), out=np.zeros_like(cm), where=cm.sum(0, keepdims=True) > 0)
    elif normalize == "all":
        cm = cm / cm.sum()
    elif normalize is not None:
        raise ValueError(f"normalize must be None, 'true', 'pred' or 'all', got {normalize!r}")
    else:
        cm = cm.astype(np.int64)
    index = pd.Index(LABELS, name="true")
    columns = pd.Index(LABELS, name="pred")
    return pd.DataFrame(cm, index=index, columns=columns)


def f1_per_class(y_true, y_pred) -> dict[str, float]:
    """F1 của từng nhãn, ví dụ {"clean": 0.81, "warning": 0.62, "seeding": 0.70}."""
    f1 = _f1_from_confusion(_confusion_counts(*_encode_pair(y_true, y_pred)))
    return {label: float(v) for label, v in zip(LABELS, f1)}


def macro_f1(y_true, y_pred) -> float:
    """Trung bình không trọng số của F1 trên 3 nhãn (chỉ số chính của đồ án)."""
    return float(np.mean(list(f1_per_class(y_true, y_pred).values())))


def _bootstrap_macro_f1(t: np.ndarray, preds: list[np.ndarray], n_boot: int, seed: int) -> np.ndarray:
    """Macro F1 trên n_boot mẫu bootstrap (cùng chỉ số mẫu cho mọi hệ trong preds). Trả về (len(preds), n_boot)."""
    n = len(t)
    rng = np.random.default_rng(seed)
    out = np.empty((len(preds), n_boot))
    offset = (np.arange(n_boot) * K * K)[:, None]
    chunk = max(1, 2_000_000 // n)                      # giới hạn bộ nhớ khi n lớn
    for start in range(0, n_boot, chunk):
        stop = min(start + chunk, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        for j, p in enumerate(preds):
            codes = (t * K + p)[idx] + offset[: stop - start]
            cm = np.bincount(codes.ravel(), minlength=(stop - start) * K * K).reshape(-1, K, K)
            out[j, start:stop] = _f1_from_confusion(cm).mean(axis=1)
    return out


def bootstrap_ci(y_true, y_pred, n_boot: int = N_BOOT, alpha: float = ALPHA,
                 seed: int = SEED) -> tuple[float, float]:
    """Khoảng tin cậy (1 - alpha) của Macro F1, bootstrap percentile trên các tin của tập đánh giá."""
    t, p = _encode_pair(y_true, y_pred)
    scores = _bootstrap_macro_f1(t, [p], n_boot, seed)[0]
    lo, hi = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap(y_true, y_pred, y_pred_base, n_boot: int = N_BOOT, alpha: float = ALPHA,
                     seed: int = SEED) -> dict[str, float]:
    """So hai hệ trên cùng tập: delta = Macro F1(y_pred) - Macro F1(y_pred_base).

    Bootstrap có cặp (cùng mẫu cho cả hai hệ), nên khoảng tin cậy của delta hẹp hơn nhiều so với
    việc so hai khoảng tin cậy riêng lẻ. p_value: tỷ lệ mẫu mà delta <= 0 (một phía, hệ mới tốt hơn).
    """
    t, p = _encode_pair(y_true, y_pred)
    _, b = _encode_pair(y_true, y_pred_base)
    scores = _bootstrap_macro_f1(t, [p, b], n_boot, seed)
    diff = scores[0] - scores[1]
    lo, hi = np.quantile(diff, [alpha / 2, 1 - alpha / 2])
    return {"delta": macro_f1(y_true, y_pred) - macro_f1(y_true, y_pred_base),
            "ci_low": float(lo), "ci_high": float(hi), "p_value": float(np.mean(diff <= 0))}


def evaluate(y_true, y_pred, y_pred_base=None, n_boot: int = N_BOOT, alpha: float = ALPHA,
             seed: int = SEED) -> dict:
    """Báo cáo đầy đủ cho một lần chạy.

    Khóa: n, macro_f1, ci_low, ci_high, f1_clean, f1_warning, f1_seeding, confusion (DataFrame đếm).
    Nếu có y_pred_base (thường là hệ P0): thêm delta, delta_ci_low, delta_ci_high, delta_p_value.
    """
    t, p = _encode_pair(y_true, y_pred)
    cm = _confusion_counts(t, p)
    f1 = _f1_from_confusion(cm)
    lo, hi = bootstrap_ci(y_true, y_pred, n_boot, alpha, seed)
    report = {"n": len(t), "macro_f1": float(f1.mean()), "ci_low": lo, "ci_high": hi,
              **{f"f1_{label}": float(v) for label, v in zip(LABELS, f1)},
              "confusion": confusion(y_true, y_pred)}
    if y_pred_base is not None:
        d = paired_bootstrap(y_true, y_pred, y_pred_base, n_boot, alpha, seed)
        report.update(delta=d["delta"], delta_ci_low=d["ci_low"], delta_ci_high=d["ci_high"],
                      delta_p_value=d["p_value"])
    return report


def format_report(report: dict) -> str:
    """Báo cáo dạng chữ để in ra terminal hoặc dán vào sổ ghi."""
    lines = [f"n = {report['n']}",
             f"Macro F1 = {report['macro_f1']:.4f}  "
             f"(KTC 95%: {report['ci_low']:.4f}–{report['ci_high']:.4f})"]
    lines += [f"  F1 {label:<8} = {report[f'f1_{label}']:.4f}" for label in LABELS]
    if "delta" in report:
        lines.append(f"Delta so với hệ gốc = {report['delta']:+.4f}  "
                     f"(KTC 95%: {report['delta_ci_low']:+.4f}–{report['delta_ci_high']:+.4f}, "
                     f"p = {report['delta_p_value']:.3f})")
    lines += ["", "Confusion matrix (hàng: nhãn thật, cột: dự đoán):", report["confusion"].to_string()]
    return "\n".join(lines)


def _read_header(path: Path) -> list[str]:
    with open(path, encoding="utf-8", newline="") as f:
        return next(csv.reader(f))


def append_result(report: dict | None = None, *, path: Path = RESULTS_CSV, **fields) -> dict:
    """Ghi một dòng vào reports/progress1/results.csv (mỗi lần chạy một dòng).

    report (từ evaluate()) điền macro_f1, ktc95, f1_*, delta_f1_p0 (nếu có); các cột còn lại
    truyền bằng tên cột: nguoi, ma, mo_ta, gia_thuyet, phien_ban_du_lieu, che_do, ghi_chu.
    ngay mặc định là hôm nay. Tên cột lạ sẽ báo lỗi. Trả về dòng đã ghi.
    """
    path = Path(path)
    header = _read_header(path)
    row = {"ngay": date.today().isoformat()}
    if report is not None:
        row.update(macro_f1=f"{report['macro_f1']:.4f}",
                   ktc95=f"{report['ci_low']:.4f}-{report['ci_high']:.4f}",
                   **{f"f1_{label}": f"{report[f'f1_{label}']:.4f}" for label in LABELS})
        if "delta" in report:
            row["delta_f1_p0"] = f"{report['delta']:+.4f}"
    row.update(fields)
    unknown = set(row) - set(header)
    if unknown:
        raise ValueError(f"unknown columns {sorted(unknown)}; expected {header}")
    with open(path, "a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=header).writerow(row)
    return {c: row.get(c, "") for c in header}


def plot_confusion(y_true, y_pred, normalize: str | None = "true", ax=None, title: str | None = None):
    """Vẽ confusion matrix: màu theo tỷ lệ (mặc định chia theo hàng), ô ghi số đếm và phần trăm."""
    import matplotlib.pyplot as plt

    from src.viz.style import apply_style

    apply_style()
    counts = confusion(y_true, y_pred)
    shown = counts if normalize is None else confusion(y_true, y_pred, normalize=normalize)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.8, 4.2))
    vmax = 1 if normalize is not None else (shown.to_numpy().max() or 1)   # thang 0–1 cố định để so giữa các mô hình
    im = ax.imshow(shown.to_numpy(), cmap="Blues", vmin=0, vmax=vmax)
    for i in range(K):
        for j in range(K):
            v = shown.iat[i, j]
            text = f"{counts.iat[i, j]}" if normalize is None else f"{counts.iat[i, j]}\n{v:.0%}"
            ax.text(j, i, text, ha="center", va="center", fontsize=10,
                    color="white" if v > vmax / 2 else "#222222")
    ax.set_xticks(range(K), LABELS)
    ax.set_yticks(range(K), LABELS)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.grid(False)
    ax.set_title(title or f"Confusion matrix (Macro F1 = {macro_f1(y_true, y_pred):.3f})")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Macro F1, per-class F1, confusion matrix, bootstrap CI.")
    parser.add_argument("preds", type=Path, help="CSV with true-label and prediction columns")
    parser.add_argument("--true-col", default="label")
    parser.add_argument("--pred-col", default="pred")
    parser.add_argument("--base", type=Path, default=None,
                        help="CSV of a baseline system (same rows, same order) for a paired-bootstrap delta")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--fig", default=None, help="save confusion matrix to reports/progress1/figures/<FIG>")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")            # console Windows mặc định cp1252, không in được dấu

    df = pd.read_csv(args.preds, dtype=str, keep_default_na=False)
    base = None
    if args.base is not None:
        base_df = pd.read_csv(args.base, dtype=str, keep_default_na=False)
        if not base_df[args.true_col].equals(df[args.true_col]):
            raise SystemExit("--base: true labels differ from preds (rows must align)")
        base = base_df[args.pred_col]
    rep = evaluate(df[args.true_col], df[args.pred_col], base, n_boot=args.n_boot, seed=args.seed)
    print(format_report(rep))
    if args.fig:
        from src.viz.style import save_fig

        ax = plot_confusion(df[args.true_col], df[args.pred_col])
        print(f"\nSaved {save_fig(ax.figure, args.fig, close=True)}")
