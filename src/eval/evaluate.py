"""Đánh giá dùng chung cho cả nhóm (#15): Macro F1, F1 từng lớp, confusion matrix, khoảng tin cậy bootstrap.

Mọi chỉ số tính trên đúng 3 nhãn theo thứ tự LABELS (clean, warning, seeding), kể cả khi một mẫu
bootstrap thiếu hẳn một lớp: lớp đó có F1 = 0 thay vì bị bỏ khỏi trung bình.

Bootstrap lấy mẫu lại theo từng tin, nên chỉ dùng KTC cho val. Train có nhiều cụm tin gần trùng
(cluster_id), nên KTC tính trên dự đoán CV sẽ hẹp hơn thực tế. Không dùng test để đánh giá (#4).

    from src.eval.evaluate import evaluate, append_result
    report = evaluate(val["label"], pred)                  # macro_f1, ci, f1 từng lớp, confusion
    append_result(report, nguoi="Hiệp", ma="B5", mo_ta="TF-IDF + LR", phien_ban_du_lieu="v2", che_do="val")

    python -m src.eval.evaluate preds.csv                  # cột label, pred; in báo cáo
    python -m src.eval.evaluate preds.csv --base p0.csv --fig B5_confusion.png
"""
import argparse
import csv
from datetime import date
from pathlib import Path
from typing import Sequence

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

# Cột của results.csv phải có giá trị; gia_thuyet, delta_f1_p0, ghi_chu được để trống, ngay tự điền.
REQUIRED_COLS = ("nguoi", "ma", "mo_ta", "phien_ban_du_lieu", "che_do", "macro_f1")
# Chỉ bắt buộc với val: chế độ cv báo trung bình ± độ lệch chuẩn, không có KTC (luật 3 ở #4).
REQUIRED_VAL_COLS = ("ktc95", *(f"f1_{label}" for label in LABELS))
MODES = ("cv", "val")


def encode(y: Sequence[str]) -> np.ndarray:
    """Đổi nhãn chữ thành chỉ số 0..K-1 theo LABELS; báo lỗi nếu có nhãn lạ."""
    y = pd.Series(np.asarray(y, dtype=object))
    codes = y.map(LABEL_INDEX)
    if codes.isna().any():
        raise ValueError(f"unknown labels {sorted(set(y[codes.isna()].astype(str)))}")
    return codes.to_numpy(dtype=np.int64)


def _encode_pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Ghép nhãn và dự đoán theo vị trí. Hai Series có index khác nhau thì báo lỗi, không tự ghép."""
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series) and not y_true.index.equals(y_pred.index):
        raise ValueError("y_true and y_pred are Series with different index (misaligned rows?); "
                         "align them first, e.g. y_pred.loc[y_true.index]")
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
    cm = _confusion_counts(*_encode_pair(y_true, y_pred))
    if normalize is not None:
        axis = {"true": 1, "pred": 0, "all": None}
        if normalize not in axis:
            raise ValueError(f"normalize must be None, 'true', 'pred' or 'all', got {normalize!r}")
        total = cm.sum(axis=axis[normalize], keepdims=True).astype(float)
        cm = np.divide(cm, total, out=np.zeros(cm.shape), where=total > 0)
    return pd.DataFrame(cm, index=pd.Index(LABELS, name="true"), columns=pd.Index(LABELS, name="pred"))


def f1_per_class(y_true, y_pred) -> dict[str, float]:
    """F1 của từng nhãn, ví dụ {"clean": 0.81, "warning": 0.62, "seeding": 0.70}."""
    f1 = _f1_from_confusion(_confusion_counts(*_encode_pair(y_true, y_pred)))
    return {label: float(v) for label, v in zip(LABELS, f1)}


def macro_f1(y_true, y_pred) -> float:
    """Trung bình không trọng số của F1 trên 3 nhãn (chỉ số chính của đồ án)."""
    return float(np.mean(list(f1_per_class(y_true, y_pred).values())))


def _bootstrap_macro_f1(t: np.ndarray, preds: list[np.ndarray], n: int, seed: int) -> np.ndarray:
    """Macro F1 trên n mẫu bootstrap (cùng chỉ số mẫu cho mọi hệ trong preds). Trả về (len(preds), n)."""
    size = len(t)
    rng = np.random.default_rng(seed)
    out = np.empty((len(preds), n))
    offset = (np.arange(n) * K * K)[:, None]
    chunk = max(1, 2_000_000 // size)                   # giới hạn bộ nhớ khi tập lớn
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        idx = rng.integers(0, size, size=(stop - start, size))
        for j, p in enumerate(preds):
            codes = (t * K + p)[idx] + offset[: stop - start]
            cm = np.bincount(codes.ravel(), minlength=(stop - start) * K * K).reshape(-1, K, K)
            out[j, start:stop] = _f1_from_confusion(cm).mean(axis=1)
    return out


def bootstrap_ci(y_true, y_pred, n: int = N_BOOT, seed: int = SEED,
                 alpha: float = ALPHA) -> tuple[float, float]:
    """Khoảng tin cậy (1 - alpha) của Macro F1, bootstrap percentile theo tin (chỉ dùng cho val)."""
    t, p = _encode_pair(y_true, y_pred)
    scores = _bootstrap_macro_f1(t, [p], n, seed)[0]
    lo, hi = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap(y_true, pred_a, pred_b, n: int = N_BOOT, seed: int = SEED,
                     alpha: float = ALPHA) -> dict[str, float]:
    """So hai hệ trên cùng tập: delta = Macro F1(B) - Macro F1(A). A là hệ gốc, B là hệ mới.

    Bootstrap có cặp (cùng mẫu cho cả hai hệ). KTC của delta chứa 0 thì chưa kết luận B khác A.
    """
    t, a = _encode_pair(y_true, pred_a)
    _, b = _encode_pair(y_true, pred_b)
    scores = _bootstrap_macro_f1(t, [a, b], n, seed)
    lo, hi = np.quantile(scores[1] - scores[0], [alpha / 2, 1 - alpha / 2])
    return {"delta": macro_f1(y_true, pred_b) - macro_f1(y_true, pred_a),
            "ci_low": float(lo), "ci_high": float(hi)}


def evaluate(y_true, y_pred, y_pred_base=None, n: int = N_BOOT, seed: int = SEED,
             alpha: float = ALPHA) -> dict:
    """Báo cáo đầy đủ cho một lần chạy.

    Khóa: n_samples, alpha, macro_f1, ci_low, ci_high, f1_clean, f1_warning, f1_seeding,
    confusion (DataFrame đếm). Nếu có y_pred_base: thêm delta (= hệ y_pred trừ hệ gốc),
    delta_ci_low, delta_ci_high.
    """
    t, p = _encode_pair(y_true, y_pred)
    f1 = _f1_from_confusion(_confusion_counts(t, p))
    lo, hi = bootstrap_ci(y_true, y_pred, n, seed, alpha)
    report = {"n_samples": len(t), "alpha": alpha, "macro_f1": float(f1.mean()), "ci_low": lo, "ci_high": hi,
              **{f"f1_{label}": float(v) for label, v in zip(LABELS, f1)},
              "confusion": confusion(y_true, y_pred)}
    if y_pred_base is not None:
        d = paired_bootstrap(y_true, y_pred_base, y_pred, n, seed, alpha)
        report.update(delta=d["delta"], delta_ci_low=d["ci_low"], delta_ci_high=d["ci_high"])
    return report


def _ci_name(report: dict) -> str:
    return f"{1 - report['alpha']:.0%} CI"


def format_report(report: dict) -> str:
    """Báo cáo dạng chữ (tiếng Anh) để in ra terminal hoặc dán vào sổ ghi."""
    ci = _ci_name(report)
    lines = [f"n = {report['n_samples']}",
             f"Macro F1 = {report['macro_f1']:.4f}  ({ci}: {report['ci_low']:.4f} to {report['ci_high']:.4f})"]
    lines += [f"  F1 {label:<8} = {report[f'f1_{label}']:.4f}" for label in LABELS]
    if "delta" in report:
        lines.append(f"Delta vs base = {report['delta']:+.4f}  "
                     f"({ci}: {report['delta_ci_low']:+.4f} to {report['delta_ci_high']:+.4f})")
    lines += ["", "Confusion matrix (rows: true, columns: predicted):", report["confusion"].to_string()]
    return "\n".join(lines)


def _read_header(path: Path) -> list[str]:
    with open(path, encoding="utf-8", newline="") as f:
        return next(csv.reader(f))


def _is_blank(value) -> bool:
    return pd.isna(value) or not str(value).strip()


def append_result(report: dict | None = None, *, path: Path = RESULTS_CSV, delta_vs_p0: bool = False,
                  allow_test: bool = False, **fields) -> dict:
    """Ghi một dòng vào reports/progress1/results.csv (mỗi lần chạy một dòng).

    report (từ evaluate(), alpha phải là 0,05) điền macro_f1, ktc95, f1_*. Các cột còn lại truyền
    bằng tên cột: nguoi, ma, mo_ta, phien_ban_du_lieu, che_do (bắt buộc), gia_thuyet, ghi_chu (tùy chọn).
    ngay mặc định là hôm nay.

    Dòng val bắt buộc có ktc95 và f1_*, thường lấy từ report. Dòng cv không cần hai nhóm cột này và
    không truyền report, vì KTC bootstrap không dùng cho CV; truyền trực tiếp giá trị, ví dụ:
        append_result(macro_f1=f"{mean:.4f}", ghi_chu=f"std {std:.4f}", che_do="cv", nguoi="Hiệp", ...)

    Nếu report có delta: delta và KTC của nó luôn được ghi thêm vào ghi_chu; cột delta_f1_p0 chỉ
    được điền khi delta_vs_p0=True (hệ gốc truyền vào evaluate() đúng là P0).

    allow_test chỉ dành cho src/eval/lock.py: che_do="test" bị từ chối nếu không có nó.
    Báo ValueError (và không ghi gì) nếu: tên cột lạ, thiếu cột bắt buộc (None, NaN, chuỗi rỗng đều
    tính là thiếu), che_do khác cv/val, alpha khác 0,05. Trả về dòng đã ghi.
    """
    path = Path(path)
    header = _read_header(path)
    row = {"ngay": date.today().isoformat()}
    note = ""
    if report is not None:
        if not np.isclose(report["alpha"], 0.05):
            raise ValueError(f"results.csv stores 95% CIs (ktc95); report has alpha={report['alpha']}")
        row.update(macro_f1=f"{report['macro_f1']:.4f}",
                   ktc95=f"{report['ci_low']:.4f}-{report['ci_high']:.4f}",
                   **{f"f1_{label}": f"{report[f'f1_{label}']:.4f}" for label in LABELS})
        if "delta" in report:
            base = "P0" if delta_vs_p0 else "base"
            note = (f"delta vs {base} {report['delta']:+.4f}, "
                    f"95% CI [{report['delta_ci_low']:+.4f}, {report['delta_ci_high']:+.4f}]")
            if delta_vs_p0:
                row["delta_f1_p0"] = f"{report['delta']:+.4f}"
    if delta_vs_p0 and not note:
        raise ValueError("delta_vs_p0=True but report has no delta (pass y_pred_base to evaluate())")
    row.update(fields)
    if note:
        row["ghi_chu"] = f"{row['ghi_chu']}; {note}" if str(row.get("ghi_chu", "")).strip() else note

    unknown = set(row) - set(header)
    if unknown:
        raise ValueError(f"unknown columns {sorted(unknown)}; expected {header}")
    required = REQUIRED_COLS + (REQUIRED_VAL_COLS if row.get("che_do") in ("val", "test") else ())
    missing = [c for c in required if _is_blank(row.get(c))]
    if missing:
        raise ValueError(f"missing required columns {missing}")
    if row["che_do"] == "test" and allow_test:
        pass                                    # chỉ src/eval/lock.py được ghi dòng test (#114)
    elif row["che_do"] not in MODES:
        raise ValueError(f"che_do must be one of {MODES}, got {row['che_do']!r} (test is not used for evaluation)")

    needs_newline = not path.read_bytes().endswith(b"\n")
    with open(path, "a", encoding="utf-8", newline="") as f:
        if needs_newline:
            f.write("\n")
        csv.DictWriter(f, fieldnames=header, lineterminator="\n").writerow(row)
    return {c: row.get(c, "") for c in header}


def check_aligned(df: pd.DataFrame, base_df: pd.DataFrame, true_col: str = "label") -> None:
    """Hai file dự đoán phải cùng tin, cùng thứ tự: so recruitment_id (nếu có) và cột nhãn."""
    if len(df) != len(base_df):
        raise ValueError(f"row count differs: {len(df)} vs {len(base_df)}")
    for col in ("recruitment_id", true_col):
        if col in df and col in base_df and not (df[col].to_numpy() == base_df[col].to_numpy()).all():
            raise ValueError(f"column {col!r} differs between files (rows must align)")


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
                        help="CSV of the baseline system (same rows, same order); delta = preds - base")
    parser.add_argument("--n", type=int, default=N_BOOT, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--fig", default=None, help="save confusion matrix to reports/progress1/figures/<FIG>")
    args = parser.parse_args()

    df = pd.read_csv(args.preds, dtype=str, keep_default_na=False)
    base = None
    if args.base is not None:
        base_df = pd.read_csv(args.base, dtype=str, keep_default_na=False)
        try:
            check_aligned(df, base_df, args.true_col)
        except ValueError as e:
            raise SystemExit(f"--base: {e}")
        base = base_df[args.pred_col]
    rep = evaluate(df[args.true_col], df[args.pred_col], base, n=args.n, seed=args.seed)
    print(format_report(rep))
    if args.fig:
        from src.viz.style import save_fig

        ax = plot_confusion(df[args.true_col], df[args.pred_col])
        print(f"\nSaved {save_fig(ax.figure, args.fig, close=True)}")
