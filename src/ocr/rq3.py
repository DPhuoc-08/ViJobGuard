"""B21 / RQ3: tỉ lệ đổi dự đoán do OCR và ngưỡng rà soát theo độ tin cậy OCR trên ảnh thật (#129).

    python -m src.ocr.rq3 --points <điểm theo ảnh từ H13> --preds-dir <thư mục dự đoán RQ3> \
        --models b8_lr svm phobert --target-recall <giá trị đã đăng ký>

Đầu vào, không chứa văn bản:
- `--points`: CSV theo ảnh do `python -m src.ocr.confidence_cer ... --points-out` ghi (image_id, image_type, group,
  mean_conf, cer). Chỉ dùng các dòng `image_type == "real"`. `group` là tin nguồn; ảnh cùng tin luôn đi cùng nhau.
- `--preds-dir/<model_id>/reference.csv` và `ocr.csv`: dự đoán của cùng một mô hình đã cố định trên bản chép chuẩn và
  trên văn bản OCR của từng ảnh, cột đúng thứ tự `image_id,p_clean,p_warning,p_seeding`. Nhãn dự đoán là argmax, hòa
  thì lấy nhãn đứng trước (giống `docs/pred_format.md`). Mỗi ảnh thật phải có đúng một dòng ở cả hai file.

Bảng B21 gồm hai phần:
1. Tỉ lệ đổi dự đoán theo mô hình, KTC 95% bootstrap 1.000 lần theo tin nguồn, và theo các khoảng CER cố định trước
   (`--cer-bins`). Đổi dự đoán không đồng nghĩa dự đoán sai; Macro F1 cần nhãn phân loại chuẩn và không tính ở đây.
2. Ngưỡng rà soát: ảnh có điểm OCR q < τ hoặc thiếu điểm được chuyển người rà. Các tin nguồn được chia ngẫu nhiên
   (seed cố định) thành phần chọn ngưỡng và phần đánh giá. Trên phần chọn, τ là giá trị nhỏ nhất (ít ảnh phải rà nhất)
   mà tỉ lệ ảnh đổi dự đoán được chuyển rà đạt `--target-recall`. τ được đo một lần trên phần đánh giá và không chọn
   lại theo phần này. Tiêu chí, tỉ lệ chia, seed và các khoảng CER phải được ghi vào registry trước khi chạy.

Không dùng ảnh dựng ở #45 (văn bản lấy từ tập test) để chọn ngưỡng; ΔMacro F1 trên ảnh dựng từ test chỉ tính sau G4 (#136).
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.eda.missing import md_table
from src.eval.preds import MODEL_ID, PROB_COLS, SUM_TOL, predicted_labels

ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = ROOT / "reports" / "progress2" / "figures"
PRED_COLUMNS = ("image_id", *PROB_COLS)
SOURCES = ("reference", "ocr")
N_BOOT = 1000
SEED = 42


def read_image_preds(path: Path) -> pd.Series:
    """Nhãn dự đoán theo image_id từ một file dự đoán RQ3; dừng khi sai cột, trùng id hoặc xác suất không hợp lệ."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(df.columns) != PRED_COLUMNS:
        raise ValueError(f"{path}: columns must be exactly {list(PRED_COLUMNS)}, got {list(df.columns)}")
    if df.empty or df["image_id"].duplicated().any():
        raise ValueError(f"{path}: needs one row per image_id (empty file or duplicated image_id)")
    probs = df[list(PROB_COLS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if np.isnan(probs).any() or (probs < 0).any() or (probs > 1).any():
        raise ValueError(f"{path}: probabilities must be numbers in [0, 1]")
    if (np.abs(probs.sum(axis=1) - 1) > SUM_TOL).any():
        raise ValueError(f"{path}: probabilities of a row must sum to 1 (tolerance {SUM_TOL})")
    frame = pd.DataFrame(probs, columns=list(PROB_COLS))
    return pd.Series(predicted_labels(frame), index=df["image_id"], name="label")


def load_points(path: Path) -> pd.DataFrame:
    """Điểm theo ảnh thật: image_id, group, mean_conf (có thể trống), cer."""
    df = pd.read_csv(path, dtype={"image_id": str, "group": str})
    missing = {"image_id", "image_type", "group", "mean_conf", "cer"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    real = df[df["image_type"] == "real"].reset_index(drop=True)
    if real.empty:
        raise ValueError(f"{path}: no real image")
    if real["image_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated image_id among real images")
    return real[["image_id", "group", "mean_conf", "cer"]]


def flips_for_model(points: pd.DataFrame, model_dir: Path) -> pd.Series:
    """True khi dự đoán trên văn bản OCR khác dự đoán trên bản chép chuẩn, theo thứ tự dòng của `points`."""
    labels = {source: read_image_preds(model_dir / f"{source}.csv") for source in SOURCES}
    ids = set(points["image_id"])
    for source, series in labels.items():
        if set(series.index) != ids:
            extra, lacking = sorted(set(series.index) - ids), sorted(ids - set(series.index))
            raise ValueError(f"{model_dir.name}/{source}.csv must cover exactly the real images: "
                             f"{len(lacking)} missing (e.g. {lacking[:3]}), {len(extra)} extra (e.g. {extra[:3]})")
    order = points["image_id"]
    return pd.Series(labels["ocr"].loc[order].to_numpy() != labels["reference"].loc[order].to_numpy(),
                     index=points.index, name="flip")


def group_bootstrap_rate(flags: pd.Series, groups: pd.Series, n_resamples=N_BOOT, seed=SEED) -> tuple[float, float]:
    """KTC 95% của tỉ lệ cờ True, lấy mẫu lại cả tin nguồn."""
    per_group = pd.DataFrame({"k": flags.astype(int), "g": groups}).groupby("g")["k"].agg(["sum", "count"])
    hits, sizes = per_group["sum"].to_numpy(), per_group["count"].to_numpy()
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(hits), (n_resamples, len(hits)))
    rates = hits[index].sum(axis=1) / sizes[index].sum(axis=1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(low), float(high)


def cer_bin_labels(edges) -> list[str]:
    bounds = [0.0, *edges, math.inf]
    return [f"CER < {bounds[1]:.0%}" if i == 0 else
            (f"CER ≥ {bounds[i]:.0%}" if math.isinf(bounds[i + 1]) else f"{bounds[i]:.0%} ≤ CER < {bounds[i + 1]:.0%}")
            for i in range(len(bounds) - 1)]


def flip_table(points: pd.DataFrame, flips: dict, cer_edges) -> pd.DataFrame:
    """Một dòng mỗi mô hình: số ảnh, số ảnh đổi dự đoán, tỉ lệ % [KTC 95%], và k/n (%) trong từng khoảng CER."""
    edges = sorted(cer_edges)
    bins = pd.cut(points["cer"], [-math.inf, *edges, math.inf], right=False, labels=cer_bin_labels(edges))
    rows = []
    for model, flag in flips.items():
        low, high = group_bootstrap_rate(flag, points["group"])
        row = {"model": f"`{model}`", "images": len(flag), "flips": int(flag.sum()),
               "flip rate % [95% CI]": f"{100 * flag.mean():.1f} [{100 * low:.1f}, {100 * high:.1f}]"}
        for label in bins.cat.categories:
            part = flag[bins == label]
            row[label] = f"{int(part.sum())}/{len(part)}" + (f" ({100 * part.mean():.1f}%)" if len(part) else "")
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def split_groups(groups: pd.Series, selection_fraction: float, seed: int) -> pd.Series:
    """True cho ảnh thuộc phần chọn ngưỡng. Chia theo tin nguồn, nên mọi ảnh của một tin ở cùng một phía."""
    if not 0 < selection_fraction < 1:
        raise ValueError("selection_fraction must be between 0 and 1")
    unique = np.array(sorted(groups.unique()), dtype=object)
    if len(unique) < 2:
        raise ValueError("Need at least two source groups to separate selection and evaluation")
    n_select = min(max(1, round(selection_fraction * len(unique))), len(unique) - 1)
    chosen = set(np.random.default_rng(seed).permutation(unique)[:n_select])
    return groups.isin(chosen)


def needs_review(conf: pd.Series, tau: float) -> pd.Series:
    """Ảnh thiếu điểm OCR luôn được chuyển rà; ảnh có điểm thì rà khi q < τ."""
    return conf.isna() | (conf < tau)


def select_threshold(conf: pd.Series, flip: pd.Series, target_recall: float) -> float:
    """τ nhỏ nhất mà tỉ lệ ảnh đổi dự đoán bị chuyển rà ≥ target_recall (ít ảnh phải rà nhất)."""
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be in (0, 1]")
    if not flip.any():
        raise ValueError("The selection part has no flipped prediction; the threshold cannot be selected")
    values = np.sort(conf.dropna().unique())
    candidates = [0.0, *(np.nextafter(v, math.inf) for v in values)]   # τ ngay trên q để rà cả ảnh có q đúng bằng giá trị đó
    for tau in candidates:
        if needs_review(conf, tau)[flip].mean() >= target_recall:
            return float(tau)
    raise AssertionError("Reviewing every image always reaches full recall")


def review_summary(conf: pd.Series, flip: pd.Series, tau: float) -> dict:
    review = needs_review(conf, tau)
    auto = ~review
    return {"images": len(conf), "flips": int(flip.sum()), "sent to review": int(review.sum()),
            "review %": round(100 * review.mean(), 1),
            "flips caught %": round(100 * review[flip].mean(), 1) if flip.any() else None,
            "flip rate among auto-accepted %": round(100 * flip[auto].mean(), 1) if auto.any() else None}


def threshold_table(points: pd.DataFrame, flips: dict, target_recall: float, selection_fraction: float,
                    seed: int) -> pd.DataFrame:
    """Mỗi mô hình hai dòng: phần chọn ngưỡng (để đối chiếu) và phần đánh giá (kết quả báo cáo), cùng τ."""
    select = split_groups(points["group"], selection_fraction, seed)
    rows = []
    for model, flag in flips.items():
        tau = select_threshold(points.loc[select, "mean_conf"], flag[select], target_recall)
        for part, mask in (("selection", select), ("evaluation", ~select)):
            rows.append({"model": f"`{model}`", "part": part, "tau": round(tau, 4),
                         **review_summary(points.loc[mask, "mean_conf"], flag[mask], tau)})
    return pd.DataFrame(rows).set_index("model")


def build_report(points, flips, cer_edges, target_recall, selection_fraction, seed) -> str:
    flip_part = flip_table(points, flips, cer_edges)
    review_part = threshold_table(points, flips, target_recall, selection_fraction, seed)
    groups = points["group"].nunique()
    return ("# B21: OCR-induced prediction flips and the OCR-confidence review threshold (real images)\n\n"
            f"{len(points)} real images from {groups} source groups. A flip is a different predicted label on the OCR "
            "text than on the human transcript for the same frozen model; a flip is not necessarily an error. 95% CI "
            f"from {N_BOOT:,} bootstrap resamples of source groups, seed {SEED}.\n\n"
            + md_table(flip_part.reset_index().set_index("model")) +
            "\n## Manual-review threshold\n\n"
            "Images whose mean OCR confidence q is below tau, or that have no confidence, go to manual review. Source "
            f"groups were split with seed {seed}: {selection_fraction:.0%} of groups for selection, the rest for "
            f"evaluation. On the selection part tau is the smallest value whose review set catches at least "
            f"{target_recall:.0%} of the flipped images; it is applied once to the evaluation part, which is the "
            "reported result.\n\n"
            + md_table(review_part) + "\n")


def parse_edges(text: str) -> list[float]:
    edges = sorted(float(v) for v in text.split(",") if v.strip())
    if not edges or edges[0] <= 0 or len(set(edges)) != len(edges):
        raise argparse.ArgumentTypeError("--cer-bins needs distinct positive CER cut points, e.g. 0.1,0.25")
    return edges


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build B21 (RQ3) from per-image OCR points and RQ3 predictions.")
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--preds-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--target-recall", type=float, required=True,
                        help="Share of flipped images the review set must catch on the selection part (registered)")
    parser.add_argument("--selection-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cer-bins", type=parse_edges, default=[0.1, 0.25])
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    for model in args.models:
        if not MODEL_ID.match(model):
            parser.error(f"model id {model!r} must be lowercase letters, digits and underscores")
    points = load_points(args.points)
    flips = {model: flips_for_model(points, args.preds_dir / model) for model in args.models}
    text = build_report(points, flips, args.cer_bins, args.target_recall, args.selection_fraction, args.seed)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    (args.figures_dir / "B21_ocr_flip.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved B21_ocr_flip.md to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
