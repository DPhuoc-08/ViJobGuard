"""B21 / RQ3: tỉ lệ đổi dự đoán do OCR và ngưỡng rà soát theo độ tin cậy OCR trên ảnh thật (#129).

Quy trình hai bước để ghi giá trị ngưỡng τ vào `reports/progress2/registry.csv` trước khi đo phần đánh giá:

1. Chọn τ chỉ trên phần chọn ngưỡng (không đọc hay kiểm tra bất kỳ dòng nào của phần đánh giá):
       python -m src.ocr.rq3 --points <points.csv> --preds-dir <preds_rq3> \
           --models b8_lr svm phobert --target-recall 0.8 --select-only
   Ghi các giá trị τ in ra vào `reports/progress2/registry.csv` và commit trước bước 2.

2. Đánh giá một lần trên phần đánh giá bằng đúng τ đã đăng ký và ghi `B21_ocr_flip.md`:
       python -m src.ocr.rq3 --points <points.csv> --preds-dir <preds_rq3> \
           --models b8_lr svm phobert --tau b8_lr=<tau> svm=<tau> phobert=<tau>

Đầu vào, không chứa văn bản (giao thức v4):
- `--points`: CSV theo ảnh do `python -m src.ocr.confidence_cer ... --points-out` ghi (image_id, image_type, group,
  mean_conf, cer). Chỉ dùng các dòng `image_type == "real"`. `group` là tin nguồn; ảnh cùng tin luôn đi cùng nhau.
- `--preds-dir/<model_id>/reference.csv` và `ocr.csv`: dự đoán của cùng một mô hình đã cố định trên bản chép chuẩn và
  trên văn bản OCR của từng ảnh, cột đúng thứ tự `image_id,p_clean,p_warning,p_seeding`.
  Script sinh hai file này PHẢI đưa cả hai nhánh (bản chép chuẩn và văn bản OCR) qua `preprocess_free_text()`
  (hàm `prepare_free_texts()` bên dưới), KHÔNG đi qua `build_text()`. Với mô hình kết hợp, dùng biến thể bỏ cờ thiếu
  trường (plan-to-w10 v4). Nhãn dự đoán là argmax, hòa thì lấy nhãn đứng trước (giống `docs/pred_format.md`).

Bảng B21 gồm hai phần:
1. Tỉ lệ đổi dự đoán theo mô hình trên toàn bộ ảnh thật, KTC 95% bootstrap 1.000 lần theo tin nguồn, và theo các khoảng
   CER cố định trước (`--cer-bins`). Đổi dự đoán không đồng nghĩa dự đoán sai; Macro F1 cần nhãn phân loại chuẩn.
2. Ngưỡng rà soát theo từng mô hình trên phần đánh giá: ảnh có điểm OCR q < τ hoặc thiếu điểm được chuyển người rà.
   Báo cáo số ảnh, số ca đổi dự đoán, tỉ lệ chuyển rà, tỉ lệ bắt ca đổi dự đoán kèm KTC 95% bootstrap theo tin nguồn,
   độ lợi so với đường cơ sở rà ngẫu nhiên (`gain vs random pp = flips caught % - review %`, vì rà ngẫu nhiên x% ảnh
   kỳ vọng bắt được x% ca đổi dự đoán; KTC 95% chứa 0 nghĩa là chưa có bằng chứng độ tin cậy OCR hiệu quả hơn rà
   ngẫu nhiên), và tỉ lệ đổi dự đoán trong phần tự động. Mỗi mô hình có ngưỡng τ riêng; app triển khai dùng τ của mô
   hình được chọn ở G2.

Không dùng ảnh dựng ở #45 (văn bản lấy từ tập test) để chọn ngưỡng; ΔMacro F1 trên ảnh dựng từ test chỉ tính sau G4 (#136).
"""
import argparse
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean import preprocess_free_text
from src.eda.missing import md_table
from src.eval.preds import MODEL_ID, PROB_COLS, SUM_TOL, predicted_labels, proba_in_label_order

ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = ROOT / "reports" / "progress2" / "figures"
PRED_COLUMNS = ("image_id", *PROB_COLS)
SOURCES = ("reference", "ocr")
N_BOOT = 1000
SEED = 42


def prepare_free_texts(texts: Iterable[str]) -> list[str]:
    """Chuẩn hóa văn bản tự do cho cả hai nhánh RQ3 (bản chép chuẩn và OCR) bằng preprocess_free_text().

    Không dùng build_text() vì thêm "(trống)" cho 18 trường làm lệch dự đoán về WARNING (giao thức v4).
    """
    return [preprocess_free_text(str(text)) for text in texts]


def write_image_preds(path: Path, image_ids: Iterable[str], proba, classes=None) -> Path:
    """Ghi một file dự đoán RQ3 (reference.csv hoặc ocr.csv) đúng schema và kiểm tra lại bằng read_image_preds()."""
    ids = [str(i) for i in image_ids]
    ordered = proba_in_label_order(proba, classes=classes)
    if len(ids) != len(ordered):
        raise ValueError(f"image_ids length ({len(ids)}) != proba rows ({len(ordered)})")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"image_id": ids, **{col: [f"{v:.6f}" for v in ordered[:, j]]
                                              for j, col in enumerate(PROB_COLS)}})
    frame.to_csv(path, index=False)
    read_image_preds(path)
    return path


def read_image_preds(path: Path, image_ids: Iterable[str] | None = None) -> pd.Series:
    """Nhãn dự đoán theo image_id từ một file dự đoán RQ3; dừng khi sai cột, trùng id hoặc xác suất không hợp lệ.

    Khi truyền `image_ids`, chỉ lọc và đọc/kiểm tra đúng các dòng thuộc tập id đó (không đụng tới các dòng khác).
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(df.columns) != PRED_COLUMNS:
        raise ValueError(f"{path}: columns must be exactly {list(PRED_COLUMNS)}, got {list(df.columns)}")
    if df.empty or df["image_id"].duplicated().any():
        raise ValueError(f"{path}: needs one row per image_id (empty file or duplicated image_id)")
    if image_ids is not None:
        needed = set(map(str, image_ids))
        missing = sorted(needed - set(df["image_id"]))
        if missing:
            raise ValueError(f"{path}: missing {len(missing)} requested image_id(s) (e.g. {missing[:3]})")
        df = df[df["image_id"].isin(needed)].reset_index(drop=True)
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


def flips_for_model(points: pd.DataFrame, model_dir: Path, *, subset: bool = False) -> pd.Series:
    """True khi dự đoán trên văn bản OCR khác dự đoán trên bản chép chuẩn, theo thứ tự dòng của `points`.

    `subset=True` chỉ đọc đúng các `image_id` có trong `points` (dùng cho bước `--select-only` để không đọc phần đánh giá).
    """
    ids = set(points["image_id"])
    wanted = ids if subset else None
    labels = {source: read_image_preds(model_dir / f"{source}.csv", image_ids=wanted) for source in SOURCES}
    if not subset:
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


def group_bootstrap_recall(review: pd.Series, flip: pd.Series, groups: pd.Series,
                           n_resamples=N_BOOT, seed=SEED) -> tuple[float, float]:
    """KTC 95% bootstrap theo tin nguồn cho tỉ lệ bắt ca đổi dự đoán (caught / flips).

    Bỏ qua các lần lấy mẫu lại không có ca đổi dự đoán nào; trả (nan, nan) nếu mẫu không có ca đổi dự đoán.
    """
    if not flip.any():
        return float("nan"), float("nan")
    frame = pd.DataFrame({"caught": (review & flip).astype(int), "flips": flip.astype(int), "g": groups})
    per_group = frame.groupby("g")[["caught", "flips"]].sum()
    caught, flips = per_group["caught"].to_numpy(), per_group["flips"].to_numpy()
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(flips), (n_resamples, len(flips)))
    denom = flips[index].sum(axis=1)
    valid = denom > 0
    if not valid.any():
        return float("nan"), float("nan")
    recalls = caught[index][valid].sum(axis=1) / denom[valid]
    low, high = np.percentile(recalls, [2.5, 97.5])
    return float(low), float(high)


def group_bootstrap_gain_over_random(review: pd.Series, flip: pd.Series, groups: pd.Series,
                                     n_resamples=N_BOOT, seed=SEED) -> tuple[float, float]:
    """KTC 95% bootstrap theo tin nguồn cho độ lợi so với rà ngẫu nhiên: (caught / flips) - (reviewed / total).

    Rà ngẫu nhiên x% ảnh kỳ vọng bắt được x% ca đổi dự đoán; KTC chứa 0 nghĩa là chưa có bằng chứng độ tin cậy OCR
    tốt hơn chọn ngẫu nhiên. Bỏ qua lần lấy mẫu không có ca đổi dự đoán; trả (nan, nan) nếu không có ca đổi dự đoán.
    """
    if not flip.any():
        return float("nan"), float("nan")
    frame = pd.DataFrame({"caught": (review & flip).astype(int), "flips": flip.astype(int),
                          "reviewed": review.astype(int), "total": 1, "g": groups})
    per_group = frame.groupby("g")[["caught", "flips", "reviewed", "total"]].sum()
    caught = per_group["caught"].to_numpy()
    flips = per_group["flips"].to_numpy()
    reviewed = per_group["reviewed"].to_numpy()
    total = per_group["total"].to_numpy()
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(flips), (n_resamples, len(flips)))
    flips_sum = flips[index].sum(axis=1)
    total_sum = total[index].sum(axis=1)
    valid = (flips_sum > 0) & (total_sum > 0)
    if not valid.any():
        return float("nan"), float("nan")
    gains = (caught[index][valid].sum(axis=1) / flips_sum[valid]) - (reviewed[index][valid].sum(axis=1) / total_sum[valid])
    low, high = np.percentile(gains, [2.5, 97.5])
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


def _fmt_signed_pp(value: float) -> str:
    """Định dạng hiệu số phần trăm có dấu; chuẩn hóa -0.0 thành +0.0."""
    rounded = round(float(value), 1) + 0.0
    return f"{rounded:+.1f}"


def review_summary(conf: pd.Series, flip: pd.Series, tau: float, groups: pd.Series | None = None,
                   n_resamples=N_BOOT, seed=SEED) -> dict:
    review = needs_review(conf, tau)
    auto = ~review
    caught = int((review & flip).sum())
    review_rate = 100 * review.mean()
    if flip.any():
        rate = 100 * review[flip].mean()
        gain = rate - review_rate
        if groups is not None:
            low, high = group_bootstrap_recall(review, flip, groups, n_resamples=n_resamples, seed=seed)
            gain_low, gain_high = group_bootstrap_gain_over_random(review, flip, groups,
                                                                   n_resamples=n_resamples, seed=seed)
            if math.isnan(low) or math.isnan(high):
                caught_str = f"{caught}/{int(flip.sum())} ({rate:.1f}% [N/A])"
            else:
                caught_str = f"{caught}/{int(flip.sum())} ({rate:.1f}% [{100 * low:.1f}, {100 * high:.1f}])"
            if math.isnan(gain_low) or math.isnan(gain_high):
                gain_str = f"{_fmt_signed_pp(gain)} [N/A]"
            else:
                gain_str = f"{_fmt_signed_pp(gain)} [{_fmt_signed_pp(100 * gain_low)}, {_fmt_signed_pp(100 * gain_high)}]"
        else:
            caught_str = f"{caught}/{int(flip.sum())} ({rate:.1f}%)"
            gain_str = _fmt_signed_pp(gain)
    else:
        caught_str = "0/0 (N/A)"
        gain_str = "N/A"
    return {"images": len(conf), "flips": int(flip.sum()), "sent to review": int(review.sum()),
            "review %": round(review_rate, 1),
            "flips caught [95% CI]": caught_str,
            "gain vs random pp [95% CI]": gain_str,
            "flip rate among auto-accepted %": round(100 * flip[auto].mean(), 1) if auto.any() else None}


def select_thresholds_only(points: pd.DataFrame, preds_dir: Path, models: list[str],
                           target_recall: float, selection_fraction: float, seed: int) -> tuple[dict[str, float], pd.DataFrame]:
    """Bước 1: chỉ đọc phần chọn ngưỡng để tìm τ của từng mô hình; tuyệt đối không đọc dòng nào của phần đánh giá."""
    select = split_groups(points["group"], selection_fraction, seed)
    sel_points = points.loc[select].reset_index(drop=True)
    taus, rows = {}, []
    for model in models:
        sel_flips = flips_for_model(sel_points, preds_dir / model, subset=True)
        tau = select_threshold(sel_points["mean_conf"], sel_flips, target_recall)
        taus[model] = tau
        rows.append({"model": f"`{model}`", "tau": f"{tau:.6f}",
                     **review_summary(sel_points["mean_conf"], sel_flips, tau, groups=sel_points["group"])})
    return taus, pd.DataFrame(rows).set_index("model")


def evaluation_threshold_table(points: pd.DataFrame, flips: dict, taus: dict[str, float],
                               selection_fraction: float, seed: int) -> pd.DataFrame:
    """Bước 2: đo hiệu quả của các ngưỡng τ đã đăng ký trên đúng phần đánh giá (không chọn lại τ)."""
    select = split_groups(points["group"], selection_fraction, seed)
    eval_mask = ~select
    eval_points = points.loc[eval_mask]
    rows = []
    for model, flag in flips.items():
        if model not in taus:
            raise ValueError(f"Missing pre-registered --tau value for model {model!r}")
        tau = taus[model]
        rows.append({"model": f"`{model}`", "tau": round(tau, 4),
                     **review_summary(eval_points["mean_conf"], flag[eval_mask], tau, groups=eval_points["group"])})
    return pd.DataFrame(rows).set_index("model")


def build_report(points, flips, cer_edges, taus: dict[str, float], selection_fraction: float, seed: int) -> str:
    flip_part = flip_table(points, flips, cer_edges)
    review_part = evaluation_threshold_table(points, flips, taus, selection_fraction, seed)
    select = split_groups(points["group"], selection_fraction, seed)
    n_eval_images = int((~select).sum())
    n_eval_groups = int(points.loc[~select, "group"].nunique())
    groups = points["group"].nunique()
    return ("# B21: OCR-induced prediction flips and the OCR-confidence review threshold (real images)\n\n"
            f"{len(points)} real images from {groups} source groups. Both the human-transcript branch and the OCR "
            "branch are normalized with `preprocess_free_text()` (never `build_text()`); combined models use the "
            "variant without missing-field flags. A flip is a different predicted label on the OCR text than on the "
            "human transcript for the same frozen model; a flip is not necessarily an error. 95% CI from "
            f"{N_BOOT:,} bootstrap resamples of source groups, seed {SEED}.\n\n"
            + md_table(flip_part.reset_index().set_index("model")) +
            "\n## Manual-review threshold (evaluation split)\n\n"
            "Images whose mean OCR confidence q is below tau, or that have no confidence, go to manual review. Source "
            f"groups were split with seed {seed}: {selection_fraction:.0%} of groups for selection, and the remaining "
            f"{n_eval_images} images ({n_eval_groups} source groups) for evaluation. Each model's tau was selected "
            "exclusively on the selection split (`--select-only`), recorded in `reports/progress2/registry.csv`, and "
            "applied once here to the evaluation split. Reviewing x% of images at random catches x% of flips in "
            "expectation, so `gain vs random pp = flips caught % - review %` measures the lift in percentage points "
            "over a random-review baseline; if its 95% CI includes 0, there is no evidence that OCR confidence "
            "outperforms random review. 95% CIs for flips caught and gain vs random use 1,000 bootstrap resamples of "
            "source groups. Each model has its own threshold tau; the deployed app uses the tau of the winning model "
            "selected at G2.\n\n"
            + md_table(review_part) + "\n")


def parse_edges(text: str) -> list[float]:
    edges = sorted(float(v) for v in text.split(",") if v.strip())
    if not edges or edges[0] <= 0 or len(set(edges)) != len(edges):
        raise argparse.ArgumentTypeError("--cer-bins needs distinct positive CER cut points, e.g. 0.1,0.25")
    return edges


def parse_taus(items: list[str], models: list[str]) -> dict[str, float]:
    taus = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--tau entry {item!r} must have form model=value")
        model, raw = item.split("=", 1)
        if not MODEL_ID.match(model):
            raise ValueError(f"invalid model id in --tau: {model!r}")
        if model in taus:
            raise ValueError(f"duplicate --tau entry for model {model!r}")
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"tau for {model!r} must be finite and >= 0, got {raw!r}")
        taus[model] = value
    missing = [m for m in models if m not in taus]
    extra = [m for m in taus if m not in models]
    if missing or extra:
        raise ValueError(f"--tau models must match --models exactly (missing={missing}, extra={extra})")
    return taus


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build B21 (RQ3) in two steps: --select-only, then --tau evaluation.")
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--preds-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--select-only", action="store_true",
                        help="Step 1: read only the selection split, print tau per model for registry.csv, do not evaluate")
    parser.add_argument("--target-recall", type=float,
                        help="Share of flipped images the review set must catch on the selection split (required with --select-only)")
    parser.add_argument("--tau", nargs="+",
                        help="Step 2: pre-registered thresholds as model=value (one per model) to evaluate once on evaluation split")
    parser.add_argument("--selection-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cer-bins", type=parse_edges, default=[0.1, 0.25])
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    for model in args.models:
        if not MODEL_ID.match(model):
            parser.error(f"model id {model!r} must be lowercase letters, digits and underscores")
    if args.select_only and args.tau:
        parser.error("Cannot combine --select-only and --tau; select and commit tau to registry.csv before evaluation")
    if not args.select_only and not args.tau:
        parser.error("Specify either --select-only (Step 1) or --tau model=value ... (Step 2)")
    points = load_points(args.points)
    if args.select_only:
        if args.target_recall is None:
            parser.error("--select-only requires --target-recall")
        taus, summary = select_thresholds_only(points, args.preds_dir, args.models,
                                               args.target_recall, args.selection_fraction, args.seed)
        print("# RQ3 Step 1: selection split only (evaluation split was NOT read)\n")
        print(md_table(summary))
        tau_args = " ".join(f"{m}={taus[m]:.6f}" for m in args.models)
        print(f"Record these tau values in reports/progress2/registry.csv and commit before Step 2:\n  --tau {tau_args}")
        return 0
    try:
        taus = parse_taus(args.tau, args.models)
    except ValueError as exc:
        parser.error(str(exc))
    flips = {model: flips_for_model(points, args.preds_dir / model) for model in args.models}
    text = build_report(points, flips, args.cer_bins, taus, args.selection_fraction, args.seed)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    (args.figures_dir / "B21_ocr_flip.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved B21_ocr_flip.md to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
