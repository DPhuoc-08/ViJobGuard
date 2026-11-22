"""B21 / RQ3: tỉ lệ đổi dự đoán do OCR và ngưỡng rà soát theo độ tin cậy OCR trên ảnh thật (#129).

Quy trình hai bước để ghi giá trị ngưỡng τ vào `reports/progress2/registry.csv` trước khi đo phần đánh giá:

1. Chọn τ chỉ trên phần chọn ngưỡng (không kiểm tra điểm hay dự đoán của phần đánh giá):
       python -m src.ocr.rq3 --points <points.csv> --preds-dir <preds_rq3> \
           --models b8_lr svm phobert --target-recall 0.8 --select-only --selection-out <selection.json>
   Ghi các giá trị τ in ra vào `reports/progress2/registry.csv` và commit trước bước 2.

2. Đánh giá một lần trên phần đánh giá bằng đúng τ đã đăng ký và ghi `B21_ocr_flip.md`:
       python -m src.ocr.rq3 --points <points.csv> --preds-dir <preds_rq3> \
           --models b8_lr svm phobert --selection-manifest <selection.json>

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
import json
import math
import os
import shlex
import sys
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


def prepare_free_texts(texts: Iterable[object]) -> list[str]:
    """Chuẩn hóa văn bản tự do cho cả hai nhánh RQ3 (bản chép chuẩn và OCR) bằng preprocess_free_text().

    Không dùng build_text() vì thêm "(trống)" cho 18 trường làm lệch dự đoán về WARNING (giao thức v4).
    """
    return [preprocess_free_text("" if pd.isna(text) else str(text)) for text in texts]


def write_image_preds(path: Path, image_ids: Iterable[str], proba, classes=None) -> Path:
    """Ghi một file dự đoán RQ3 (reference.csv hoặc ocr.csv) đúng schema và kiểm tra lại bằng read_image_preds()."""
    ids = [str(i) for i in image_ids]
    ordered = proba_in_label_order(proba, classes=classes)
    if len(ids) != len(ordered):
        raise ValueError(f"image_ids length ({len(ids)}) != proba rows ({len(ordered)})")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"image_id": ids, **{col: [repr(float(v)) for v in ordered[:, j]]
                                              for j, col in enumerate(PROB_COLS)}})
    frame.to_csv(path, index=False)
    read_image_preds(path)
    return path


def read_image_preds(path: Path, image_ids: Iterable[str] | None = None) -> pd.Series:
    """Nhãn dự đoán theo image_id từ một file dự đoán RQ3; dừng khi sai cột, trùng id hoặc xác suất không hợp lệ.

    Khi truyền `image_ids`, chỉ kiểm tra các dòng thuộc tập id đó.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(df.columns) != PRED_COLUMNS:
        raise ValueError(f"{path}: columns must be exactly {list(PRED_COLUMNS)}")
    if image_ids is not None:
        needed = set(map(str, image_ids))
        df = df[df["image_id"].isin(needed)].reset_index(drop=True)
        missing = needed - set(df["image_id"])
        if missing:
            raise ValueError(f"{path}: missing {len(missing)} requested image_id(s)")
    if df.empty or df["image_id"].duplicated().any():
        raise ValueError(f"{path}: needs one row per image_id (empty file or duplicated image_id)")
    try:
        probs = df[list(PROB_COLS)].to_numpy(dtype=float)
    except ValueError:
        raise ValueError(f"{path}: probabilities must be numbers in [0, 1]") from None
    if np.isnan(probs).any() or (probs < 0).any() or (probs > 1).any():
        raise ValueError(f"{path}: probabilities must be numbers in [0, 1]")
    if (np.abs(probs.sum(axis=1) - 1) > SUM_TOL).any():
        raise ValueError(f"{path}: probabilities of a row must sum to 1 (tolerance {SUM_TOL})")
    frame = pd.DataFrame(probs, columns=list(PROB_COLS))
    return pd.Series(predicted_labels(frame), index=df["image_id"], name="label")


def _read_real_points(path: Path) -> pd.DataFrame:
    columns = ["image_id", "group", "mean_conf", "cer"]
    df = pd.read_csv(path, dtype=str)
    missing = {"image_type", *columns} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    real = df.loc[df["image_type"] == "real", columns].reset_index(drop=True)
    if real.empty:
        raise ValueError(f"{path}: no real image")
    return real


def _validate_points(points: pd.DataFrame) -> pd.DataFrame:
    if points["image_id"].isna().any():
        raise ValueError("Real images need an image_id")
    if points["image_id"].duplicated().any():
        raise ValueError("Found duplicated image_id among real images")
    points = points.copy()
    for column in ("mean_conf", "cer"):
        try:
            points[column] = points[column].astype(float)
        except (TypeError, ValueError):
            raise ValueError(f"{column} must contain numbers or blanks") from None
        if np.isinf(points[column]).any():
            raise ValueError(f"{column} must contain finite numbers or blanks")
    return points


def load_points(path: Path) -> pd.DataFrame:
    """Điểm theo ảnh thật: image_id, group, mean_conf (có thể trống), cer."""
    return _validate_points(_read_real_points(path))


def flips_for_model(points: pd.DataFrame, model_dir: Path, *, subset: bool = False) -> pd.Series:
    """True khi dự đoán trên văn bản OCR khác dự đoán trên bản chép chuẩn, theo thứ tự dòng của `points`.

    `subset=True` chỉ kiểm tra dự đoán cho các `image_id` có trong `points`.
    """
    ids = set(points["image_id"])
    wanted = ids if subset else None
    labels = {source: read_image_preds(model_dir / f"{source}.csv", image_ids=wanted) for source in SOURCES}
    if not subset:
        for source, series in labels.items():
            if set(series.index) != ids:
                extra, lacking = set(series.index) - ids, ids - set(series.index)
                raise ValueError(f"{model_dir.name}/{source}.csv must cover exactly the real images: "
                                 f"{len(lacking)} missing, {len(extra)} extra")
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
    if groups.isna().any():
        raise ValueError("Real images need a source group")
    unique = np.array(sorted(groups.unique()), dtype=object)
    if len(unique) < 2:
        raise ValueError("Need at least two source groups to separate selection and evaluation")
    n_select = min(max(1, round(selection_fraction * len(unique))), len(unique) - 1)
    chosen = set(np.random.default_rng(seed).permutation(unique)[:n_select])
    return groups.isin(chosen)


def needs_review(conf: pd.Series, tau: float) -> pd.Series:
    """Ảnh thiếu điểm OCR luôn được chuyển rà; ảnh có điểm thì rà khi q < τ."""
    return conf.isna() | (conf < tau)


def select_threshold(conf: pd.Series, flip: pd.Series, target_recall: float) -> float | None:
    """τ nhỏ nhất mà tỉ lệ ảnh đổi dự đoán bị chuyển rà ≥ target_recall (ít ảnh phải rà nhất)."""
    if not 0 < target_recall <= 1:
        raise ValueError("target_recall must be in (0, 1]")
    if not flip.any():
        return None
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


def review_summary(conf: pd.Series, flip: pd.Series, tau: float | None, groups: pd.Series | None = None,
                   n_resamples=N_BOOT, seed=SEED) -> dict:
    counts = {"images": len(conf), "flips": int(flip.sum())}
    if tau is None:
        return {**counts, "sent to review": "N/A", "review %": "N/A", "flips caught [95% CI]": "N/A",
                "gain vs random pp [95% CI]": "N/A", "flip rate among auto-accepted %": "N/A"}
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
    return {**counts, "sent to review": int(review.sum()),
            "review %": round(review_rate, 1),
            "flips caught [95% CI]": caught_str,
            "gain vs random pp [95% CI]": gain_str,
            "flip rate among auto-accepted %": round(100 * flip[auto].mean(), 1) if auto.any() else None}


def select_thresholds_only(points: pd.DataFrame, preds_dir: Path, models: list[str],
                           target_recall: float, selection_fraction: float,
                           seed: int) -> tuple[dict[str, float | None], pd.DataFrame]:
    """Bước 1: chỉ dùng điểm và dự đoán thuộc phần chọn ngưỡng."""
    select = split_groups(points["group"], selection_fraction, seed)
    return _select_thresholds(points.loc[select], preds_dir, models, target_recall)


def _select_thresholds(sel_points: pd.DataFrame, preds_dir: Path, models: list[str],
                       target_recall: float) -> tuple[dict[str, float | None], pd.DataFrame]:
    sel_points = _validate_points(sel_points.reset_index(drop=True))
    taus, rows = {}, []
    for model in models:
        sel_flips = flips_for_model(sel_points, preds_dir / model, subset=True)
        tau = select_threshold(sel_points["mean_conf"], sel_flips, target_recall)
        taus[model] = tau
        rows.append({"model": f"`{model}`", "tau": repr(float(tau)) if tau is not None else "N/A",
                     **review_summary(sel_points["mean_conf"], sel_flips, tau, groups=sel_points["group"])})
    return taus, pd.DataFrame(rows).set_index("model")


def evaluation_threshold_table(points: pd.DataFrame, flips: dict, taus: dict[str, float | None],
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
        rows.append({"model": f"`{model}`", "tau": repr(float(tau)) if tau is not None else "N/A",
                     **review_summary(eval_points["mean_conf"], flag[eval_mask], tau, groups=eval_points["group"])})
    return pd.DataFrame(rows).set_index("model")


def build_report(points, flips, cer_edges, taus: dict[str, float | None], selection_fraction: float, seed: int) -> str:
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
            f"groups were split with seed {seed} and selection fraction {selection_fraction!r}. The evaluation split "
            f"contains {n_eval_images} images from {n_eval_groups} source groups. Each available tau was selected "
            "exclusively on the selection split (`--select-only`), recorded in `reports/progress2/registry.csv`, and "
            "applied once here to the evaluation split. Reviewing x% of images at random catches x% of flips in "
            "expectation, so `gain vs random pp = flips caught % - review %` measures the lift in percentage points "
            "over a random-review baseline; if its 95% CI includes 0, there is no evidence that OCR confidence "
            "outperforms random review. 95% CIs for flips caught and gain vs random use 1,000 bootstrap resamples of "
            "source groups. Models with zero selection flips show N/A for tau and threshold-based metrics. "
            "The deployed app uses the tau of the winning model selected at G2.\n\n"
            + md_table(review_part) + "\n")


def parse_edges(text: str) -> list[float]:
    edges = sorted(float(v) for v in text.split(",") if v.strip())
    if not edges or edges[0] <= 0 or len(set(edges)) != len(edges):
        raise argparse.ArgumentTypeError("--cer-bins needs distinct positive CER cut points, e.g. 0.1,0.25")
    return edges


def parse_taus(items: list[str], models: list[str]) -> dict[str, float | None]:
    taus = {}
    for item in items:
        if "=" not in item:
            raise ValueError("--tau entries must have form model=value")
        model, raw = item.split("=", 1)
        if not MODEL_ID.fullmatch(model):
            raise ValueError("Model ids in --tau must use lowercase letters, digits and underscores")
        if model in taus:
            raise ValueError(f"duplicate --tau entry for model {model!r}")
        if raw.lower() == "none":
            taus[model] = None
            continue
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"tau for {model!r} must be numeric or 'none'") from None
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"tau for {model!r} must be finite and >= 0")
        taus[model] = value
    missing = [m for m in models if m not in taus]
    extra = [m for m in taus if m not in models]
    if missing or extra:
        raise ValueError(f"--tau models must match --models exactly (missing={missing}, extra={extra})")
    return taus


def _split_group_lists(groups: pd.Series, selected: pd.Series) -> dict[str, list[str]]:
    return {"selection_groups": sorted(groups[selected].unique()),
            "eval_groups": sorted(groups[~selected].unique())}


def _load_selection_manifest(path: Path, models: list[str]) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ValueError("Selection manifest must be valid UTF-8 JSON") from None
    if not isinstance(manifest, dict):
        raise ValueError("Selection manifest must be a JSON object")
    seed = manifest.get("seed")
    frac = manifest.get("select_frac")
    target = manifest.get("target_recall")
    if type(seed) is not int or seed < 0:
        raise ValueError("Selection manifest seed must be a non-negative integer")
    if type(frac) not in (int, float) or not 0 < frac < 1:
        raise ValueError("Selection manifest select_frac must be in (0, 1)")
    if type(target) not in (int, float) or not 0 < target <= 1:
        raise ValueError("Selection manifest target_recall must be in (0, 1]")
    taus = manifest.get("taus")
    if not isinstance(taus, dict) or set(taus) != set(models):
        raise ValueError("Selection manifest tau models must match --models exactly")
    for tau in taus.values():
        if tau is not None and (type(tau) not in (int, float) or not 0 <= tau <= sys.float_info.max):
            raise ValueError("Selection manifest thresholds must be finite non-negative numbers or null")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build B21 (RQ3) by selecting thresholds, then evaluating them.")
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--preds-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--select-only", action="store_true",
                        help="Step 1: use selection-split scores and predictions to print tau per model for registry.csv")
    parser.add_argument("--target-recall", type=float,
                        help="Share of flipped images the review set must catch on the selection split (required with --select-only)")
    parser.add_argument("--tau", nargs="+",
                        help="Step 2: pre-registered thresholds as model=value or model=none (one per model)")
    parser.add_argument("--selection-out", type=Path, help="Step 1: save the split and thresholds as JSON")
    parser.add_argument("--selection-manifest", type=Path, help="Step 2: verify the split and use the saved thresholds")
    parser.add_argument("--select-frac", "--selection-fraction", dest="select_frac", type=float,
                        help="Fraction of source groups for selection (default: 0.5 or the manifest value)")
    parser.add_argument("--seed", type=int, help=f"Split seed (default: {SEED} or the manifest value)")
    parser.add_argument("--cer-bins", type=parse_edges, default=[0.1, 0.25])
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    for model in args.models:
        if not MODEL_ID.fullmatch(model):
            parser.error("Model ids must use lowercase letters, digits and underscores")
    if args.select_only and (args.tau or args.selection_manifest):
        parser.error("--select-only cannot be combined with --tau or --selection-manifest")
    if not args.select_only and args.selection_out:
        parser.error("--selection-out requires --select-only")
    if not args.select_only and not (args.tau or args.selection_manifest):
        parser.error("Specify --select-only (Step 1), or --tau or --selection-manifest (Step 2)")

    seed = SEED if args.seed is None else args.seed
    frac = 0.5 if args.select_frac is None else args.select_frac
    if args.select_only:
        if args.target_recall is None:
            parser.error("--select-only requires --target-recall")
        if args.selection_out is not None and os.path.lexists(args.selection_out):
            raise FileExistsError(f"Refusing to overwrite existing selection output: {args.selection_out}")
        points = _read_real_points(args.points)
        selected = split_groups(points["group"], frac, seed)
        taus, summary = _select_thresholds(points.loc[selected], args.preds_dir, args.models, args.target_recall)
        manifest_args = ""
        if args.selection_out is not None:
            manifest = {"seed": seed, "select_frac": frac, "target_recall": args.target_recall,
                        **_split_group_lists(points["group"], selected), "taus": taus}
            args.selection_out.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(args.selection_out, flags, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
            manifest_args = f" --selection-manifest {shlex.quote(str(args.selection_out))}"
        print("# RQ3 Step 1: thresholds from the selection split\n")
        print(md_table(summary))
        tau_args = " ".join(f"{m}={repr(float(tau)) if tau is not None else 'none'}" for m, tau in taus.items())
        print("Record these tau values in reports/progress2/registry.csv and commit before Step 2:\n"
              f"  --tau {tau_args} --seed {seed} --select-frac {frac!r}{manifest_args}")
        return 0

    if args.selection_manifest is not None:
        manifest = _load_selection_manifest(args.selection_manifest, args.models)
        for option, supplied, field in (("--seed", args.seed, "seed"),
                                        ("--select-frac", args.select_frac, "select_frac"),
                                        ("--target-recall", args.target_recall, "target_recall")):
            if supplied is not None and supplied != manifest[field]:
                raise ValueError(f"{option} does not match the selection manifest")
        seed, frac = manifest["seed"], manifest["select_frac"]
        taus = manifest["taus"]
        if args.tau is not None and parse_taus(args.tau, args.models) != taus:
            raise ValueError("--tau does not match the selection manifest")
        points = _read_real_points(args.points)
        selected = split_groups(points["group"], frac, seed)
        for field, expected in _split_group_lists(points["group"], selected).items():
            saved = manifest.get(field)
            if not isinstance(saved, list) or any(not isinstance(group, str) for group in saved) or sorted(saved) != expected:
                raise ValueError(f"Selection manifest {field} do not match the input split")
        points = _validate_points(points)
    else:
        try:
            taus = parse_taus(args.tau, args.models)
        except ValueError as exc:
            parser.error(str(exc))
        points = load_points(args.points)
    flips = {model: flips_for_model(points, args.preds_dir / model) for model in args.models}
    text = build_report(points, flips, args.cer_bins, taus, frac, seed)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    (args.figures_dir / "B21_ocr_flip.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved B21_ocr_flip.md to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from None
