"""H13: quan hệ giữa độ tin cậy OCR (trung bình theo ảnh) và CER, theo loại ảnh (#47, đầu vào RQ3 #129).

    python -m src.ocr.confidence_cer data/ocr_pairs/b7_runs/<run ảnh dựng> data/ocr_pairs/b7_runs/<run ảnh thật>
    python -m src.ocr.confidence_cer <các run> --data-root <thư mục chứa synthetic_test_v2/ và real/>

Đọc các lượt run_ocr.py đã hoàn tất qua `load_runs` của B7, nên cùng một kiểm tra văn bản chuẩn
(số ký tự đã chấm, SHA-256 của manifest) được áp dụng; văn bản chuẩn lệch thì dừng.

Độ tin cậy của một ảnh là trung bình độ tin cậy các dòng mà bộ nhận dạng trả về (`line_confidences`);
dòng không có điểm (NaN lúc chạy, lưu thành null) bị bỏ qua. Ảnh không có dòng nào có điểm được
đếm riêng, không được gán điểm 0 hay 1.

Mỗi loại ảnh một dòng: số ảnh đã chấm, số ảnh thiếu điểm, trung vị độ tin cậy, hệ số Spearman giữa
độ tin cậy và CER kèm KTC 95% bootstrap 1.000 lần. Mỗi lần lấy mẫu lại theo tin nguồn
(`source_group_id`; ảnh không có nhóm là một nhóm riêng), giống B7. Bảng và hình chỉ mô tả;
ngưỡng "cần rà soát thủ công" thuộc RQ3 (#129) và phải chọn trên phần ảnh thật được tách riêng,
không chọn bằng hình này.
"""
import argparse
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.eda.missing import md_table
from src.ocr.cer_table import (
    DATA_ROOT,
    HASH_FIELDS,
    ORDER,
    load_approved_inventory,
    load_runs,
    verify_approved_completeness,
    verify_approved_run,
)
from src.viz.style import ROOT

FIGURES_DIR = ROOT / "reports" / "progress2" / "figures"
DEFAULT_PIPELINE = "vietocr:vgg_transformer"
LABELS = {"synthetic_clean": "Ảnh dựng sạch", "synthetic_noisy": "Ảnh dựng nhiễu", "real": "Ảnh chụp màn hình thật"}
COLORS = {"synthetic_clean": "#1971c2", "synthetic_noisy": "#e67700", "real": "#c92a2a"}
CORRELATION_COLUMNS = ["image type", "images", "images without confidence", "source groups",
                       "median confidence", "Spearman rho", "95% CI low", "95% CI high"]
NO_CONFIDENCE = "No OCR lines have a confidence score."



def mean_confidence(line_confidences) -> float | None:
    """Trung bình điểm các dòng có điểm hữu hạn; không có dòng nào thì trả None."""
    values = json.loads(line_confidences) if isinstance(line_confidences, str) else line_confidences
    scores = [float(v) for v in values or [] if v is not None and math.isfinite(float(v))]
    return sum(scores) / len(scores) if scores else None


def image_points(rows, pipeline=DEFAULT_PIPELINE, groups=None) -> pd.DataFrame:
    """Một dòng cho mỗi ảnh đã chấm của `pipeline`: loại ảnh, nhóm nguồn, độ tin cậy trung bình, CER."""
    groups = groups or {}
    points = []
    for row in rows:
        if row.get("pipeline") != pipeline or not row.get("reference_chars"):
            continue
        chars = int(row["reference_chars"])
        points.append(dict(image_id=row["image_id"], image_type=row["image_type"],
                           group=groups.get(row["image_id"], row["image_id"]),
                           mean_conf=mean_confidence(row.get("line_confidences") or "[]"),
                           cer=int(row["edits"]) / chars, reference_chars=chars))
    columns = ["image_id", "image_type", "group", "mean_conf", "cer", "reference_chars"]
    frame = pd.DataFrame(points, columns=columns)
    if frame["image_id"].duplicated().any():
        duplicated = sorted(frame.loc[frame["image_id"].duplicated(), "image_id"].unique())
        raise ValueError("Duplicate image_id for one pipeline: " + ", ".join(duplicated[:5]))
    return frame


def spearman(x, y) -> float:
    """Hệ số Spearman (Pearson trên hạng, hạng trung bình khi trùng); nan khi dưới 3 điểm hoặc hằng số."""
    x, y = pd.Series(x, dtype=float).reset_index(drop=True), pd.Series(y, dtype=float).reset_index(drop=True)
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return float("nan")
    return float(np.corrcoef(x.rank(), y.rank())[0, 1])


def spearman_ci(points: pd.DataFrame, n_resamples=1000, seed=42) -> tuple[float, float]:
    """KTC 95% bootstrap theo nhóm nguồn; bỏ các lần lấy mẫu không tính được hệ số."""
    by_group = [part for _, part in points.groupby("group", sort=True)]
    if len(by_group) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        sample = pd.concat([by_group[i] for i in rng.integers(0, len(by_group), len(by_group))])
        value = spearman(sample["mean_conf"], sample["cer"])
        if math.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def correlation_table(points: pd.DataFrame, n_resamples=1000, seed=42) -> pd.DataFrame:
    """Một dòng cho mỗi loại ảnh có ảnh đã chấm, theo thứ tự của B7."""
    table = []
    image_types = set() if points.empty else set(points["image_type"])
    kinds = [k for k in ORDER if k in image_types] + sorted(image_types - set(ORDER))
    for kind in kinds:
        part = points[points["image_type"] == kind]
        scored = part.dropna(subset=["mean_conf"])
        rho = spearman(scored["mean_conf"], scored["cer"])
        low, high = spearman_ci(scored, n_resamples, seed)
        table.append({"image type": kind, "images": len(part), "images without confidence": len(part) - len(scored),
                      "source groups": scored["group"].nunique(),
                      "median confidence": round(float(scored["mean_conf"].median()), 3) if len(scored) else None,
                      "Spearman rho": round(rho, 3) if math.isfinite(rho) else None,
                      "95% CI low": round(low, 3) if math.isfinite(low) else None,
                      "95% CI high": round(high, 3) if math.isfinite(high) else None})
    return pd.DataFrame(table, columns=CORRELATION_COLUMNS).set_index("image type")


def plot(points: pd.DataFrame, path: Path) -> Path:
    """Biểu đồ phân tán độ tin cậy trung bình (trục x) và CER % (trục y), mỗi loại ảnh một ô."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.viz.style import apply_style, save_fig

    apply_style()
    scored = points.dropna(subset=["mean_conf"])
    kinds = [k for k in ORDER if k in set(scored["image_type"])] + sorted(set(scored["image_type"]) - set(ORDER))
    if not kinds:
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.set_axis_off()
        ax.text(0.5, 0.5, NO_CONFIDENCE, ha="center", va="center", transform=ax.transAxes)
        return save_fig(fig, Path(path).resolve(), close=True)
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds), 3.8), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        part = scored[scored["image_type"] == kind]
        ax.scatter(part["mean_conf"], part["cer"] * 100, s=14, alpha=0.6, color=COLORS.get(kind, "#495057"))
        ax.set_title(f"{LABELS.get(kind, kind)} (n={len(part)})")
        ax.set_xlabel("Độ tin cậy OCR trung bình theo ảnh")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("CER (%)")
    fig.tight_layout()
    return save_fig(fig, Path(path).resolve(), close=True)


def build_report(points: pd.DataFrame, sources, pipeline=DEFAULT_PIPELINE,
                 registration_commit: str | None = None) -> str:
    table = correlation_table(points)
    if table.empty:
        raise ValueError("No image with a reference text for the selected pipeline")
    empty_state = f"{NO_CONFIDENCE}\n\n" if points["mean_conf"].isna().all() else ""
    commit_note = f"\nRegistration commit: `{registration_commit}` (`H13`).\n" if registration_commit else ""
    return ("# H13: OCR confidence and CER by image type\n\n"
            f"Pipeline `{pipeline}`. Confidence is the mean recognizer score of the lines of an image; lines "
            "without a score are skipped and images without any scored line are counted, not imputed. "
            "Spearman rho between confidence and CER per image, 95% CI from 1,000 bootstrap resamples of "
            "source groups. Descriptive only: the manual-review threshold of RQ3 is selected on a held-out "
            "part of the real images, not from this table.\n\n"
            + empty_state + md_table(table) + "\n## Runs\n\n" + "\n".join(sources) + "\n" + commit_note)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build H13 (OCR confidence vs CER) from completed run_ocr runs.")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--pipeline", default=DEFAULT_PIPELINE)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--registration-commit",
                        help="Optional git commit hash where pre-run hypothesis H13 was registered")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="Folder holding synthetic_test_v2/ and real/ (default: data/ocr_pairs of the repo)")
    parser.add_argument("--reference-provenance", type=Path,
                        help="Merged provenance or preflight JSON containing approved real input hashes")
    parser.add_argument("--points-out", type=Path,
                        help="Also write the per-image points (image_id, image_type, group, mean_conf, cer, "
                             "reference_chars) as CSV for RQ3; ids and numbers only, store outside Git")
    args = parser.parse_args(argv)
    approved = None
    verify_run = None
    if args.reference_provenance:
        approved = load_approved_inventory(args.reference_provenance)
        verify_run = partial(verify_approved_run, approved=approved, data_root=args.data_root)
    rows, sources, _, _, groups = load_runs(args.runs, args.data_root, verify_run=verify_run)
    if approved is not None:
        verify_approved_completeness(rows, approved, pipeline=args.pipeline)
    points = image_points(rows, args.pipeline, groups)
    text = build_report(points, sources, args.pipeline, registration_commit=args.registration_commit)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    (args.figures_dir / "H13_confidence_cer.md").write_text(text, encoding="utf-8")
    figure = plot(points, args.figures_dir / "H13_confidence_cer.png")
    if args.points_out:
        args.points_out.parent.mkdir(parents=True, exist_ok=True)
        points.to_csv(args.points_out, index=False)
        print(f"Saved {len(points)} image points to {args.points_out}")
    print(text)
    print(f"Saved H13_confidence_cer.md and {figure.name} to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
