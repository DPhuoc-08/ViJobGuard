"""Score the paired OCR Macro F1 changes on the synthetic test images after G4 (#129).

Use rq3_predict --synthetic-dataset to generate reference.csv, clean.csv and noisy.csv
per frozen model, using the same weights and free-text preprocessing for all three.
Each prediction represents a source post, with its rendered pages joined in order.
The G4 test predictions on structured inputs measure a different comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import yaml

from src.eval import lock
from src.eval.evaluate import macro_f1, paired_bootstrap
from src.eval.preds import MODEL_ID
from src.ocr.rq3 import read_image_preds


QUALITIES = ("clean", "noisy")
BRANCHES = ("reference", *QUALITIES)


def load_layout(dataset: Path) -> dict:
    """Index complete clean/noisy page pairs by source post."""
    rows = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty synthetic image manifest")
    posts: dict = {}
    image_ids = set()
    for row in rows:
        quality, page, count = row["quality"], row["page_index"], row["page_count"]
        ident, post = row["image_id"], row["source_group_id"]
        if (row["source_kind"] != "frozen_test_split" or quality not in QUALITIES
                or row["image_type"] != f"synthetic_{quality}" or not ident or not post
                or not isinstance(page, int) or not isinstance(count, int) or not 1 <= page <= count):
            raise ValueError("Invalid synthetic test image manifest row")
        pages = posts.setdefault(str(post), {})
        if (page, quality) in pages or ident in image_ids:
            raise ValueError("Duplicate page or image ID in synthetic image manifest")
        pages[page, quality] = row
        image_ids.add(ident)
    for pages in posts.values():
        count = max(page for page, _ in pages)
        expected = {(page, quality) for page in range(1, count + 1) for quality in QUALITIES}
        if (pages.keys() != expected or any(row["page_count"] != count for row in pages.values())
                or any(pages[page, "clean"]["ground_truth_sha256"] != pages[page, "noisy"]["ground_truth_sha256"]
                       for page in range(1, count + 1))):
            raise ValueError("Incomplete or inconsistent synthetic page pairs")
    return posts


def load_synthetic_texts(dataset: Path, ocr_csv: Path, *, pipeline: str) -> tuple[list[str], dict[str, list[str]]]:
    """Join pages in manifest order, retaining empty OCR outputs as model inputs."""
    dataset = dataset.resolve()
    posts = load_layout(dataset)
    status = json.loads(ocr_csv.with_name("run_status.json").read_text(encoding="utf-8"))
    if status.get("status") != "completed" or status.get("manifest_sha256") != lock.sha256_file(dataset / "manifest.json"):
        raise ValueError("OCR run must be complete and match the synthetic dataset manifest")
    by_image = {row["image_id"]: row["image_type"] for pages in posts.values() for row in pages.values()}
    ocr = {}
    with ocr_csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["pipeline"] != pipeline:
                continue
            ident = row["image_id"]
            if ident in ocr or by_image.get(ident) != row["image_type"]:
                raise ValueError("Duplicate or unexpected synthetic OCR image")
            ocr[ident] = row["text"]
    if ocr.keys() != by_image.keys():
        raise ValueError("OCR output must cover all synthetic images")

    ids = sorted(posts)
    texts = {branch: [] for branch in BRANCHES}
    for post in ids:
        manifest_pages = posts[post]
        count = len(manifest_pages) // len(QUALITIES)
        pages = {branch: [] for branch in BRANCHES}
        for page in range(1, count + 1):
            ref = manifest_pages[page, "clean"]
            path = (dataset / ref["ground_truth_path"]).resolve()
            if not path.is_relative_to(dataset) or lock.sha256_file(path) != ref["ground_truth_sha256"]:
                raise ValueError("Synthetic reference does not match its manifest")
            pages["reference"].append(path.read_text(encoding="utf-8"))
            for quality in QUALITIES:
                pages[quality].append(ocr[manifest_pages[page, quality]["image_id"]])
        for branch in BRANCHES:
            texts[branch].append("\n".join(pages[branch]))
    return ids, texts


def load_g4(manifest_path: Path, marker_path: Path) -> tuple[dict, dict]:
    """Read the manifest that was used to open the test set."""
    if not marker_path.is_file():
        raise ValueError("G4 has not been run. Obtain the test lock marker first.")
    marker = yaml.safe_load(marker_path.read_text(encoding="utf-8"))
    manifest = lock.load_manifest(manifest_path)
    models = [entry["model_id"] for entry in manifest["models"]]
    version = manifest.get("data_version")
    if (not isinstance(marker, dict) or not version or marker.get("data_version") != version
            or marker.get("models") != models or marker.get("manifest_sha256") != lock.sha256_file(manifest_path)):
        raise ValueError("G4 test lock marker does not match the frozen model manifest")
    return manifest, marker


def score(dataset: Path, preds_dir: Path, manifest_path: Path, marker_path: Path,
          splits_dir: Path | None = None) -> str:
    """Check G4 and prediction alignment before reading labels. Return aggregate Markdown only."""
    manifest, marker = load_g4(manifest_path, marker_path)
    models = marker["models"]

    ids = sorted(load_layout(dataset))
    predictions = {}
    for model_id in models:
        if not MODEL_ID.fullmatch(model_id):
            raise ValueError("Invalid model ID in the freeze manifest")
        for branch in BRANCHES:
            labels = read_image_preds(preds_dir / model_id / f"{branch}.csv")
            if set(labels.index) != set(ids):
                raise ValueError(f"{model_id}/{branch}.csv must cover exactly the synthetic source posts")
            predictions[model_id, branch] = labels.loc[ids].to_numpy()
    labels = lock.read_test_labels(version=marker["data_version"], splits_dir=splits_dir, marker_path=marker_path)
    by_post = labels.set_index("recruitment_id")["label"]
    if not by_post.index.is_unique or len(by_post) != marker.get("n_test") or not set(ids) <= set(by_post.index):
        raise ValueError("Test labels do not match the G4 test set and synthetic source posts")
    truth = by_post.loc[ids].to_numpy()

    lines = [
        "# RQ3 — ΔMacro F1 trên ảnh dựng từ tập test",
        "",
        f"Mẫu ghép cặp gồm {len(ids)} tin. Mỗi tin có một dự đoán sau khi ghép các trang theo thứ tự.",
        "Hiệu số lấy Macro F1 trên văn bản OCR trừ Macro F1 trên văn bản gốc. "
        "Khoảng tin cậy 95% dùng bootstrap ghép cặp theo tin. "
        "So sánh này đo ảnh hưởng của nhiễu OCR trên ảnh dựng.",
        "",
        "| Mô hình | Dạng ảnh | Số tin | Macro F1 văn bản gốc | Macro F1 OCR | ΔMacro F1 | Cận dưới 95% | Cận trên 95% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in models:
        reference = predictions[model_id, "reference"]
        reference_f1 = macro_f1(truth, reference)
        for quality in QUALITIES:
            ocr = predictions[model_id, quality]
            result = paired_bootstrap(truth, reference, ocr)
            lines.append(
                f"| {model_id} | {quality} | {len(ids)} | {reference_f1:.4f} | {macro_f1(truth, ocr):.4f} | "
                f"{result['delta']:+.4f} | {result['ci_low']:+.4f} | {result['ci_high']:+.4f} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Folder containing the synthetic image manifest")
    parser.add_argument("--preds-dir", required=True, type=Path, help="Synthetic predictions from rq3_predict")
    parser.add_argument("--manifest", default=lock.MANIFEST_PATH, type=Path)
    parser.add_argument("--marker", default=lock.MARKER_PATH, type=Path)
    parser.add_argument("--splits-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New Markdown report path")
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            raise FileExistsError(f"Output report already exists: {args.out}")
        result = score(args.dataset, args.preds_dir, args.manifest, args.marker, args.splits_dir)
        with args.out.open("x", encoding="utf-8") as report:
            report.write(result)
    except (ValueError, OSError, lock.LockError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
