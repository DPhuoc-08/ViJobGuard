"""Run OCR on a folder of images and write ocr_outputs.csv (issue #44).

python -m src.ocr.run_ocr --dataset data/ocr_pairs/real/originals --image-type real
python -m src.ocr.run_ocr --dataset data/ocr_pairs/synthetic_test_v2
The engine is the one chosen in docs/ocr_notes.md: PP-OCRv5_mobile_det finds the
text lines and VietOCR vgg_transformer reads them. --rec-model adds Paddle
recognizers that read the same line crops, for comparison.

--dataset is a plain folder of images, or a folder with a manifest.json as written
by render.py. A reference text is used when it exists: the file named in the
manifest, or <image name>.txt next to the image (or in --references). Without a
reference the CER columns are absent.

A new folder under --output receives: ocr_outputs.csv (one row per image and
pipeline: image_id, recognized text, confidence of every line, run time),
Real-image CSV rows include SHA-256 fingerprints of the image and any reference used.
The run also writes predictions.json (every line with its polygon), run_status.json (versions,
settings), lines/ (line crops). Model loading time is excluded from the timings.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from src.ocr.engine import (EngineConfig, load_engine, clean_confidence, order_regions, payload, rectify)
from src.ocr.cer import character_errors
from src.ocr.prepare_models import DET_MODEL, MODEL_ROOT, REC_MODELS, missing_assets
from src.ocr.reference_preflight import IMAGE_SUFFIXES


ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {"paddlepaddle": "paddle", "paddleocr": "paddleocr",
            "vietocr": "vietocr", "torch": "torch", "jiwer": "jiwer",
            "opencv-python": "cv2", "torchvision": "torchvision"}


def load_samples(dataset: Path, references: Path | None = None, image_type: str | None = None) -> list:
    """Manifest rows, or one row per image of a plain folder.

    In a plain folder an image gets a reference when <image name>.txt exists next to it
    or in `references`; ground_truth_path is then relative to the dataset folder.
    """
    dataset = Path(dataset)
    manifest = dataset / "manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8"))
    images = sorted(p for p in dataset.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No manifest.json and no images in {dataset}")
    seen_stems = {}
    samples = []
    for image in images:
        if image.stem in seen_stems:
            raise ValueError(f"Duplicate image files for stem {image.stem} in {dataset}")
        seen_stems[image.stem] = image.name
        sample = dict(image_id=image.stem, crop_path=image.name, image_type=image_type or dataset.name)
        text = Path(references or dataset) / f"{image.stem}.txt"
        if text.is_file():
            sample["ground_truth_path"] = os.path.relpath(text, dataset)
        samples.append(sample)
    return samples


def output_row(image_id, pipeline, image_type, lines, detection_s, shared_crop_s, recognition_s,
               reference=None) -> dict:
    """One ocr_outputs.csv row: recognized text, per-line confidence, run time, CER if scored."""
    text = "\n".join(line["text"] for line in lines)
    row = dict(image_id=image_id, pipeline=pipeline, image_type=image_type, text=text,
               line_confidences=json.dumps([line["confidence"] for line in lines]),
               detected_regions=len(lines), detection_s=detection_s, shared_crop_s=shared_crop_s,
               recognition_s=recognition_s, runtime_s=detection_s + shared_crop_s + recognition_s)
    if reference is not None:
        row.update(character_errors(reference, text))
    return row


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    # Images without a reference have no CER columns; keep one header for all rows.
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--references", type=Path,
                        help="Folder with <image name>.txt transcripts when they are not next to the images")
    parser.add_argument("--image-type", help="Label for images of a plain folder, e.g. real; default: folder name")
    parser.add_argument("--output", type=Path, default=ROOT / "data/ocr_pairs/runs")
    parser.add_argument("--det-model", default=DET_MODEL)
    parser.add_argument("--rec-model", nargs="*", default=[], choices=REC_MODELS, metavar="MODEL",
                        help="Extra Paddle recognizers to compare on the same line crops: "
                             + ", ".join(REC_MODELS))
    parser.add_argument("--viet-model", default="vgg_transformer")
    parser.add_argument("--models-dir", type=Path, default=MODEL_ROOT)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--paddle-threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    output = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True, exist_ok=False)
    viet_pipeline = f"vietocr:{args.viet_model}"
    pipelines = [f"paddle:{model}" for model in args.rec_model] + [viet_pipeline]
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    status = dict(status="starting", python=sys.version, platform=platform.platform(),
                  versions=versions, device="cpu", config=vars(args).copy(), pipelines=pipelines,
                  protocol="shared_detection_and_rectified_crops",
                  timing="first_pass_model_inference_excludes_model_loading")
    status["paddle_enable_mkldnn"] = False
    status["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in status["config"].items()}
    missing = [module for module in PACKAGES.values() if importlib.util.find_spec(module) is None]
    if missing:
        status.update(status="blocked_missing_dependencies", missing_modules=missing,
                      install_hint="Install requirements-ocr.txt in the selected Python environment")
        write_json(output / "run_status.json", status)
        print(f"BLOCKED: missing {', '.join(missing)}. Status: {output}", flush=True)
        return 2
    records, metrics = [], []
    missing_models = missing_assets(args.models_dir, (args.det_model, *args.rec_model))
    if missing_models:
        status.update(status="blocked_missing_model_assets", missing_model_files=missing_models,
                      prepare_hint="python -m src.ocr.prepare_models")
        write_json(output / "run_status.json", status)
        print("BLOCKED: model weights are not downloaded. Run python -m src.ocr.prepare_models", flush=True)
        return 2
    status.update(status="running", stage="loading_models", completed_images=0)
    write_json(output / "run_status.json", status)
    try:
        samples = load_samples(args.dataset, args.references, args.image_type)
        if (args.dataset / "manifest.json").is_file():
            status["manifest_sha256"] = hashlib.sha256(
                (args.dataset / "manifest.json").read_bytes()).hexdigest()
        status["reference_status"] = sorted({
            s.get("ground_truth_status", "transcript_file" if "ground_truth_path" in s else "no_reference")
            for s in samples})
        print("Loading local detector and recognizers", flush=True)
        engine = load_engine(EngineConfig(
            models_dir=args.models_dir, det_model=args.det_model, viet_model=args.viet_model,
            rec_models=tuple(args.rec_model), torch_threads=args.torch_threads,
            paddle_threads=args.paddle_threads, batch_size=args.batch_size))
        for sample in samples:
            image_id = sample["image_id"]
            status["stage"] = f"inference:{image_id}"
            write_json(output / "run_status.json", status)
            crop_path = args.dataset / sample["crop_path"]
            image_bytes = crop_path.read_bytes()
            image_sha = hashlib.sha256(image_bytes).hexdigest()
            if "crop_sha256" in sample and image_sha != sample["crop_sha256"]:
                raise ValueError(f"Dataset changed after review: {crop_path.name}")
            reference = None
            reference_sha = None
            if "ground_truth_path" in sample:
                reference_path = args.dataset / sample["ground_truth_path"]
                reference_bytes = reference_path.read_bytes()
                reference_sha = hashlib.sha256(reference_bytes).hexdigest()
                if "ground_truth_sha256" in sample and reference_sha != sample["ground_truth_sha256"]:
                    raise ValueError(f"Dataset changed after review: {reference_path.name}")
                reference = reference_bytes.decode("utf-8")
            with Image.open(io.BytesIO(image_bytes)) as image:
                rgb = np.array(image.convert("RGB"))
            # Real-input fingerprints bind both detection and recognition to the bytes read above.
            real = sample["image_type"] == "real"
            inference = engine.infer(rgb, detection_input=None if real else str(crop_path),
                                     line_dir=output / "lines" / image_id)
            for pipeline in pipelines:
                lines = inference["lines"][pipeline]
                row = output_row(image_id, pipeline, sample["image_type"], lines, inference["detection_s"],
                                 inference["shared_crop_s"], inference["recognition_s"][pipeline], reference)
                if real:
                    row["image_sha256"] = image_sha
                    if reference_sha is not None:
                        row["reference_sha256"] = reference_sha
                metrics.append(row)
                records.append(dict(image_id=image_id, pipeline=pipeline, text=row["text"], lines=lines))
            # Checkpoint raw predictions and metrics after each complete image.
            write_json(output / "predictions.json", records)
            status["completed_images"] = len(metrics) // len(pipelines)
            write_json(output / "run_status.json", status)
            write_csv(output / "ocr_outputs.csv", metrics)
            print(f"Completed inference: {image_id}", flush=True)
        status.update(status="completed", image_count=len(samples))
    except Exception as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                      completed_images=len(metrics) // len(pipelines))
        write_json(output / "run_status.json", status)
        raise
    write_json(output / "run_status.json", status)
    print(f"Saved predictions and per-image metrics to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
