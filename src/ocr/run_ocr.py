"""Run several recognizers on identical Paddle detection crops, with real model calls.

python -m src.ocr.run_ocr --dataset data/ocr_pairs/render_real_images_demo
python -m src.ocr.run_ocr --dataset data/ocr_pairs/real/originals
--dataset is either a folder with a manifest.json (images + reference texts, as
written by render.py) or a plain folder of images. Without references the run
still stores every recognized line; CER columns are then absent.
Model loading/download time is excluded; this is a first-pass run, not a
warmed-up latency benchmark. No fabricated fallback predictions are used.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from src.ocr.cer import character_errors
from src.ocr.prepare_models import DET_MODEL, MODEL_ROOT, REC_MODELS, missing_assets


ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {"paddlepaddle": "paddle", "paddleocr": "paddleocr",
            "vietocr": "vietocr", "torch": "torch", "jiwer": "jiwer",
            "opencv-python": "cv2", "torchvision": "torchvision"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def load_samples(dataset: Path) -> list:
    """Manifest rows, or one reference-free row per image when there is no manifest."""
    manifest = dataset / "manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8"))
    images = sorted(p for p in dataset.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No manifest.json and no images in {dataset}")
    return [dict(image_id=p.stem, crop_path=p.name, image_type=dataset.name) for p in images]


def payload(result):
    """PaddleX result objects expose dict-like keys; JSON exports wrap in res."""
    return result.get("res", result)


def order_regions(polygons):
    """Single-column screenshots: cluster near-equal vertical centers into rows."""
    rows = []
    for polygon in sorted(polygons, key=lambda p: float(np.asarray(p)[:, 1].mean())):
        p = np.asarray(polygon, dtype=np.float32)
        cy, height = float(p[:, 1].mean()), max(1., float(np.ptp(p[:, 1])))
        if rows and abs(cy - rows[-1][0]) <= min(height, rows[-1][1]) * 0.5:
            rows[-1][2].append(p)
        else:
            rows.append((cy, height, [p]))
    return [p for _, _, row in rows for p in sorted(row, key=lambda p: p[:, 0].min())]


def rectify(image, polygon):
    """Both recognizers receive the identical perspective-rectified pixel crop."""
    import cv2

    p = np.asarray(polygon, dtype=np.float32).reshape(4, 2)
    by_y = p[np.argsort(p[:, 1])]
    top, bottom = by_y[:2], by_y[2:]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    width = max(1, round(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl))))
    height = max(1, round(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr))))
    src = np.float32([tl, tr, br, bl])
    dst = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (width, height),
                               borderMode=cv2.BORDER_REPLICATE)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/ocr_pairs/runs")
    parser.add_argument("--det-model", default=DET_MODEL)
    parser.add_argument("--rec-model", nargs="+", default=list(REC_MODELS),
                        help="Paddle recognition models; each one is a pipeline")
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
        # Keep third-party model caches inside the writable project directory.
        cache = ROOT / "data/ocr_pairs/model_cache"
        for variable, folder in {"PADDLE_PDX_CACHE_HOME": "paddlex",
                                 "HF_HOME": "huggingface", "TORCH_HOME": "torch"}.items():
            (cache / folder).mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(variable, str(cache / folder))
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import TextDetection, TextRecognition
        from vietocr.tool.config import Cfg
        from vietocr.tool.predictor import Predictor
        import torch

        if min(args.torch_threads, args.paddle_threads, args.batch_size) < 1:
            raise ValueError("Thread counts and --batch-size must be positive")
        torch.set_num_threads(args.torch_threads)

        samples = load_samples(args.dataset)
        if (args.dataset / "manifest.json").is_file():
            status["manifest_sha256"] = hashlib.sha256(
                (args.dataset / "manifest.json").read_bytes()).hexdigest()
        status["reference_status"] = sorted({s.get("ground_truth_status", "no_reference")
                                             for s in samples})
        print("Loading local detector and recognizers", flush=True)
        detector = TextDetection(model_name=args.det_model,
                                 model_dir=str(args.models_dir / args.det_model), device="cpu",
                                 enable_mkldnn=False, cpu_threads=args.paddle_threads)
        recognizers = {f"paddle:{model}": TextRecognition(
            model_name=model, model_dir=str(args.models_dir / model), device="cpu",
            enable_mkldnn=False, cpu_threads=args.paddle_threads) for model in args.rec_model}
        config = Cfg.load_config_from_file(str(args.models_dir / "vietocr/config.yml"))
        config["device"] = "cpu"
        config["cnn"]["pretrained"] = False
        config["predictor"]["beamsearch"] = False
        vietocr = Predictor(config)
        for sample in samples:
            image_id = sample["image_id"]
            status["stage"] = f"inference:{image_id}"
            write_json(output / "run_status.json", status)
            crop_path = args.dataset / sample["crop_path"]
            reference = None
            if "ground_truth_path" in sample:
                reference_path = args.dataset / sample["ground_truth_path"]
                for path, key in [(reference_path, "ground_truth_sha256"), (crop_path, "crop_sha256")]:
                    if hashlib.sha256(path.read_bytes()).hexdigest() != sample[key]:
                        raise ValueError(f"Dataset changed after review: {path.name}")
                reference = reference_path.read_text(encoding="utf-8")
            rgb = np.array(Image.open(crop_path).convert("RGB"))
            start = perf_counter()
            detected = payload(list(detector.predict(str(crop_path)))[0])
            detection_s = perf_counter() - start
            boxes = order_regions(detected["dt_polys"])
            scores = {tuple(np.asarray(p).ravel()): float(s) for p, s in
                      zip(detected["dt_polys"], detected["dt_scores"], strict=True)}
            line_dir = output / "lines" / image_id
            line_dir.mkdir(parents=True)
            start = perf_counter()
            crops = [rectify(rgb, p) for p in boxes]
            crop_s = perf_counter() - start
            line_paths = []
            for index, crop in enumerate(crops):
                line_path = line_dir / f"{index:03d}.png"
                Image.fromarray(crop).save(line_path)
                line_paths.append(str(line_path))
            # Every pipeline reads the same line crops, batch by batch.
            texts = {pipeline: [] for pipeline in pipelines}
            confidences = {pipeline: [] for pipeline in pipelines}
            rec_s = {pipeline: 0. for pipeline in pipelines}
            for offset in range(0, len(crops), args.batch_size):
                for pipeline, recognizer in recognizers.items():
                    start = perf_counter()
                    predictions = [payload(p) for p in recognizer.predict(
                        line_paths[offset:offset + args.batch_size], batch_size=args.batch_size)]
                    rec_s[pipeline] += perf_counter() - start
                    texts[pipeline].extend(p["rec_text"] for p in predictions)
                    confidences[pipeline].extend(float(p["rec_score"]) for p in predictions)
                start = perf_counter()
                viet_texts, probabilities = vietocr.predict_batch(
                    [Image.fromarray(c) for c in crops[offset:offset + args.batch_size]],
                    return_prob=True)
                rec_s[viet_pipeline] += perf_counter() - start
                texts[viet_pipeline].extend(viet_texts)
                confidences[viet_pipeline].extend(float(p) for p in probabilities)
            if any(len(texts[pipeline]) != len(boxes) for pipeline in pipelines):
                raise ValueError("Recognizer outputs do not match shared detected regions")
            for pipeline in pipelines:
                lines = [dict(reading_order=index, polygon=box.tolist(), crop=line_paths[index],
                              detection_confidence=scores[tuple(box.ravel())],
                              text=texts[pipeline][index], confidence=confidences[pipeline][index])
                         for index, box in enumerate(boxes)]
                prediction = "\n".join(line["text"] for line in lines)
                errors = character_errors(reference, prediction) if reference is not None else {}
                metrics.append(dict(image_id=image_id, pipeline=pipeline, image_type=sample["image_type"],
                                    detected_regions=len(boxes), detection_s=detection_s,
                                    shared_crop_s=crop_s, recognition_s=rec_s[pipeline], **errors))
                records.append(dict(image_id=image_id, pipeline=pipeline, text=prediction, lines=lines))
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
