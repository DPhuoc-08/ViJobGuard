"""CPU latency/RAM benchmark for #117; never read transcripts or save OCR text.

Linux only (ru_maxrss is KiB). Supply your own local model and image directories.
Selections and numeric metrics go to --output; use an ignored private directory.
"""

import argparse
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import resource
import statistics
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, process_time

from PIL import Image, ImageDraw, ImageFont

from src.ocr.engine import EngineConfig
from src.ocr.pipeline import OCRPipeline, decode_image


def timed(call):
    wall, cpu = perf_counter(), process_time()
    result = call()
    return result, {"wall_s": perf_counter() - wall, "cpu_s": process_time() - cpu,
                    "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


@contextlib.contextmanager
def quiet_backend():
    """Silence Python and native backend output, including unexpected user text."""
    sys.stdout.flush()
    sys.stderr.flush()
    with open(os.devnull, "w") as null:
        saved = [os.dup(fd) for fd in (1, 2)]
        try:
            for fd in (1, 2):
                os.dup2(null.fileno(), fd)
            with contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
                yield
        finally:
            for fd, original in zip((1, 2), saved, strict=True):
                os.dup2(original, fd)
                os.close(original)


def select_images(root, count):
    files = sorted(p for p in root.rglob("*") if p.is_file() and
                   p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"})
    if len(files) < count:
        raise ValueError("Not enough images for the requested sample count")
    return files[:count]  # Select before inference, without looking at text or references.


def public_smoke_image():
    image = Image.new("RGB", (1000, 180), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=32)
    draw.text((30, 25), "OCR PIPELINE TEST", fill="black", font=font)
    draw.text((30, 90), "Synthetic public text 123", fill="black", font=font)
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def check_schema(result):
    assert set(result) == {"text", "lines", "mean_conf"}
    assert isinstance(result["text"], str)
    for line in result["lines"]:
        assert set(line) == {"text", "conf"} and isinstance(line["text"], str)
        assert line["conf"] is None or isinstance(line["conf"], (int, float))
    json.dumps(result, allow_nan=False)
    return len(result["lines"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=EngineConfig().cache_dir)
    parser.add_argument("--real-images", type=Path, required=True)
    parser.add_argument("--synthetic-images", type=Path, required=True)
    parser.add_argument("--real-count", type=int, default=3)
    parser.add_argument("--synthetic-count", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--paddle-threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("This RSS conversion is defined for Linux only")
    if min(args.real_count, args.synthetic_count, args.repeats) < 1:
        parser.error("Sample counts and repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite evidence from an earlier measurement.
    metrics_path = args.output / "metrics.json"
    if metrics_path.exists():
        parser.error("Output already contains metrics.json; choose a fresh directory")
    settings = EngineConfig(models_dir=args.models_dir, cache_dir=args.cache_dir,
                            torch_threads=args.torch_threads, paddle_threads=args.paddle_threads,
                            batch_size=args.batch_size)
    selected = [("real", p) for p in select_images(args.real_images, args.real_count)]
    selected += [("synthetic", p) for p in select_images(args.synthetic_images, args.synthetic_count)]
    packages = ["paddlepaddle", "paddleocr", "vietocr", "torch", "torchvision", "Pillow",
                "numpy", "opencv-python", "setuptools"]
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    report = dict(status="starting", started_utc=datetime.now(timezone.utc).isoformat(),
                  source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ("engine.py", "pipeline.py", "benchmark_pipeline.py")},
                  python=sys.version, platform=platform.platform(), cpu=cpu,
                  logical_cpus=os.cpu_count(), versions={p: importlib.metadata.version(p) for p in packages},
                  config={k: str(v) if isinstance(v, Path) else v for k, v in asdict(settings).items()},
                  device="cpu", paddle_enable_mkldnn=False, repeats=args.repeats,
                  ram_method="Linux RUSAGE_SELF.ru_maxrss / 1024: cumulative process peak RSS MiB; "
                             "includes imports, native allocations, models and inference; excludes child processes",
                  inference_timing="ocr_image including validation/decode and RGB/BGR conversion; "
                                   "excludes file read, model loading and schema checks",
                  selection="lexicographically first paths, chosen before inference; no references read",
                  selections=[dict(group=g, path=str(p.resolve())) for g, p in selected], images=[])
    def save():
        metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save()
    pipeline = OCRPipeline(settings)
    smoke = public_smoke_image()
    decode_image(smoke)  # Validate generated input before explicit model loading.
    try:
        report.update(status="running", stage="model_loading")
        save()
        with quiet_backend():
            _, report["cold_model_load"] = timed(pipeline.load_models)
            import torch
            import cv2
            report["runtime_threads"] = dict(torch_intraop=torch.get_num_threads(),
                torch_interop=torch.get_num_interop_threads(), opencv=cv2.getNumThreads(),
                cpu_affinity_count=len(os.sched_getaffinity(0)))
            result, report["first_inference"] = timed(lambda: pipeline.ocr_image(smoke))
            report["smoke_lines"] = check_schema(result)
            assert report["smoke_lines"] > 0 and result["text"].strip(), "Synthetic smoke found no text"
            del result
        save()
        print("Actual engine synthetic smoke passed; model loading measured", flush=True)
        for group, path in [("public_smoke", None), *selected]:
            # No .txt files, references or manifest contents are opened.
            data = smoke if path is None else path.read_bytes()
            rgb = decode_image(data)
            entry = dict(group=group, path=None if path is None else str(path.resolve()),
                         width=int(rgb.shape[1]), height=int(rgb.shape[0]), encoded_bytes=len(data), warm=[])
            del rgb
            report["images"].append(entry)
            report["stage"] = f"inference:{group}"
            save()
            with quiet_backend():
                result, entry["warmup"] = timed(lambda: pipeline.ocr_image(data))
                entry["line_count"] = check_schema(result)
                del result
                save()
                for _ in range(args.repeats):
                    result, measurement = timed(lambda: pipeline.ocr_image(data))
                    check_schema(result)
                    del result
                    entry["warm"].append(measurement)
                    save()
            print(f"Measured {group} sample: {len(entry['warm'])} warm calls", flush=True)
        report["summary"] = {}
        for group in ("public_smoke", "real", "synthetic"):
            images = [im for im in report["images"] if im["group"] == group]
            calls = [m for im in images for m in im["warm"]]
            report["summary"][group] = dict(images=len(images), calls=len(calls),
                mean_wall_s=statistics.fmean(m["wall_s"] for m in calls),
                min_wall_s=min(m["wall_s"] for m in calls), max_wall_s=max(m["wall_s"] for m in calls),
                mean_cpu_s=statistics.fmean(m["cpu_s"] for m in calls))
        report["process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        report["status"] = "completed"
        report["stage"] = "completed"
        save()
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        save()
        print("Benchmark failed; see private numeric metrics and runtime configuration", file=sys.stderr)
        return 1
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
