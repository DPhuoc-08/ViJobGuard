"""Shared CPU OCR engine for the batch CLI and byte-oriented app pipeline.

Ordering, rectification, batching and timings are extracted from run_ocr.py.
Heavy model imports occur only in load_engine; importing this module is cheap.
"""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DET_MODEL = "PP-OCRv5_mobile_det"


@dataclass(frozen=True)
class EngineConfig:
    models_dir: Path = field(default_factory=lambda: ROOT / "data/ocr_pairs/models")
    cache_dir: Path = field(default_factory=lambda: ROOT / "data/ocr_pairs/model_cache")
    torch_threads: int = 1
    paddle_threads: int = 1
    batch_size: int = 8
    det_model: str = DET_MODEL
    viet_model: str = "vgg_transformer"
    rec_models: tuple[str, ...] = ()

    def __post_init__(self):
        if min(self.torch_threads, self.paddle_threads, self.batch_size) < 1:
            raise ValueError("Thread counts and batch size must be positive")
        object.__setattr__(self, "models_dir", Path(self.models_dir).expanduser().resolve())
        object.__setattr__(self, "cache_dir", Path(self.cache_dir).expanduser().resolve())


def load_engine(settings: EngineConfig):
    """Load checked local assets; never invoke a model download helper."""
    from src.ocr.prepare_models import missing_assets

    if missing_assets(settings.models_dir, (settings.det_model, *settings.rec_models)):
        raise FileNotFoundError("OCR model assets are missing or incomplete; configure models_dir "
                                "after running python -m src.ocr.prepare_models")
    for variable, folder in {"PADDLE_PDX_CACHE_HOME": "paddlex",
                             "HF_HOME": "huggingface", "TORCH_HOME": "torch"}.items():
        (settings.cache_dir / folder).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(variable, str(settings.cache_dir / folder))
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import TextDetection, TextRecognition
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor
    import torch

    torch.set_num_threads(settings.torch_threads)
    detector = TextDetection(model_name=settings.det_model,
                             model_dir=str(settings.models_dir / settings.det_model), device="cpu",
                             enable_mkldnn=False, cpu_threads=settings.paddle_threads)
    recognizers = {f"paddle:{model}": TextRecognition(
        model_name=model, model_dir=str(settings.models_dir / model), device="cpu",
        enable_mkldnn=False, cpu_threads=settings.paddle_threads) for model in settings.rec_models}
    config = Cfg.load_config_from_file(str(settings.models_dir / "vietocr/config.yml"))
    config["device"] = "cpu"
    config["cnn"]["pretrained"] = False
    config["predictor"]["beamsearch"] = False
    # Prepared YAML can contain an absolute path from another workstation.
    config["weights"] = str(settings.models_dir / "vietocr/vgg_transformer.pth")
    return OCREngine(detector, Predictor(config), recognizers,
                     batch_size=settings.batch_size, viet_model=settings.viet_model)


def clean_confidence(value):
    """A recognizer can return NaN for an empty line; store that as missing, not as a number."""
    value = float(value)
    return value if math.isfinite(value) else None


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


def _warp_perspective_numpy(image, src, dst, width, height):
    """Pure-NumPy bilinear perspective warp with replicate border when cv2 is not installed."""
    rows, rhs = [], []
    for (xd, yd), (xs, ys) in zip(dst, src, strict=True):
        rows.append([xd, yd, 1.0, 0.0, 0.0, 0.0, -xs * xd, -xs * yd])
        rhs.append(xs)
        rows.append([0.0, 0.0, 0.0, xd, yd, 1.0, -ys * xd, -ys * yd])
        rhs.append(ys)
    coeffs = np.linalg.solve(np.asarray(rows, dtype=np.float64), np.asarray(rhs, dtype=np.float64))
    a, b, c, d, e, f, g, h = coeffs
    yy, xx = np.indices((height, width), dtype=np.float64)
    denom = g * xx + h * yy + 1.0
    xs = (a * xx + b * yy + c) / denom
    ys = (d * xx + e * yy + f) / denom
    img_h, img_w = image.shape[:2]
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    dx = (xs - x0)[..., None] if image.ndim == 3 else (xs - x0)
    dy = (ys - y0)[..., None] if image.ndim == 3 else (ys - y0)
    x0c, x1c = np.clip(x0, 0, img_w - 1), np.clip(x0 + 1, 0, img_w - 1)
    y0c, y1c = np.clip(y0, 0, img_h - 1), np.clip(y0 + 1, 0, img_h - 1)
    out = ((1.0 - dx) * (1.0 - dy) * image[y0c, x0c]
           + dx * (1.0 - dy) * image[y0c, x1c]
           + (1.0 - dx) * dy * image[y1c, x0c]
           + dx * dy * image[y1c, x1c])
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        return np.clip(np.rint(out), info.min, info.max).astype(image.dtype)
    return out.astype(image.dtype)


def rectify(image, polygon):
    """Both recognizers receive the identical perspective-rectified pixel crop."""
    p = np.asarray(polygon, dtype=np.float32).reshape(4, 2)
    by_y = p[np.argsort(p[:, 1])]
    top, bottom = by_y[:2], by_y[2:]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    width = max(1, round(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl))))
    height = max(1, round(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr))))
    src = np.float32([tl, tr, br, bl])
    dst = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    try:
        import cv2
    except ImportError:
        return _warp_perspective_numpy(image, src, dst, width, height)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (width, height),
                               borderMode=cv2.BORDER_REPLICATE)


class OCREngine:
    def __init__(self, detector, vietocr, recognizers=None, *, batch_size=8,
                 viet_model="vgg_transformer"):
        self.detector = detector
        self.vietocr = vietocr
        self.recognizers = recognizers or {}
        self.batch_size = batch_size
        self.viet_pipeline = f"vietocr:{viet_model}"

    def infer(self, rgb, *, detection_input=None, line_dir=None):
        """Recognize RGB pixels; optional CLI path input and identical saved crops.

        Paddle's ndarray input is BGR; its path reader already makes that conversion.
        Model loading and saving crops are excluded from the original stage timings.
        The caller serializes use of a shared engine.
        """
        detection_input = np.ascontiguousarray(rgb[:, :, ::-1]) if detection_input is None else detection_input
        pipelines = [*self.recognizers, self.viet_pipeline]
        start = perf_counter()
        detected = payload(list(self.detector.predict(detection_input))[0])
        detection_s = perf_counter() - start
        boxes = order_regions(detected["dt_polys"])
        scores = {tuple(np.asarray(p).ravel()): float(s) for p, s in
                  zip(detected["dt_polys"], detected["dt_scores"], strict=True)}
        start = perf_counter()
        crops = [rectify(rgb, p) for p in boxes]
        crop_s = perf_counter() - start
        line_paths = []
        if line_dir is not None:
            line_dir.mkdir(parents=True)
            for index, crop in enumerate(crops):
                line_path = line_dir / f"{index:03d}.png"
                Image.fromarray(crop).save(line_path)
                line_paths.append(str(line_path))
        elif self.recognizers:
            raise ValueError("Paddle comparison recognizers require a line output directory")
        # Every pipeline reads the same line crops, batch by batch.
        texts = {pipeline: [] for pipeline in pipelines}
        confidences = {pipeline: [] for pipeline in pipelines}
        rec_s = {pipeline: 0. for pipeline in pipelines}
        for offset in range(0, len(crops), self.batch_size):
            for pipeline, recognizer in self.recognizers.items():
                start = perf_counter()
                predictions = [payload(p) for p in recognizer.predict(
                    line_paths[offset:offset + self.batch_size], batch_size=self.batch_size)]
                rec_s[pipeline] += perf_counter() - start
                texts[pipeline].extend(p["rec_text"] for p in predictions)
                confidences[pipeline].extend(clean_confidence(p["rec_score"]) for p in predictions)
            start = perf_counter()
            viet_texts, probabilities = self.vietocr.predict_batch(
                [Image.fromarray(c) for c in crops[offset:offset + self.batch_size]],
                return_prob=True)
            rec_s[self.viet_pipeline] += perf_counter() - start
            texts[self.viet_pipeline].extend(viet_texts)
            confidences[self.viet_pipeline].extend(clean_confidence(p) for p in probabilities)
        if any(len(texts[p]) != len(boxes) or len(confidences[p]) != len(boxes)
               for p in pipelines):
            raise ValueError("Recognizer outputs do not match shared detected regions")
        result = {}
        for pipeline in pipelines:
            lines = [dict(reading_order=index, polygon=box.tolist(), crop=line_paths[index] if line_paths else None,
                          detection_confidence=scores[tuple(box.ravel())],
                          text=texts[pipeline][index], confidence=confidences[pipeline][index])
                     for index, box in enumerate(boxes)]
            result[pipeline] = lines
        return dict(lines=result, detection_s=detection_s, shared_crop_s=crop_s,
                    recognition_s=rec_s)
