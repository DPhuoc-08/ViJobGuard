"""Validated app OCR using the same local CPU engine as ``run_ocr`` (#117)."""

import io
import os
import struct
import threading
import warnings
from dataclasses import dataclass
from statistics import fmean

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.ocr.engine import EngineConfig, load_engine


class OCRInputError(ValueError):
    """Unsupported, corrupt or oversized image supplied by the caller."""


class OCRRuntimeError(RuntimeError):
    """Local OCR dependencies, model assets or inference are unavailable."""


@dataclass(frozen=True)
class ImageLimits:
    max_bytes: int = 20 * 1024 * 1024
    max_pixels: int = 25_000_000
    max_dimension: int = 32_768

    def __post_init__(self):
        if min(self.max_bytes, self.max_pixels, self.max_dimension) < 1:
            raise ValueError("Image limits must be positive")


def _has_valid_exif_orientation(image) -> bool:
    """Return True only when a single valid EXIF orientation tag (1..8) is present."""
    raw = image.info.get("exif")
    if isinstance(raw, (bytes, bytearray, memoryview)) and len(raw) > 0:
        data = bytes(raw)
        if data.startswith(b"Exif\x00\x00"):
            data = data[6:]
        if len(data) < 8 or data[:2] not in (b"II", b"MM"):
            return False
        endian = "<" if data[:2] == b"II" else ">"
        magic, ifd0_offset = struct.unpack(endian + "HI", data[2:8])
        if magic != 42 or not (8 <= ifd0_offset <= len(data) - 2):
            return False
        (num_entries,) = struct.unpack(endian + "H", data[ifd0_offset:ifd0_offset + 2])
        pos = ifd0_offset + 2
        seen_orientation = False
        valid_orientation = False
        for _ in range(num_entries):
            if pos + 12 > len(data):
                return False
            tag, field_type, count = struct.unpack(endian + "HHI", data[pos:pos + 8])
            if tag == 0x0112:
                if seen_orientation or count != 1 or field_type != 3:
                    return False
                (val,) = struct.unpack(endian + "H", data[pos + 8:pos + 10])
                if not 1 <= val <= 8:
                    return False
                seen_orientation = True
                valid_orientation = True
            pos += 12
        if not valid_orientation:
            return False
    try:
        orientation = image.getexif().get(0x0112)
    except (OSError, SyntaxError, ValueError, struct.error,
            TypeError, KeyError, IndexError, OverflowError, ZeroDivisionError):
        return False
    return isinstance(orientation, int) and not isinstance(orientation, bool) and 1 <= orientation <= 8


def decode_image(image_bytes, limits=ImageLimits()):
    """Fully validate/decode a single raster before any model is requested."""
    if not isinstance(image_bytes, (bytes, bytearray, memoryview)):
        raise OCRInputError("Image input must be bytes")
    size = image_bytes.nbytes if isinstance(image_bytes, memoryview) else len(image_bytes)
    if not size:
        raise OCRInputError("Image input is empty")
    if size > limits.max_bytes:
        raise OCRInputError(f"Encoded image is too large; limit is {limits.max_bytes} bytes")
    data = bytes(image_bytes)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"PNG", "JPEG", "WEBP", "BMP"}:
                    raise OCRInputError("Unsupported image format; use PNG, JPEG, WebP or BMP")
                w, h = image.size
                if max(w, h) > limits.max_dimension or w * h > limits.max_pixels:
                    raise OCRInputError("Decoded image is too large; reduce its dimensions or pixel count")
                if getattr(image, "n_frames", 1) != 1:
                    raise OCRInputError("Animated or multi-frame images are not supported")
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()  # Image.open is lazy; reject truncated pixels before loading models.
                transposed = image
                if _has_valid_exif_orientation(image):
                    try:
                        transposed = ImageOps.exif_transpose(image)
                    except (OSError, SyntaxError, ValueError, struct.error,
                            TypeError, KeyError, IndexError, OverflowError, ZeroDivisionError):
                        transposed = image
                try:
                    return np.array(transposed.convert("RGB"))
                finally:
                    if transposed is not image:
                        transposed.close()
    except OCRInputError:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        raise OCRInputError("Decoded image is too large (decompression bomb)") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, struct.error):
        raise OCRInputError("Image is invalid or corrupt; supply a complete PNG, JPEG, WebP or BMP") from None


class OCRPipeline:
    """One lazy model pair, serialized across calls; no images or text are retained.

    Explicit settings are recommended for services. Torch thread settings and model
    cache environment variables are process-wide: configure them before first use.
    ``engine_factory`` is a unit-test seam, not a substitute for model smoke tests.
    """

    def __init__(self, config=None, *, limits=ImageLimits(), engine_factory=None):
        self.config = config or EngineConfig()
        if self.config.det_model != "PP-OCRv5_mobile_det" or self.config.viet_model != "vgg_transformer" or self.config.rec_models:
            raise ValueError("App OCR requires PP-OCRv5_mobile_det and VietOCR vgg_transformer only")
        self.limits = limits
        self._factory = engine_factory or load_engine
        self._engine = None
        self._lock = threading.Lock()

    def _get_engine(self):
        if self._engine is None:
            try:
                self._engine = self._factory(self.config)
            except (ImportError, ModuleNotFoundError):
                raise OCRRuntimeError("OCR dependencies are unavailable; install requirements-ocr.txt") from None
            except FileNotFoundError:
                raise OCRRuntimeError("OCR local assets are missing; configure models_dir after preparing models") from None
            except Exception:
                raise OCRRuntimeError("OCR model initialization failed; check local assets and runtime configuration") from None
        return self._engine

    def load_models(self):
        """Explicit startup/benchmark hook; normal image calls load lazily after validation."""
        with self._lock:
            self._get_engine()

    def ocr_image(self, image_bytes):
        rgb = decode_image(image_bytes, self.limits)
        with self._lock:
            engine = self._get_engine()
            try:
                result = engine.infer(rgb)
            except Exception:
                # Backend exception messages may contain user data; do not expose them.
                raise OCRRuntimeError("OCR inference failed; check runtime configuration and try again") from None
        lines = [dict(text=line["text"], conf=line["confidence"])
                 for line in result["lines"][engine.viet_pipeline]]
        scores = [line["conf"] for line in lines if line["conf"] is not None]
        return dict(text="\n".join(line["text"] for line in lines), lines=lines,
                    mean_conf=fmean(scores) if scores else None)


_default_pipeline = None
_default_lock = threading.Lock()


def ocr_image(image_bytes):
    """Return ``{text, lines: [{text, conf}], mean_conf}``; see docs/ocr_notes.md."""
    global _default_pipeline
    with _default_lock:
        if _default_pipeline is None:
            settings = {}
            for key, env in (("models_dir", "VIJOBGUARD_OCR_MODELS_DIR"),
                             ("cache_dir", "VIJOBGUARD_OCR_CACHE_DIR")):
                if os.environ.get(env):
                    settings[key] = os.environ[env]
            _default_pipeline = OCRPipeline(EngineConfig(**settings))
    return _default_pipeline.ocr_image(image_bytes)
