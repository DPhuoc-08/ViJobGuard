"""Authorized #117 regressions; all image/text fixtures are generated here."""
import io
import json
import struct
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.ocr.engine import EngineConfig, OCREngine
from src.ocr.pipeline import ImageLimits, OCRInputError, OCRPipeline, OCRRuntimeError


def image_bytes(size=(100, 60), fmt="PNG"):
    image = Image.new("RGB", size, (190, 40, 10))
    ImageDraw.Draw(image).text((2, 2), "OCR TEST", fill="white")
    out = io.BytesIO()
    image.save(out, format=fmt)
    return out.getvalue()


def box(x, y):
    return np.array([[x, y], [x+20, y], [x+20, y+10], [x, y+10]])


class Detector:
    def __init__(self, polygons=None):
        self.polygons = [box(50, 0), box(0, 1), box(0, 30)] if polygons is None else polygons
        self.inputs = []

    def predict(self, image):
        self.inputs.append(image)
        yield {"res": {"dt_polys": self.polygons, "dt_scores": [0.1]*len(self.polygons)}}


class Recognizer:
    def __init__(self, confidences=(0.8, float("nan"), 0.6)):
        self.confidences = confidences
        self.batches = []
        self.offset = 0

    def predict_batch(self, images, return_prob):
        assert return_prob is True
        self.batches.append([np.array(im) for im in images])
        n = len(images)
        start = self.offset
        self.offset += n
        return ([f"Line {i}" for i in range(start, start+n)],
                [self.confidences[i % len(self.confidences)] for i in range(start, start+n)])


def make_pipeline(**kwargs):
    detector, recognizer = Detector(), Recognizer()
    loads = []
    engine = OCREngine(detector, recognizer, batch_size=2)
    def factory(config):
        loads.append(config)
        return engine
    return OCRPipeline(engine_factory=factory, **kwargs), loads, detector, recognizer


def test_synthetic_schema_aggregation_shared_order_rectification_and_color():
    pipeline, loads, detector, recognizer = make_pipeline()
    data = image_bytes()
    assert not loads
    result = pipeline.ocr_image(data)
    assert result == {"text": "Line 0\nLine 1\nLine 2", "lines": [
        {"text": "Line 0", "conf": 0.8}, {"text": "Line 1", "conf": None},
        {"text": "Line 2", "conf": 0.6}], "mean_conf": 0.7}
    json.dumps(result, allow_nan=False)
    assert len(loads) == 1
    assert [len(b) for b in recognizer.batches] == [2, 1]
    rgb = np.array(Image.open(io.BytesIO(data)))
    np.testing.assert_array_equal(detector.inputs[0], rgb[:, :, ::-1])
    # The ordered left fragment starts at y=1, the right at x=50, then the next row.
    for actual, (x, y) in zip(sum(recognizer.batches, []), [(0, 1), (50, 0), (0, 30)], strict=True):
        assert actual.shape == (10, 20, 3)
        for target, source in [((0, 0), (y, x)), ((0, -1), (y, x+20)),
                               ((-1, 0), (y+10, x)), ((-1, -1), (y+10, x+20))]:
            np.testing.assert_array_equal(actual[target], rgb[source])


def test_skewed_region_rectification_preserves_rgb_corners():
    yy, xx = np.indices((60, 100))
    rgb = np.stack([xx*2, yy*3, xx+yy], axis=2).astype(np.uint8)
    polygon = np.array([[10, 10], [60, 15], [55, 45], [5, 40]])
    recognizer = Recognizer((0.8,))
    engine = OCREngine(Detector([polygon]), recognizer)
    engine.infer(rgb)
    crop = recognizer.batches[0][0]
    assert crop.shape == (30, 50, 3)
    for target, source in [((0, 0), (10, 10)), ((0, -1), (15, 60)),
                           ((-1, 0), (40, 5)), ((-1, -1), (45, 55))]:
        np.testing.assert_array_equal(crop[target], rgb[source])


def test_no_detections_and_all_missing_confidences():
    engine = OCREngine(Detector([]), Recognizer())
    pipeline = OCRPipeline(engine_factory=lambda _: engine)
    assert pipeline.ocr_image(image_bytes()) == {"text": "", "lines": [], "mean_conf": None}
    assert not engine.vietocr.batches
    engine.detector = Detector()
    engine.vietocr = Recognizer((float("inf"),))
    assert pipeline.ocr_image(image_bytes())["mean_conf"] is None


@pytest.mark.parametrize("data,message", [(b"", "empty"), (b"not an image", "invalid or corrupt"),
    (None, "must be bytes"), ("image.png", "must be bytes")])
def test_invalid_inputs_never_load_models(data, message):
    pipeline, loads, _, _ = make_pipeline()
    with pytest.raises(OCRInputError, match=message):
        pipeline.ocr_image(data)
    assert not loads


def test_corrupt_png_and_truncated_jpeg_are_rejected_before_models():
    pipeline, loads, _, _ = make_pipeline()
    png = bytearray(image_bytes())
    png[len(png)//2] ^= 255
    for data in (png, image_bytes(fmt="JPEG")[:-20]):
        with pytest.raises(OCRInputError, match="invalid or corrupt"):
            pipeline.ocr_image(data)
    assert not loads


@pytest.mark.parametrize("chunk_type", [b"gAMA", b"cHRM"])
def test_malformed_png_metadata_is_rejected_before_models(chunk_type):
    pipeline, loads, _, _ = make_pipeline()
    png = image_bytes()
    # Valid CRC, malformed one-byte metadata after IDAT: verify() accepts it,
    # but Pillow parses the metadata only when the pixels are fully loaded.
    payload = b"\x00"
    chunk = (struct.pack(">I", len(payload)) + chunk_type + payload
             + struct.pack(">I", zlib.crc32(chunk_type + payload)))
    assert png[-8:-4] == b"IEND"
    data = png[:-12] + chunk + png[-12:]
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    with pytest.raises(OCRInputError) as exc:
        pipeline.ocr_image(data)
    assert str(exc.value) == "Image is invalid or corrupt; supply a complete PNG, JPEG, WebP or BMP"
    assert not loads


@pytest.mark.parametrize("limits,message", [
    (ImageLimits(max_bytes=10), "Encoded image is too large"),
    (ImageLimits(max_pixels=5999), "Decoded image is too large"),
    (ImageLimits(max_dimension=99), "Decoded image is too large")])
def test_size_limits_before_loading_and_after_cached_engine(limits, message):
    pipeline, loads, _, _ = make_pipeline(limits=limits)
    for cached in (False, True):
        if cached:
            pipeline.load_models()
        count = len(loads)
        with pytest.raises(OCRInputError, match=message):
            pipeline.ocr_image(image_bytes())
        assert len(loads) == count


def test_limit_boundary_and_memoryview_byte_length():
    data = image_bytes()
    pipeline, _, _, _ = make_pipeline(limits=ImageLimits(max_bytes=len(data), max_pixels=6000, max_dimension=100))
    pipeline.ocr_image(memoryview(data))
    # len(memoryview) counts elements, not bytes.
    view = memoryview(np.zeros(20, dtype=np.uint32))
    pipeline, loads, _, _ = make_pipeline(limits=ImageLimits(max_bytes=30))
    with pytest.raises(OCRInputError, match="too large"):
        pipeline.ocr_image(view)
    assert not loads


@pytest.mark.parametrize("threshold", [4000, 2000])
def test_pillow_decompression_warning_and_error_are_input_errors(monkeypatch, threshold):
    data = image_bytes()
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", threshold)
    pipeline, loads, _, _ = make_pipeline()
    with pytest.raises(OCRInputError, match="decompression bomb"):
        pipeline.ocr_image(data)
    assert not loads


def test_unsupported_and_multiframe_images():
    pipeline, loads, _, _ = make_pipeline()
    with pytest.raises(OCRInputError, match="Unsupported image format"):
        pipeline.ocr_image(image_bytes(fmt="GIF"))
    out = io.BytesIO()
    Image.new("RGB", (10, 10), "red").save(out, format="PNG", save_all=True,
        append_images=[Image.new("RGB", (10, 10), "blue")])
    with pytest.raises(OCRInputError, match="multi-frame"):
        pipeline.ocr_image(out.getvalue())
    assert not loads


@pytest.mark.parametrize("error,message", [(ImportError("private detail"), "dependencies"),
    (FileNotFoundError("private detail"), "local assets"), (RuntimeError("private detail"), "initialization failed")])
def test_initialization_errors_are_clear_and_catchable(error, message):
    def fail(_):
        raise error
    pipeline = OCRPipeline(engine_factory=fail)
    with pytest.raises(OCRRuntimeError, match=message) as exc:
        pipeline.ocr_image(image_bytes())
    assert "private detail" not in str(exc.value)


def test_inference_error_and_mismatched_scores_are_catchable():
    engine = OCREngine(Detector(), Recognizer(()))
    pipeline = OCRPipeline(engine_factory=lambda _: engine)
    with pytest.raises(OCRRuntimeError, match="inference failed"):
        pipeline.ocr_image(image_bytes())
    engine.vietocr.predict_batch = lambda images, return_prob: (["line"]*len(images), [])
    with pytest.raises(OCRRuntimeError, match="inference failed"):
        pipeline.ocr_image(image_bytes())


def test_repeated_concurrent_calls_load_once_and_serialize_inference():
    import time
    pipeline, loads, _, _ = make_pipeline()
    active = 0
    max_active = 0
    class Engine:
        viet_pipeline = "vietocr:vgg_transformer"
        def infer(self, rgb):
            nonlocal active, max_active
            active += 1
            max_active = max(active, max_active)
            time.sleep(0.01)
            active -= 1
            return {"lines": {self.viet_pipeline: []}}
    pipeline._factory = lambda cfg: (loads.append(cfg) or Engine())
    data = image_bytes()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(pipeline.ocr_image, [data]*8))
    assert len(loads) == 1 and max_active == 1
    assert all(result["lines"] == [] for result in results)


def test_module_function_reuses_configured_default(monkeypatch, tmp_path):
    import src.ocr.pipeline as module
    pipeline, loads, _, _ = make_pipeline()
    monkeypatch.setattr(module, "_default_pipeline", None)
    monkeypatch.setenv("VIJOBGUARD_OCR_MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("VIJOBGUARD_OCR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(module, "load_engine", pipeline._factory)
    module.ocr_image(image_bytes())
    module.ocr_image(image_bytes())
    assert len(loads) == 1
    assert loads[0].models_dir == tmp_path
    assert loads[0].cache_dir == tmp_path / "cache"


def test_import_and_invalid_input_do_not_import_heavy_libraries():
    script = """
import sys
from src.ocr.pipeline import ocr_image, OCRInputError
try: ocr_image(b'invalid')
except OCRInputError: pass
assert not {'torch', 'paddle', 'paddleocr', 'vietocr', 'cv2'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_local_loader_uses_selected_assets_and_overrides_yaml_weight_path(monkeypatch, tmp_path):
    import types
    import src.ocr.prepare_models as assets
    from src.ocr.engine import load_engine
    checked, created = [], []
    for variable in ("PADDLE_PDX_CACHE_HOME", "HF_HOME", "TORCH_HOME", "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"):
        monkeypatch.setenv(variable, str(tmp_path / "cache" / variable))
    monkeypatch.setattr(assets, "missing_assets", lambda root, models: (checked.append((root, models)) or []))
    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(
        TextDetection=lambda **kw: (created.append(kw) or Detector()), TextRecognition=None))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(set_num_threads=lambda n: created.append(n)))
    config = {"device": "cuda", "cnn": {"pretrained": True}, "predictor": {"beamsearch": True},
              "weights": "https://example.invalid/never-download.pth"}
    monkeypatch.setitem(sys.modules, "vietocr.tool.config", types.SimpleNamespace(
        Cfg=types.SimpleNamespace(load_config_from_file=lambda path: config)))
    monkeypatch.setitem(sys.modules, "vietocr.tool.predictor", types.SimpleNamespace(
        Predictor=lambda cfg: (created.append(cfg) or Recognizer())))
    settings = EngineConfig(models_dir=tmp_path, cache_dir=tmp_path / "cache")
    load_engine(settings)
    assert checked == [(tmp_path, ("PP-OCRv5_mobile_det",))]
    assert created[1]["device"] == "cpu" and created[1]["enable_mkldnn"] is False
    assert created[1]["cpu_threads"] == created[0] == 1
    assert config["weights"] == str(tmp_path / "vietocr/vgg_transformer.pth")
    assert config["cnn"]["pretrained"] is False and config["predictor"]["beamsearch"] is False
