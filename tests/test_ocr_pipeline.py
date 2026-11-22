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

from src.ocr.engine import EngineConfig, OCREngine, _warp_perspective_numpy
from src.ocr.pipeline import ImageLimits, OCRInputError, OCRPipeline, OCRRuntimeError, decode_image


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


@pytest.mark.parametrize("src_pts", [
    [[10, 10], [62, 14], [52, 46], [5, 38]],      # genuinely non-parallel perspective quad (g, h != 0)
    [[-4, -2], [103, 5], [96, 62], [2, 55]],      # skewed quad extending outside bounds (BORDER_REPLICATE)
])
def test_warp_perspective_numpy_matches_cv2(src_pts):
    cv2 = pytest.importorskip("cv2")
    yy, xx = np.indices((60, 100))
    blocks = ((xx // 3 + yy // 3) % 2) * 48
    rgb = np.stack([xx * 2, yy * 3, blocks], axis=2).astype(np.uint8)
    width, height = 50, 30
    src = np.float32(src_pts)
    dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    expected = cv2.warpPerspective(
        rgb, cv2.getPerspectiveTransform(src, dst), (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    actual = _warp_perspective_numpy(rgb, src, dst, width, height)
    assert actual.shape == expected.shape == (height, width, 3)
    assert actual.dtype == expected.dtype == np.uint8
    max_abs_diff = int(np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16))))
    assert max_abs_diff <= 2


def test_decode_image_applies_exif_orientation():
    yy, xx = np.indices((20, 40))
    raw = np.stack([xx * 5, yy * 10, xx + yy], axis=2).astype(np.uint8)
    exif = Image.Exif()
    exif[0x0112] = 6  # 90 deg CW: stored 40x20 landscape -> 20x40 portrait (shape 40x20x3)
    png_out = io.BytesIO()
    Image.fromarray(raw, "RGB").save(png_out, format="PNG", exif=exif)
    png_bytes = png_out.getvalue()
    with Image.open(io.BytesIO(png_bytes)) as raw_png:
        assert raw_png.size == (40, 20) and raw_png.getexif().get(0x0112) == 6
    rgb = decode_image(png_bytes)
    assert rgb.shape == (40, 20, 3)
    np.testing.assert_array_equal(rgb, np.rot90(raw, k=-1))
    np.testing.assert_array_equal(rgb[0, -1], raw[0, 0])
    np.testing.assert_array_equal(rgb[0, 0], raw[-1, 0])

    quad = np.zeros((20, 40, 3), dtype=np.uint8)
    quad[:10, :20] = (240, 20, 20)   # top-left -> rotates 90 deg CW to top-right
    quad[10:, :20] = (20, 240, 20)   # bottom-left -> rotates 90 deg CW to top-left
    jpeg_out = io.BytesIO()
    Image.fromarray(quad, "RGB").save(jpeg_out, format="JPEG", exif=exif, quality=95)
    jpeg_bytes = jpeg_out.getvalue()
    with Image.open(io.BytesIO(jpeg_bytes)) as raw_jpeg:
        assert raw_jpeg.size == (40, 20) and raw_jpeg.getexif().get(0x0112) == 6
    jpeg_rgb = decode_image(jpeg_bytes)
    assert jpeg_rgb.shape == (40, 20, 3)
    assert jpeg_rgb[2, -3, 0] > 200 and jpeg_rgb[2, -3, 1] < 50
    assert jpeg_rgb[2, 2, 1] > 200 and jpeg_rgb[2, 2, 0] < 50


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
@pytest.mark.parametrize("orient", [0, 9])
def test_invalid_exif_orientation_returns_unrotated_image(fmt, orient):
    pipeline, loads, _, _ = make_pipeline()
    raw = np.zeros((20, 40, 3), dtype=np.uint8)
    raw[:, :20] = (240, 20, 20)
    raw[:, 20:] = (20, 20, 240)
    exif = Image.Exif()
    exif[0x0112] = orient
    out = io.BytesIO()
    Image.fromarray(raw, "RGB").save(out, format=fmt, exif=exif)
    data = out.getvalue()

    rgb = decode_image(data)
    assert rgb.shape == (20, 40, 3)
    if fmt == "PNG":
        np.testing.assert_array_equal(rgb, raw)
    else:
        assert rgb[10, 5, 0] > 200 and rgb[10, 35, 2] > 200
    result = pipeline.ocr_image(data)
    assert result["lines"] and len(loads) == 1


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
@pytest.mark.parametrize("entries", [
    [struct.pack("<HHII", 0x0112, 3, 0, 0)],                                  # count=0 (omitted by Pillow getexif())
    [struct.pack("<HHI", 0x0112, 3, 2) + struct.pack("<HH", 6, 9)],           # count=2 [6, 9] (would rotate if coerced to 6)
    [struct.pack("<HHI", 0x0112, 2, 2) + b"6\x00\x00\x00"],                   # wrong field type (ASCII instead of SHORT)
    [struct.pack("<HHII", 0x0112, 3, 1, 6), struct.pack("<HHII", 0x0112, 3, 1, 1)],  # duplicate 0x0112 tag
])
def test_malformed_exif_orientation_falls_back_to_unrotated_image(fmt, entries):
    raw = np.zeros((20, 40, 3), dtype=np.uint8)
    raw[:, :20] = (20, 220, 20)
    raw[:, 20:] = (20, 20, 220)
    header = b"II\x2a\x00\x08\x00\x00\x00"
    tiff = header + struct.pack("<H", len(entries)) + b"".join(entries) + struct.pack("<I", 0)
    out = io.BytesIO()
    Image.fromarray(raw, "RGB").save(out, format=fmt, exif=b"Exif\x00\x00" + tiff)

    rgb = decode_image(out.getvalue())
    assert rgb.shape == (20, 40, 3)
    if fmt == "PNG":
        np.testing.assert_array_equal(rgb, raw)
    else:
        assert rgb[10, 5, 1] > 180 and rgb[10, 35, 2] > 180


def test_malformed_exif_tag_falls_back_to_unrotated_image():
    pipeline, loads, _, _ = make_pipeline()
    # Build a TIFF/EXIF payload with Orientation=6 and tag 0x011A (XResolution) stored as ASCII (type 2),
    # which triggers Pillow's TypeError during exif_transpose re-serialization and must fall back cleanly.
    raw = np.full((20, 40, 3), (100, 120, 140), dtype=np.uint8)
    header = b"II\x2a\x00\x08\x00\x00\x00"
    entry_orient = struct.pack("<HHII", 0x0112, 3, 1, 6)          # SHORT Orientation=6
    entry_bad_xres = struct.pack("<HHII", 0x011A, 2, 4, 0x00414243)  # ASCII "CBA\0" for RATIONAL XResolution
    tiff = header + struct.pack("<H", 2) + entry_orient + entry_bad_xres + struct.pack("<I", 0)
    out = io.BytesIO()
    Image.fromarray(raw, "RGB").save(out, format="PNG", exif=b"Exif\x00\x00" + tiff)
    data = out.getvalue()

    rgb = decode_image(data)
    assert rgb.shape == (20, 40, 3)
    np.testing.assert_array_equal(rgb, raw)
    pipeline.ocr_image(data)
    assert len(loads) == 1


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
