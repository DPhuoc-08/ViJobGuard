"""Test app (#115). Dùng mô hình giả fit trên câu tự viết, không cần data/."""
import hashlib
import json

import joblib
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.split import SPLITS_DIR, VERSION

pytest.importorskip("fastapi", reason="app deps not installed (pip install -r requirements-app.txt)")
pytest.importorskip("gradio", reason="app deps not installed (pip install -r requirements-app.txt)")
from fastapi.testclient import TestClient  # noqa: E402

from app import model as app_model  # noqa: E402

FAKE_TEXTS = ["tuyển nhân viên bán hàng lương ổn định có bhxh", "kế toán văn phòng giờ hành chính",
              "việc nhẹ lương cao đóng phí giữ chỗ", "nộp cọc trước nhận việc ngay",
              "inbox zalo nhận việc online tại nhà", "cộng tác viên chốt đơn hoa hồng cao"]
FAKE_LABELS = ["clean", "clean", "warning", "warning", "seeding", "seeding"]


def write_model(dirpath, sha=None):
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())]).fit(FAKE_TEXTS, FAKE_LABELS)
    d = dirpath / "b8_lr"
    d.mkdir(parents=True)
    joblib.dump(pipe, d / "model.joblib")
    digest = sha or hashlib.sha256((d / "model.joblib").read_bytes()).hexdigest()
    (d / "meta.json").write_text(json.dumps({"model_id": "b8_lr", "sha256": digest}), encoding="utf-8")


@pytest.fixture
def client(tmp_path, monkeypatch):
    write_model(tmp_path)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(app_model, "_PREDICTOR", None)
    from app.main import app
    return TestClient(app)


def test_health_reports_model_hash(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and len(r.json()["model_sha256"]) == 64


def test_predict_returns_label_and_probs(client):
    r = client.post("/predict", json={"text": "Việc nhẹ lương cao, đóng phí giữ chỗ 🔥"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"label", "probs"}
    assert set(body["probs"]) == {"clean", "warning", "seeding"}
    assert body["label"] in body["probs"]
    assert abs(sum(body["probs"].values()) - 1) < 1e-3


@pytest.mark.parametrize("payload, status", [
    ({"text": ""}, 422),
    ({"text": "     "}, 422),
    ({"text": "🔥🔥🔥💰💰"}, 422),          # không còn chữ sau khi bỏ emoji
    ({"content": "sai tên trường"}, 422),
    ({"text": "a" * (app_model.MAX_CHARS + 1)}, 413),
])
def test_bad_input_is_4xx(client, payload, status):
    r = client.post("/predict", json=payload)
    assert r.status_code == status
    assert "detail" in r.json()


def test_non_json_body_is_4xx(client):
    r = client.post("/predict", content=b"not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_docs_and_ui_are_served(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/ui/").status_code == 200
    assert client.get("/", follow_redirects=False).headers["location"] == "/ui"


def test_hash_mismatch_refuses_to_load(tmp_path, monkeypatch):
    write_model(tmp_path, sha="0" * 64)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="sha256"):
        app_model.Predictor.load()


def test_missing_model_without_hub_repo_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    with pytest.raises(FileNotFoundError, match="HF_MODEL_REPO"):
        app_model.Predictor.load()


@pytest.mark.skipif(not (SPLITS_DIR / VERSION / "train.csv").exists(), reason="no data in data/splits/")
def test_exported_pipeline_matches_trained_pipeline():
    from app.export_model import fit_b8, to_text_pipeline
    from src.data.split import load_data

    train = load_data("train").sample(1500, random_state=0)
    full = fit_b8(train)
    np.testing.assert_allclose(full.predict_proba(train),
                               to_text_pipeline(full).predict_proba(train["text"].tolist()), atol=1e-12)


def test_dockerfile_copies_no_data_or_weights():
    from app.model import ROOT

    copied = []
    for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines():
        if line.startswith("COPY "):
            copied += [p for p in line.split()[1:-1] if not p.startswith("--")]
    assert copied, "Dockerfile has no COPY lines"
    assert all(p not in (".", "./") and not p.startswith(("data", "models")) for p in copied)
    assert not any(p.endswith((".csv", ".joblib", ".pkl", ".pt", ".bin", ".safetensors")) for p in copied)
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert {"data/", "models/", "*.csv", "*.joblib"} <= set(ignored)


def test_startup_loads_model(tmp_path, monkeypatch):
    write_model(tmp_path)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(app_model, "_PREDICTOR", None)
    from app.main import app
    with TestClient(app):                       # chạy lifespan
        assert app_model._PREDICTOR is not None


@pytest.mark.parametrize("model_id, tau", [
    ("b8_lr", 0.8913862903251121),
    ("svm", 0.8918506305747785),
    ("phobert", 0.8873236694520986),
    ("phobert_ens", 0.8843795723716983),
])
def test_ocr_frozen_review_rule(client, monkeypatch, model_id, tau):
    from app import ocr

    app_model.get_predictor().meta["model_id"] = model_id
    for score, review in [(tau - 1e-8, True), (tau, False), (tau + 1e-8, False),
                          (None, True), (float("nan"), True)]:
        def fake(data):
            assert data == b"image"
            return {"text": "Thông tin", "mean_conf": score}

        monkeypatch.setattr(ocr, "ocr_image", fake)
        r = client.post("/ocr", content=b"image")
        assert r.status_code == 200
        assert r.json() == {"text": "Thông tin", "model_id": model_id, "threshold": tau,
                            "mean_conf": score if score is not None and np.isfinite(score) else None,
                            "needs_review": review}


def test_ocr_rejects_bad_bytes_before_loading_engine(client, monkeypatch):
    from src.ocr import pipeline

    monkeypatch.setattr(pipeline, "_default_pipeline",
                        pipeline.OCRPipeline(engine_factory=lambda _: pytest.fail("unexpected load")))
    for data in (b"", b"not an image"):
        assert client.post("/ocr", content=data).status_code == 422


def test_ocr_upload_limit(client, monkeypatch):
    from app import ocr

    monkeypatch.setattr(ocr, "MAX_BYTES", 5)
    monkeypatch.setattr(ocr, "ocr_image", lambda _: pytest.fail("unexpected decode"))
    assert client.post("/ocr", content=iter([b"abc", b"def"])).status_code == 413


def test_ocr_unavailable_keeps_text_service_usable(client, monkeypatch):
    from app import ocr

    def unavailable(_):
        raise ocr.OCRRuntimeError("sensitive details")

    monkeypatch.setattr(ocr, "ocr_image", unavailable)
    r = client.post("/ocr", content=b"image")
    assert r.status_code == 503 and "sensitive" not in r.text
    assert client.post("/predict", json={"text": FAKE_TEXTS[0]}).status_code == 200


def test_ocr_never_substitutes_lr_threshold(client, monkeypatch):
    from app import ocr

    app_model.get_predictor().meta["model_id"] = "unregistered"
    monkeypatch.setattr(ocr, "ocr_image", lambda _: pytest.fail("unexpected decode"))
    assert client.post("/ocr", content=b"image").status_code == 503


def test_ocr_png_to_editable_text(client, monkeypatch):
    from io import BytesIO

    from PIL import Image

    from src.ocr import pipeline

    class Engine:
        viet_pipeline = "vietocr"

        def infer(self, rgb):
            assert rgb.shape == (4, 8, 3)
            return {"lines": {"vietocr": [{"text": "Tuyển", "confidence": 0.8},
                                          {"text": "kế toán", "confidence": 0.9}]}}

    monkeypatch.setattr(pipeline, "_default_pipeline", pipeline.OCRPipeline(engine_factory=lambda _: Engine()))
    data = BytesIO()
    Image.new("RGB", (8, 4)).save(data, format="PNG")
    result = client.post("/ocr", content=data.getvalue(), headers={"Content-Type": "image/png"}).json()
    assert result["text"] == "Tuyển\nkế toán"
    assert result["mean_conf"] == pytest.approx(0.85)
    assert result["needs_review"] is True
    assert client.post("/predict", json={"text": result["text"] + " văn phòng"}).status_code == 200


# ---------------------------------------------------------------- giao diện: ảnh → sửa văn bản → phân loại (#217)
@pytest.fixture
def upload(client):
    """Đặt một file vào thư mục tải lên như Gradio làm: <sha>/<tên file>."""
    from app import main

    def put(data=b"image", folder="sha"):
        path = main.UPLOAD_DIR / folder / "tin.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path
    return put


def _fake_ocr(monkeypatch, text="Tuyển kế toán", conf=0.99):
    from app import ocr
    monkeypatch.setattr(ocr, "ocr_image", lambda _: {"text": text, "mean_conf": conf})


@pytest.mark.parametrize("conf, note", [(0.99, "OCR_DONE"), (0.5, "OCR_REVIEW"), (None, "OCR_REVIEW")])
def test_ui_ocr_fills_text_without_classifying_and_deletes_image(client, upload, monkeypatch, conf, note):
    from app import main

    _fake_ocr(monkeypatch, conf=conf)
    monkeypatch.setattr(app_model.Predictor, "_proba", lambda *_: pytest.fail("must not classify from an image"))
    path = upload()
    assert main._ui_ocr(str(path)) == ("Tuyển kế toán", getattr(main, note), None, "", "")
    assert not path.exists() and not path.parent.exists()


def test_ui_ocr_errors_are_vietnamese_keep_text_and_delete_image(client, upload, monkeypatch):
    import gradio as gr

    from app import main, ocr

    def check(status):
        path = upload()
        text, note, label, review, signals = main._ui_ocr(str(path))
        assert note == main.OCR_ERRORS[status] and text == label == review == gr.skip()
        assert not path.exists()

    check(422)                                   # b"image" không phải ảnh, đi qua bước kiểm tra thật

    def unavailable(_):
        raise ocr.OCRRuntimeError("sensitive details")
    monkeypatch.setattr(ocr, "ocr_image", unavailable)
    check(503)
    monkeypatch.setattr(ocr, "ocr_image", lambda _: pytest.fail("unexpected decode"))
    monkeypatch.setattr(ocr, "MAX_BYTES", 4)
    check(413)
    assert main._ui_predict(FAKE_TEXTS[0])       # luồng văn bản vẫn dùng được


def test_ui_ocr_reports_image_without_text(client, upload, monkeypatch):
    from app import main

    _fake_ocr(monkeypatch, text=" ", conf=None)
    assert main._ui_ocr(str(upload()))[1] == main.OCR_EMPTY


def test_ui_ocr_never_touches_files_outside_upload_folder(client, tmp_path, monkeypatch):
    from app import main

    _fake_ocr(monkeypatch)
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"x")
    assert main._ui_ocr(str(secret))[1] == main.OCR_ERRORS[422]
    assert secret.exists()


def test_abandoned_uploads_are_swept_by_age(client, upload):
    import os

    from app import main

    old, new = upload(folder="old"), upload(folder="new")
    os.utime(old, (0, 0))
    main._sweep_uploads()
    assert not old.exists() and new.exists()
    main._sweep_uploads(max_age=-1)
    assert not new.exists()


def test_gradio_upload_goes_through_ocr_and_leaves_no_file(client, monkeypatch):
    """Đi đúng đường HTTP của trình duyệt: upload → hàng đợi → kết quả."""
    from app import main

    _fake_ocr(monkeypatch)
    with client:
        path = client.post("/ui/gradio_api/upload", files={"files": ("tin.png", b"image", "image/png")}).json()[0]
        assert list(main.UPLOAD_DIR.rglob("tin.png"))
        fn = next(d["id"] for d in main.demo.config["dependencies"] if d["api_name"] == "_ui_ocr")
        data = {"data": [{"path": path, "orig_name": "tin.png", "meta": {"_type": "gradio.FileData"}}],
                "fn_index": fn, "session_hash": "s"}
        assert client.post("/ui/gradio_api/queue/join", json=data).status_code == 200
        events = client.get("/ui/gradio_api/queue/data", params={"session_hash": "s"}).text
        assert "process_completed" in events and "Tuyển kế toán" in json.loads(
            next(line[6:] for line in events.splitlines() if "process_completed" in line))["output"]["data"]
        assert not [p for p in main.UPLOAD_DIR.rglob("*") if p.is_file()]
    assert not main.UPLOAD_DIR.exists()          # app dừng thì xóa cả thư mục


@pytest.mark.parametrize("text", ["", "🔥🔥", "a" * (app_model.MAX_CHARS + 1)])
def test_ui_predict_errors_are_vietnamese(client, text):
    import gradio as gr

    from app import main

    with pytest.raises(gr.Error) as e:
        main._ui_predict(text)
    assert e.value.message in main.PREDICT_ERRORS.values()


def test_review_rule_matches_registered_p1_calibration():
    from src.eval import calibration

    rng = np.random.default_rng(0)
    for model_id, row in calibration.registered().items():
        rule = app_model.load_review_rule(model_id)
        assert (rule.temperature, rule.tau) == (row["temperature"], row["tau"])
        p = rng.dirichlet(np.ones(3), 500)
        expected = calibration.apply_temperature(p, row["temperature"]).max(axis=1) < row["tau"]
        assert [rule.needs_review(x) for x in p] == expected.tolist() and 0 < expected.sum() < len(p)


def test_review_rule_is_never_borrowed_or_invented(tmp_path):
    assert app_model.load_review_rule("unregistered") is None
    assert app_model.load_review_rule("b8_lr", tmp_path / "missing.yaml") is None
    for i, row in enumerate(("{temperature: 0, tau: 0.5}", "{temperature: 1, tau: .nan}", "{tau: 0.5}", "[")):
        bad = tmp_path / f"{i}.yaml"
        bad.write_text(f"models:\n  b8_lr: {row}\n", encoding="utf-8")
        assert app_model.load_review_rule("b8_lr", bad) is None


def test_ui_shows_review_note_only_for_registered_model(client, monkeypatch):
    from app import main

    predictor = app_model.get_predictor()
    for proba, note in (([0.34, 0.33, 0.33], main.REVIEW_YES), ([0.98, 0.01, 0.01], main.REVIEW_NO)):
        monkeypatch.setattr(app_model.Predictor, "_proba", lambda *_, p=proba: np.array(p))
        predictor.meta["model_id"] = "b8_lr"
        assert main._ui_predict("tin")[1] == note
        predictor.meta["model_id"] = "unregistered"
        assert main._ui_predict("tin")[1] == ""


@pytest.mark.parametrize("name", ["Dockerfile", "Dockerfile.ocr"])
def test_docker_images_ship_review_thresholds(name):
    from app.model import P1_THRESHOLDS, ROOT
    from app.ocr import MANIFEST

    dockerfile = (ROOT / name).read_text(encoding="utf-8")
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for path in (P1_THRESHOLDS, MANIFEST):
        rel = path.relative_to(ROOT).as_posix()
        assert rel in dockerfile and f"!{rel}" in ignored


def test_ui_is_locked_while_an_image_is_being_read():
    """Ảnh tải lên giữa chừng không được bị bỏ qua: khi đó màn hình hiện ảnh mới cạnh văn bản của ảnh cũ."""
    from app import main
    deps = main.demo.config["dependencies"]
    ocr = next(d for d in deps if d["api_name"] == "_ui_ocr")
    assert ocr["trigger_mode"] == "always_last" and "inert = true" in ocr["js"]
    unlock = next(d for d in deps if d["trigger_after"] == ocr["id"])
    assert "inert = false" in unlock["js"] and not unlock["trigger_only_on_success"]
    ids = {c["props"].get("elem_id") for c in main.demo.config["components"]}
    assert set(main.LOCKED) <= ids and all(i in ocr["js"] and i in unlock["js"] for i in main.LOCKED)


def test_explain_endpoint_and_ui_escape_user_text(client):
    from app import main

    body = client.post("/explain", json={"text": "Công ty A, lương 9 triệu. Đóng phí <img src=x onerror=alert(1)> trước."}).json()
    assert [s["signal"] for s in body["signals"]] == ["fee_request"] and "<img" in body["signals"][0]["quotes"][0]
    assert client.post("/explain", json={"text": " "}).status_code == 422
    html = main._ui_predict("Công ty A, lương 9 triệu. Đóng phí <img src=x onerror=alert(1)> trước.")[2]
    assert "<img" not in html and "&lt;img" in html and main.SIGNALS_INTRO in html
    assert main.SIGNALS_NONE in main._ui_predict("Công ty A tuyển kế toán, lương 9 triệu.")[2]


@pytest.mark.parametrize("name", ["Dockerfile", "Dockerfile.ocr"])
def test_docker_images_have_every_module_the_app_imports(name, tmp_path):
    """Chép đúng các file mà Dockerfile chép rồi import app ở thư mục đó, để thiếu file thì hỏng ở đây chứ không ở cloud."""
    import shutil
    import subprocess
    import sys
    from app.model import ROOT

    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        parts = [p for p in line.split()[1:] if not p.startswith("--")] if line.startswith("COPY ") else []
        for src in parts[:-1]:
            dst = tmp_path / parts[-1]
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / src, dst)
    r = subprocess.run([sys.executable, "-c", "import app.main"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]


def test_ui_never_leaves_an_old_result_next_to_new_text():
    from app import main
    config = main.demo.config
    ids = {c["props"].get("elem_id"): c["id"] for c in config["components"]}
    on = {tuple(t): d for d in config["dependencies"] for t in d["targets"]}
    cleared = on[(ids["post-text"], "input")]
    classify = on[(ids["classify"], "click")]
    assert cleared["js"] == main.JS_CLEAR and not cleared["backend_fn"] and cleared["outputs"] == classify["outputs"]
    assert main.OCR_HINT in json.loads(on[(ids["ocr-image"], "clear")]["js"].removeprefix("() => "))


def test_ui_does_not_cut_long_text_silently():
    """max_length của ô văn bản làm trình duyệt lặng lẽ cắt bớt, và thông báo 413 không bao giờ hiện."""
    from app import main
    box = next(c for c in main.demo.config["components"] if c["props"].get("elem_id") == "post-text")
    assert box["props"].get("max_length") is None


def test_second_person_with_the_same_image_is_asked_to_upload_again():
    """Gradio đặt hai ảnh giống nhau ở cùng một đường dẫn: lượt đầu xóa file thì lượt sau không còn gì để đọc."""
    from app import main
    missing = main.UPLOAD_DIR / "abc" / "a.png"
    assert main._ui_ocr(str(missing))[1] == main.OCR_ERRORS[410]
