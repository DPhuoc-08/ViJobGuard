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
