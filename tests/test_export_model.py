"""Test xuất mô hình đóng băng cho app (#220). Pipeline giả fit trên câu tự viết, không cần data/."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import FunctionTransformer

from app import export_model as em
from src.models.run_baseline import build_pipeline

TEXTS = ["tuyển nhân viên bán hàng lương ổn định có bhxh", "kế toán văn phòng giờ hành chính",
         "việc nhẹ lương cao đóng phí giữ chỗ", "nộp cọc trước nhận việc ngay",
         "inbox zalo nhận việc online tại nhà", "cộng tác viên chốt đơn hoa hồng cao"] * 2
LABELS = ["clean", "clean", "warning", "warning", "seeding", "seeding"] * 2


def text_length(df):
    return df[["text"]].apply(lambda c: c.str.len()).to_numpy(dtype=float)


def frozen_file(tmp_path, extra=None):
    """Joblib cùng dạng với checkpoints/b8_lr_mix.joblib: Pipeline của run_baseline nhận DataFrame."""
    pipe = build_pipeline("lr", tfidf_params={"min_df": 1}, lr_params={"class_weight": "balanced"}, extra=extra)
    pipe.fit(pd.DataFrame({"text": TEXTS}), LABELS)
    path = tmp_path / "b8_lr_mix.joblib"
    joblib.dump(pipe, path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_known_sha256_of_frozen_models():
    assert em.KNOWN_SHA256["b8_lr_mix"] == "e27388a865db7110b5498a744d2a7c5afffcd7defaebffa348e3e5d7688e294d"
    assert em.KNOWN_SHA256["b8_lr"].startswith("4d7d868f") and em.KNOWN_SHA256["b8_lr"].endswith("ff9")


def test_export_frozen_writes_text_pipeline_and_meta(tmp_path):
    src, digest = frozen_file(tmp_path)
    out = tmp_path / "models" / "b8_lr_mix"
    meta = em.export_frozen(src, "b8_lr_mix", TEXTS, out, expected_sha256=digest)

    saved = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert saved == meta
    assert meta["model_id"] == "b8_lr_mix" and meta["source_sha256"] == digest
    assert meta["sha256"] == hashlib.sha256((out / "model.joblib").read_bytes()).hexdigest()
    assert sorted(meta["classes"]) == ["clean", "seeding", "warning"]

    model = joblib.load(out / "model.joblib")
    assert list(model.named_steps) == ["tfidf", "clf"]      # nhận list[str], không cần src.models khi unpickle
    full = joblib.load(src)
    np.testing.assert_allclose(model.predict_proba(TEXTS), full.predict_proba(pd.DataFrame({"text": TEXTS})),
                               rtol=0, atol=1e-12)


def test_export_frozen_rejects_wrong_hash_and_writes_nothing(tmp_path):
    src, _ = frozen_file(tmp_path)
    out = tmp_path / "models" / "b8_lr_mix"
    with pytest.raises(SystemExit, match="sha256"):
        em.export_frozen(src, "b8_lr_mix", TEXTS, out)      # file giả không trùng hash của file Phước gửi
    assert not out.exists()


def test_export_frozen_needs_known_hash(tmp_path):
    src, _ = frozen_file(tmp_path)
    with pytest.raises(SystemExit, match="no known sha256"):
        em.export_frozen(src, "other_model", TEXTS, tmp_path / "out")


def test_export_frozen_rejects_extra_features(tmp_path):
    src, digest = frozen_file(tmp_path, extra=FunctionTransformer(text_length))
    with pytest.raises(ValueError, match="text-only"):
        em.export_frozen(src, "b8_lr_mix", TEXTS, tmp_path / "out", expected_sha256=digest)


def test_exported_model_loads_in_app(tmp_path, monkeypatch):
    from app import model as app_model

    src, digest = frozen_file(tmp_path)
    em.export_frozen(src, "b8_lr_mix", TEXTS, tmp_path / "models" / "b8_lr_mix", expected_sha256=digest)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    pred = app_model.Predictor.load("b8_lr_mix")
    out = pred.predict("Việc nhẹ lương cao, đóng phí giữ chỗ")
    assert out["label"] in {"clean", "warning", "seeding"}
    assert abs(sum(out["probs"].values()) - 1) < 1e-3
