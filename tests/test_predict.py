"""Test cho src/models/predict.py (#130): chạy trên CPU, không cần mạng, không cần checkpoint thật (trừ test cuối)."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.clean import preprocess_free_text
from src.data.load import LABELS
from src.models import predict as P
from src.models.run_baseline import build_pipeline

TRAIN = [   # văn bản tự soạn, không lấy từ ViReCAX
    ("tuyển nhân viên kế toán lương rõ ràng hợp đồng chính thức bảo hiểm đầy đủ", "clean"),
    ("công ty tuyển kỹ sư phần mềm hợp đồng một năm đóng bảo hiểm theo luật", "clean"),
    ("việc nhẹ lương cao không cần kinh nghiệm nhận việc ngay liên hệ zalo", "warning"),
    ("làm tại nhà thu nhập khủng nạp phí đặt cọc trước khi nhận việc", "warning"),
    ("mình đã làm ở đây rất tốt môi trường vui khuyên mọi người nên ứng tuyển", "seeding"),
    ("bạn mình làm ở đây thích lắm lương đều ai cần mình giới thiệu giúp", "seeding"),
] * 3


def fitted_pipeline(**kwargs):
    df = pd.DataFrame(TRAIN, columns=["text", "label"])
    pipe = build_pipeline("lr", "text", tfidf_params=dict(min_df=1), **kwargs)
    return pipe.fit(df[["text"]], df["label"])


def write_manifest(path: Path, model_id: str, sha256: str, predictor: str = "src.models.frozen:predict_sklearn") -> Path:
    path.write_text(yaml.safe_dump({"data_version": "v2", "models": [
        {"model_id": model_id, "sha256": sha256, "weights": f"checkpoints/{model_id}.joblib", "predictor": predictor}]}),
        encoding="utf-8")
    return path


@pytest.fixture
def frozen_lr(tmp_path):
    weights = tmp_path / "b8_lr.joblib"
    joblib.dump(fitted_pipeline(), weights)
    return weights, write_manifest(tmp_path / "manifest.yaml", "b8_lr", P.sha256_file(weights))


def test_probs_sum_to_one_and_label_is_argmax(frozen_lr):
    weights, manifest = frozen_lr
    out = P.load_predictor("b8_lr", weights, manifest_path=manifest).predict("Tuyển nhân viên kế toán, hợp đồng chính thức")
    assert list(out) == ["label", "probs"] and list(out["probs"]) == list(LABELS)
    assert sum(out["probs"].values()) == pytest.approx(1.0, abs=5e-4)   # làm tròn 4 chữ số
    assert out["label"] == max(out["probs"], key=out["probs"].get)


def test_label_order_follows_labels_not_sklearn_alphabetical_order(frozen_lr):
    """sklearn sắp classes_ theo bảng chữ cái (clean, seeding, warning); predict phải trả theo clean, warning, seeding."""
    weights, manifest = frozen_lr
    assert list(joblib.load(weights).classes_) == ["clean", "seeding", "warning"]
    predictor = P.load_predictor("b8_lr", weights, manifest_path=manifest)
    out = predictor.predict("việc nhẹ lương cao không cần kinh nghiệm nạp phí đặt cọc")
    assert out["label"] == "warning" and out["probs"]["warning"] > max(out["probs"]["clean"], out["probs"]["seeding"])
    out = predictor.predict("mình đã làm ở đây rất tốt khuyên mọi người nên ứng tuyển")
    assert out["label"] == "seeding"


def test_free_text_goes_through_preprocess_free_text_and_never_makes_empty_markers():
    seen = []
    pipe = fitted_pipeline(transform=lambda s: seen.append(s) or s)
    seen.clear()                                                 # bỏ các lần gọi lúc fit
    text = "<p>Tuyển NHÂN VIÊN 😀</p>\n\n  Lương 10 triệu  "
    out = P.Predictor("b8_lr", "x", P._sklearn_proba(pipe)).predict(text)
    assert seen == [preprocess_free_text(text)]                  # đúng văn bản P0, không phải kết quả của build_text()
    assert all("(trống)" not in s for s in seen)
    assert out["label"] in LABELS


def test_phobert_path_segments_the_p0_text_and_has_no_empty_markers():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.RobertaConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=32, max_position_embeddings=40, pad_token_id=1, num_labels=3)
    torch.manual_seed(0)
    model = transformers.RobertaForSequenceClassification(cfg).eval()
    segmented, encoded = [], []

    def segment(clean):
        segmented.append(clean)
        return clean.replace(" ", "_")

    def encode(texts):
        encoded.extend(texts)
        return {"input_ids": [[0, 7, 9, 11, 2]], "attention_mask": [[1] * 5]}

    pred = P.Predictor("phobert", "x", P.phobert_proba(model, encode, segment))
    text = "Tuyển nhân viên 😀 làm tại quận 1"
    out = pred.predict(text)
    assert segmented == [preprocess_free_text(text)] and encoded == [segmented[0].replace(" ", "_")]
    assert "(trống)" not in segmented[0]
    with torch.no_grad():
        direct = torch.softmax(model(input_ids=torch.tensor([[0, 7, 9, 11, 2]])).logits, dim=-1)[0].numpy()
    assert [out["probs"][k] for k in LABELS] == pytest.approx(direct, abs=5e-5)
    assert out["label"] == LABELS[int(direct.argmax())]
    assert sum(out["probs"].values()) == pytest.approx(1.0, abs=5e-4)


@pytest.mark.parametrize("text", ["", "   \n ", "😀😀", "<p></p>", None])
def test_text_without_letters_or_digits_is_rejected(text):
    with pytest.raises(P.EmptyTextError):
        P.Predictor("b8_lr", "x", lambda clean: np.ones(3) / 3).predict(text)


def test_wrong_hash_is_refused_before_loading(tmp_path, monkeypatch):
    weights = tmp_path / "b8_lr.joblib"
    joblib.dump(fitted_pipeline(), weights)
    manifest = write_manifest(tmp_path / "manifest.yaml", "b8_lr", "0" * 64)
    monkeypatch.setattr(joblib, "load", lambda *a, **k: pytest.fail("weights were loaded despite a wrong hash"))
    with pytest.raises(P.WeightsHashError):
        P.load_predictor("b8_lr", weights, manifest_path=manifest)
    # một byte đổi cũng bị từ chối
    ok = write_manifest(tmp_path / "ok.yaml", "b8_lr", P.sha256_file(weights))
    weights.write_bytes(weights.read_bytes() + b"\0")
    with pytest.raises(P.WeightsHashError):
        P.load_predictor("b8_lr", weights, manifest_path=ok)


def test_expected_sha256_overrides_the_manifest_only_when_given(tmp_path):
    weights = tmp_path / "b8_lr.joblib"
    joblib.dump(fitted_pipeline(), weights)
    manifest = write_manifest(tmp_path / "manifest.yaml", "b8_lr", "0" * 64)
    pred = P.load_predictor("b8_lr", weights, expected_sha256=P.sha256_file(weights), manifest_path=manifest)
    assert pred.sha256 == P.sha256_file(weights)


def test_missing_weights_file(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.yaml", "b8_lr", "0" * 64)
    with pytest.raises(FileNotFoundError):
        P.load_predictor("b8_lr", tmp_path / "nope.joblib", manifest_path=manifest)


def test_default_model_is_the_selected_phobert():
    import inspect

    assert P.DEFAULT_MODEL == "phobert"
    for fn in (P.predict, P.load_predictor, P.get_predictor):
        assert "phobert" in [p.default for p in inspect.signature(fn).parameters.values()]


def test_weights_are_downloaded_from_the_private_hub_and_still_hash_checked(tmp_path, monkeypatch):
    remote = tmp_path / "remote.joblib"
    joblib.dump(fitted_pipeline(), remote)
    manifest = write_manifest(tmp_path / "manifest.yaml", "b8_lr", P.sha256_file(remote))
    calls = []
    monkeypatch.setattr("huggingface_hub.hf_hub_download",
                        lambda repo, name, token=None: calls.append((repo, name, token)) or str(remote))
    monkeypatch.setattr(P, "ROOT", tmp_path)                      # không có checkpoints/ ở đây
    monkeypatch.delenv("VIJOBGUARD_WEIGHTS_B8_LR", raising=False)
    monkeypatch.setenv("HF_MODEL_REPO", "someone/private-models")
    monkeypatch.setenv("HF_TOKEN", "dummy-token")
    assert P.load_predictor("b8_lr", manifest_path=manifest).sha256 == P.sha256_file(remote)
    assert calls == [("someone/private-models", "b8_lr/model.joblib", "dummy-token")]
    bad = write_manifest(tmp_path / "bad.yaml", "b8_lr", "0" * 64)   # file tải về sai hash vẫn bị từ chối
    with pytest.raises(P.WeightsHashError):
        P.load_predictor("b8_lr", manifest_path=bad)


def test_real_manifest_lists_the_three_frozen_models():
    for model_id in ("b8_lr", "svm", "phobert"):
        entry = P.manifest_entry(model_id)
        assert entry["predictor"].split(":")[1] in P._LOADERS and len(entry["sha256"]) == 64
    assert P.manifest_entry("phobert_s42")["model_id"] == "phobert" and P.manifest_entry("lr")["model_id"] == "b8_lr"
    with pytest.raises(KeyError):
        P.manifest_entry("phobert_s43")


def test_real_phobert_checkpoint_smoke():
    """Cần model.safetensors seed 42 (VIJOBGUARD_WEIGHTS_PHOBERT hoặc checkpoints/...), Java 17, vncorenlp/ và
    vinai/phobert-base trong cache Hugging Face; thiếu một trong các thứ đó thì bỏ qua."""
    pytest.importorskip("torch")
    pytest.importorskip("py_vncorenlp")
    entry = P.manifest_entry("phobert")
    weights = P.weights_location(entry)
    if not weights.is_file() or not (P.ROOT / "vncorenlp" / "VnCoreNLP-1.2.jar").is_file() or not os.environ.get("JAVA_HOME"):
        pytest.skip("PhoBERT seed 42 weights, vncorenlp/ or JAVA_HOME not available")
    out = P.load_predictor("phobert").predict("Công ty tuyển nhân viên bán hàng tại quận 1, lương 8 đến 12 triệu.")
    assert out["label"] in LABELS and sum(out["probs"].values()) == pytest.approx(1.0, abs=5e-4)
