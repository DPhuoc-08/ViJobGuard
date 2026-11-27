"""Tests for src.ocr.rq3_predict v4 free-text prediction generator (#129)."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.ocr import rq3, rq3_predict


def _write_fixture_inputs(tmp_path, *, include_synthetic=True):
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    raw_refs = {
        "real_001": "<b>Tuyển GẤP</b> nhân viên bán hàng 0912345678 🔥",
        "real_002": "Vị trí kế toán tổng hợp lương 12 triệu",
        "real_003": "Thu phí đặt cọc trước khi nhận việc 0987654321",
        "real_004": "Cộng tác viên đăng bài seeding mỗi ngày",
        "real_005": "Nhân viên kho làm giờ hành chính",
        "real_006": "Đóng phí đồng phục 500k trước phỏng vấn",
    }
    raw_ocr = {
        "real_001": "TUYỂN GẤP NHÂN VIÊN BÁN HÀNG 🔥",
        "real_002": "Vị trí kế toán tổng hợp",
        "real_003": "Thu phí đặt cọc trước",
        "real_004": "   ",
        "real_005": "Nhân viên kho giờ hành chính",
        "real_006": "😀🔥",
    }

    rows = []
    inventory = []
    for idx, image_id in enumerate(sorted(raw_refs), 1):
        ref_path = refs_dir / f"{image_id}.txt"
        ref_bytes = raw_refs[image_id].encode("utf-8")
        ref_path.write_bytes(ref_bytes)
        ref_sha = hashlib.sha256(ref_bytes).hexdigest()
        img_sha = hashlib.sha256(f"fake-image-{idx}".encode("utf-8")).hexdigest()
        rows.append({
            "image_id": image_id,
            "pipeline": "vietocr:vgg_transformer",
            "image_type": "real",
            "text": raw_ocr[image_id],
            "image_sha256": img_sha,
            "reference_sha256": ref_sha,
        })
        inventory.append({
            "image_id": image_id,
            "image_sha256": img_sha,
            "reference_sha256": ref_sha,
        })

    if include_synthetic:
        rows.append({
            "image_id": "synth_001",
            "pipeline": "vietocr:vgg_transformer",
            "image_type": "synthetic_clean",
            "text": "Should be ignored",
            "image_sha256": "0" * 64,
            "reference_sha256": "0" * 64,
        })
    rows.append({
        "image_id": "real_001",
        "pipeline": "other:rec",
        "image_type": "real",
        "text": "Other pipeline row",
        "image_sha256": "1" * 64,
        "reference_sha256": "1" * 64,
    })

    ocr_csv = tmp_path / "ocr_outputs.csv"
    pd.DataFrame(rows).to_csv(ocr_csv, index=False)
    prov_path = tmp_path / "REFERENCE_PROVENANCE.json"
    prov_path.write_text(json.dumps({"inventory": inventory}), encoding="utf-8")
    return ocr_csv, refs_dir, prov_path, raw_refs, raw_ocr


def _fit_tiny_joblib_pipeline(tmp_path):
    texts = [
        "nhân viên kho giờ hành chính",
        "vị trí kế toán tổng hợp lương 12 triệu",
        "tuyển gấp đóng phí đặt cọc trước",
        "thu phí đồng phục 500k trước phỏng vấn",
        "cộng tác viên đăng bài seeding mỗi ngày",
        "tuyển cộng tác viên seeding bình luận",
    ]
    labels = ["clean", "clean", "warning", "warning", "seeding", "seeding"]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=200, random_state=42)),
    ])
    pipe.fit(texts, labels)
    model_path = tmp_path / "model.joblib"
    joblib.dump(pipe, model_path)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps({"model_id": "b8_lr", "sha256": sha}), encoding="utf-8")
    return pipe, model_path, meta_path


def test_joblib_cli_end_to_end_uses_free_text_not_build_text(tmp_path, monkeypatch, capsys):
    ocr_csv, refs_dir, prov_path, raw_refs, raw_ocr = _write_fixture_inputs(tmp_path)
    _, model_path, meta_path = _fit_tiny_joblib_pipeline(tmp_path)
    out_dir = tmp_path / "preds_rq3"

    seen_inputs = []
    orig_predict = rq3_predict.predict_with_estimator

    def spy_predict(estimator, texts):
        cleaned = rq3_predict.prepare_free_texts(texts)
        seen_inputs.append(cleaned)
        return orig_predict(estimator, texts)

    monkeypatch.setattr(rq3_predict, "predict_with_estimator", spy_predict)

    rc = rq3_predict.main([
        "--ocr-csv", str(ocr_csv),
        "--references", str(refs_dir),
        "--out-dir", str(out_dir),
        "--model-id", "b8_lr",
        "--backend", "joblib",
        "--model-path", str(model_path),
        "--meta-json", str(meta_path),
        "--reference-provenance", str(prov_path),
    ])
    assert rc == 0

    stdout = capsys.readouterr().out
    assert "0912345678" not in stdout
    assert "0987654321" not in stdout
    assert "Tuyển GẤP" not in stdout

    assert len(seen_inputs) == 2
    flat_inputs = [t for batch in seen_inputs for t in batch]
    assert all("(trống)" not in t and "tiêu đề:" not in t for t in flat_inputs)
    # HTML tags, uppercase and emoji were normalized on both branches; empty/emoji OCR became "".
    assert seen_inputs[0][0] == "tuyển gấp nhân viên bán hàng 0912345678"
    assert seen_inputs[1][0] == "tuyển gấp nhân viên bán hàng"
    assert seen_inputs[1][3] == ""
    assert seen_inputs[1][5] == ""

    ref_csv = out_dir / "b8_lr" / "reference.csv"
    ocr_pred_csv = out_dir / "b8_lr" / "ocr.csv"
    assert list(rq3.read_image_preds(ref_csv).index) == sorted(raw_refs)
    assert list(rq3.read_image_preds(ocr_pred_csv).index) == sorted(raw_ocr)
    for csv_text in (ref_csv.read_text(encoding="utf-8"), ocr_pred_csv.read_text(encoding="utf-8")):
        assert "0912345678" not in csv_text
        assert "Tuyển GẤP" not in csv_text


def test_meta_json_mismatch_raises(tmp_path):
    _, model_path, meta_path = _fit_tiny_joblib_pipeline(tmp_path)
    model_path.write_bytes(b"corrupted-joblib")
    with pytest.raises(ValueError, match="sha256"):
        rq3_predict.load_joblib_estimator(model_path, meta_path)


def test_provenance_and_symlink_guards(tmp_path):
    ocr_csv, refs_dir, prov_path, _, _ = _write_fixture_inputs(tmp_path)

    # 1. Tampered reference file fails provenance check.
    (refs_dir / "real_002.txt").write_text("tampered content", encoding="utf-8")
    with pytest.raises(ValueError, match="Reference file bytes do not match approved inventory"):
        rq3_predict.load_real_ocr_pairs(ocr_csv, refs_dir, reference_provenance=prov_path)

    # Restore valid transcript bytes and test missing approved ID in OCR CSV.
    ocr_csv, refs_dir, prov_path, _, _ = _write_fixture_inputs(tmp_path / "clean_case")
    df = pd.read_csv(ocr_csv, dtype=str, keep_default_na=False)
    df_missing = df[df["image_id"] != "real_006"]
    bad_csv = tmp_path / "missing_real.csv"
    df_missing.to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="do not match approved inventory"):
        rq3_predict.load_real_ocr_pairs(bad_csv, refs_dir, reference_provenance=prov_path)

    # 2. Wrong image_sha256 in OCR CSV fails provenance check.
    df_bad_hash = df.copy()
    df_bad_hash.loc[(df_bad_hash["image_id"] == "real_001") & (df_bad_hash["pipeline"] == "vietocr:vgg_transformer"), "image_sha256"] = "f" * 64
    bad_hash_csv = tmp_path / "bad_hash.csv"
    df_bad_hash.to_csv(bad_hash_csv, index=False)
    with pytest.raises(ValueError, match="image_sha256 in ocr_outputs.csv"):
        rq3_predict.load_real_ocr_pairs(bad_hash_csv, refs_dir, reference_provenance=prov_path)

    # 3. Duplicate real image_id fails.
    dup_csv = tmp_path / "dup.csv"
    pd.concat([df, df.iloc[[0]]], ignore_index=True).to_csv(dup_csv, index=False)
    with pytest.raises(ValueError, match="Duplicate real image_id"):
        rq3_predict.load_real_ocr_pairs(dup_csv, refs_dir)

    # 4. Symlinked reference file or ocr_csv fails.
    sym_csv = tmp_path / "sym_ocr.csv"
    sym_csv.symlink_to(ocr_csv)
    with pytest.raises(ValueError, match="Symlink not allowed"):
        rq3_predict.load_real_ocr_pairs(sym_csv, refs_dir)

    target_txt = tmp_path / "outside.txt"
    target_txt.write_text("outside", encoding="utf-8")
    (refs_dir / "real_001.txt").unlink()
    (refs_dir / "real_001.txt").symlink_to(target_txt)
    with pytest.raises(ValueError, match="Symlink not allowed"):
        rq3_predict.load_real_ocr_pairs(ocr_csv, refs_dir)


def test_hf_seqcls_backend_reorders_id2label_and_segments(monkeypatch):
    class DummyTokenizer:
        def __init__(self):
            self.calls = []

        def __call__(self, batch, *, padding, truncation, max_length, return_tensors):
            assert padding is True and truncation is True and max_length == 128 and return_tensors == "pt"
            self.calls.append(list(batch))
            return {"input_ids": torch.ones((len(batch), 4), dtype=torch.long)}

    class DummyConfig:
        id2label = {0: "SEEDING", 1: "CLEAN", 2: "WARNING"}

    class DummyOutputs:
        def __init__(self, logits):
            self.logits = logits

    class DummyModel:
        config = DummyConfig()

        def eval(self):
            self.eval_called = True

        def __call__(self, **encoded):
            n = encoded["input_ids"].shape[0]
            # High logit for index 0 ("seeding") on first item, index 2 ("warning") on others.
            logits = torch.tensor([[5.0, 0.0, 0.0] if i == 0 else [0.0, 0.0, 5.0] for i in range(n)])
            return DummyOutputs(logits)

    seg_calls = []
    monkeypatch.setattr("src.prep.segment.segmented", lambda t: seg_calls.append(t) or t.replace(" ", "_"))

    tok = DummyTokenizer()
    mdl = DummyModel()
    proba, classes = rq3_predict.predict_with_hf_seqcls(
        None,
        ["<b>Tin A</b>", "Tin B", "   "],
        batch_size=2,
        max_length=128,
        segment=True,
        tokenizer=tok,
        model=mdl,
    )
    assert getattr(mdl, "eval_called", False) is True
    assert classes == ("seeding", "clean", "warning")
    assert seg_calls == ["tin a", "tin b"]
    assert tok.calls == [["tin_a", "tin_b"], [""]]
    assert proba.shape == (3, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert proba[0, 0] > 0.95  # seeding index 0
    assert proba[1, 2] > 0.95  # warning index 2


def test_rq3_predict_feeds_two_step_rq3_workflow(tmp_path):
    ocr_csv, refs_dir, prov_path, raw_refs, _ = _write_fixture_inputs(tmp_path)
    _, model_path, meta_path = _fit_tiny_joblib_pipeline(tmp_path)
    preds_dir = tmp_path / "preds_rq3"

    rq3_predict.main([
        "--ocr-csv", str(ocr_csv),
        "--references", str(refs_dir),
        "--out-dir", str(preds_dir),
        "--model-id", "b8_lr",
        "--backend", "joblib",
        "--model-path", str(model_path),
        "--meta-json", str(meta_path),
        "--reference-provenance", str(prov_path),
    ])

    points_path = tmp_path / "h13_points.csv"
    pd.DataFrame([
        dict(image_id="real_001", image_type="real", group="g1", mean_conf=0.92, cer=0.05),
        dict(image_id="real_002", image_type="real", group="g2", mean_conf=0.88, cer=0.08),
        dict(image_id="real_003", image_type="real", group="g3", mean_conf=0.84, cer=0.12),
        dict(image_id="real_004", image_type="real", group="g4", mean_conf=0.45, cer=0.40),
        dict(image_id="real_005", image_type="real", group="g5", mean_conf=0.91, cer=0.04),
        dict(image_id="real_006", image_type="real", group="g6", mean_conf=0.40, cer=0.45),
    ]).to_csv(points_path, index=False)

    manifest = tmp_path / "selection.json"
    assert rq3.main([
        "--points", str(points_path),
        "--preds-dir", str(preds_dir),
        "--models", "b8_lr",
        "--target-recall", "0.8",
        "--select-only",
        "--selection-out", str(manifest),
    ]) == 0
    assert manifest.is_file()

    figures_dir = tmp_path / "figures"
    assert rq3.main([
        "--points", str(points_path),
        "--preds-dir", str(preds_dir),
        "--models", "b8_lr",
        "--selection-manifest", str(manifest),
        "--figures-dir", str(figures_dir),
    ]) == 0
    report = (figures_dir / "B21_ocr_flip.md").read_text(encoding="utf-8")
    assert "`b8_lr`" in report
    assert "gain vs random pp" in report
    assert len(raw_refs) == 6


def test_b8_train_backend_reads_only_train_and_uses_free_text(tmp_path, monkeypatch):
    ocr_csv, refs_dir, prov_path, raw_refs, _ = _write_fixture_inputs(tmp_path)
    out_dir = tmp_path / "preds_rq3"
    requested_splits = []

    train_df = pd.DataFrame([
        {"text": "nhân viên kho giờ hành chính", "label": "clean"},
        {"text": "kế toán tổng hợp lương 12 triệu", "label": "clean"},
        {"text": "đặt cọc đóng phí đồng phục trước phỏng vấn", "label": "warning"},
        {"text": "thu phí trước khi nhận việc", "label": "warning"},
        {"text": "cộng tác viên đăng bài seeding mỗi ngày", "label": "seeding"},
        {"text": "tuyển cộng tác viên seeding bình luận", "label": "seeding"},
    ])

    def fake_load_data(split, **kwargs):
        requested_splits.append((split, kwargs.get("splits_dir")))
        assert split == "train"
        return train_df

    monkeypatch.setattr("src.data.split.load_data", fake_load_data)

    rc = rq3_predict.main([
        "--ocr-csv", str(ocr_csv),
        "--references", str(refs_dir),
        "--out-dir", str(out_dir),
        "--model-id", "b8_lr",
        "--backend", "b8-train",
        "--splits-dir", str(tmp_path / "fake_splits"),
        "--reference-provenance", str(prov_path),
    ])
    assert rc == 0
    assert requested_splits == [("train", tmp_path / "fake_splits")]
    assert list(rq3.read_image_preds(out_dir / "b8_lr" / "reference.csv").index) == sorted(raw_refs)
    assert list(rq3.read_image_preds(out_dir / "b8_lr" / "ocr.csv").index) == sorted(raw_refs)


def test_cli_validation_errors(tmp_path):
    ocr_csv, refs_dir, _, _, _ = _write_fixture_inputs(tmp_path)
    base = [
        "--ocr-csv", str(ocr_csv),
        "--references", str(refs_dir),
        "--out-dir", str(tmp_path / "out"),
        "--model-id", "b8_lr",
    ]
    with pytest.raises(SystemExit):
        rq3_predict.main([*base, "--backend", "joblib"])
    with pytest.raises(SystemExit):
        rq3_predict.main([*base, "--backend", "b8-train", "--meta-json", str(tmp_path / "m.json")])
    with pytest.raises(SystemExit):
        rq3_predict.main([*base, "--backend", "joblib", "--model-path", str(tmp_path / "m.joblib"), "--segment"])
    with pytest.raises(SystemExit):
        rq3_predict.main([
            *base, "--backend", "joblib", "--model-path", str(tmp_path / "m.joblib"),
            "--extra-model-paths", str(tmp_path / "m2"),
        ])


def test_svm_train_backend_reads_only_train_and_uses_free_text(tmp_path, monkeypatch):
    ocr_csv, refs_dir, prov_path, raw_refs, _ = _write_fixture_inputs(tmp_path)
    out_dir = tmp_path / "preds_rq3"
    requested_splits = []

    # CalibratedClassifierCV(cv=3) requires >= 3 examples per class.
    train_df = pd.DataFrame([
        {"text": "nhân viên kho giờ hành chính", "label": "clean"},
        {"text": "kế toán tổng hợp lương 12 triệu", "label": "clean"},
        {"text": "tuyển lễ tân văn phòng giờ hành chính", "label": "clean"},
        {"text": "đặt cọc đóng phí đồng phục trước phỏng vấn", "label": "warning"},
        {"text": "thu phí trước khi nhận việc", "label": "warning"},
        {"text": "nộp phí hồ sơ giữ chỗ ngay hôm nay", "label": "warning"},
        {"text": "cộng tác viên đăng bài seeding mỗi ngày", "label": "seeding"},
        {"text": "tuyển cộng tác viên seeding bình luận", "label": "seeding"},
        {"text": "việc nhẹ lương cao seeding tại nhà", "label": "seeding"},
    ])

    def fake_load_data(split, **kwargs):
        requested_splits.append((split, kwargs.get("splits_dir")))
        assert split == "train"
        return train_df

    monkeypatch.setattr("src.data.split.load_data", fake_load_data)

    rc = rq3_predict.main([
        "--ocr-csv", str(ocr_csv),
        "--references", str(refs_dir),
        "--out-dir", str(out_dir),
        "--model-id", "svm",
        "--backend", "svm-train",
        "--splits-dir", str(tmp_path / "fake_splits"),
        "--reference-provenance", str(prov_path),
    ])
    assert rc == 0
    assert requested_splits == [("train", tmp_path / "fake_splits")]
    assert list(rq3.read_image_preds(out_dir / "svm" / "reference.csv").index) == sorted(raw_refs)
    assert list(rq3.read_image_preds(out_dir / "svm" / "ocr.csv").index) == sorted(raw_refs)


def test_hf_seqcls_ensemble_averages_checkpoints_in_label_order(tmp_path, monkeypatch):
    calls = []

    def fake_single(path, texts, **kwargs):
        calls.append((Path(path).name, list(texts), kwargs.get("segment")))
        n = len(list(texts))
        if Path(path).name == "s42":
            # Order ("seeding", "clean", "warning") -> clean=0.8, warning=0.1, seeding=0.1
            return np.tile([0.1, 0.8, 0.1], (n, 1)), ("seeding", "clean", "warning")
        # Order ("clean", "warning", "seeding") -> clean=0.2, warning=0.7, seeding=0.1
        return np.tile([0.2, 0.7, 0.1], (n, 1)), ("clean", "warning", "seeding")

    monkeypatch.setattr(rq3_predict, "predict_with_hf_seqcls", fake_single)
    monkeypatch.setattr("src.prep.segment.segmented", lambda t: t.replace(" ", "_"))

    proba, classes = rq3_predict.predict_with_hf_seqcls_ensemble(
        [tmp_path / "s42", tmp_path / "s43"],
        ["Tuyển nhân viên", "   "],
        segment=True,
    )
    assert classes == ("clean", "warning", "seeding")
    assert calls[0] == ("s42", ["tuyển_nhân_viên", ""], False)
    assert calls[1] == ("s43", ["tuyển_nhân_viên", ""], False)
    assert np.allclose(proba, [[0.5, 0.4, 0.1], [0.5, 0.4, 0.1]])


def test_hybrid_backend_enforces_nomissing_and_uses_free_text_features(tmp_path):
    from safetensors.torch import save_file
    from transformers import RobertaConfig, RobertaModel
    from src.data.text import DEFAULT_ORDER
    from src.features.build_matrix import FeatureMatrix
    from src.models.hybrid import HybridClassifier

    # Tiny structured train DataFrame to fit FeatureMatrix.
    base_row = {col: "mô tả bình thường" for col in DEFAULT_ORDER}
    base_row.update({"min_salary": "8", "max_salary": "12", "salary_type": "triệu", "job_type": "Văn phòng"})
    warn_row = {**base_row, "body": "Đóng phí đặt cọc 500k liên hệ zalo 0912345678"}
    train_df = pd.DataFrame([base_row, warn_row, base_row])

    # 1. Variant WITH 'missing' group must be rejected for RQ3 free-text inference.
    fm_full = FeatureMatrix(groups=("missing", "salary", "keyword", "obfuscation")).fit(train_df)
    cfg = RobertaConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, pad_token_id=1)
    mdl_full = HybridClassifier(RobertaModel(cfg), fm_full.n_features_, hidden=8)

    class TinyTok:
        pad_token_id = 1

        def __call__(self, texts, *, max_length, truncation):
            assert truncation is True and max_length == 64
            return {
                "input_ids": [[0, 4, 5, 2] for _ in texts],
                "attention_mask": [[1, 1, 1, 1] for _ in texts],
            }

    with pytest.raises(ValueError, match="no-missing variant"):
        rq3_predict.predict_with_hybrid(
            None,
            ["Tuyển gấp đóng phí"],
            max_length=64,
            tokenizer=TinyTok(),
            model=mdl_full,
            feature_matrix=fm_full,
        )

    # 2. No-missing variant saved on disk works via _load_hybrid_checkpoint + predict_with_hybrid.
    fm_nomissing = FeatureMatrix(groups=("salary", "keyword", "obfuscation")).fit(train_df)
    mdl_nomissing = HybridClassifier(RobertaModel(cfg), fm_nomissing.n_features_, hidden=8)
    ckpt = tmp_path / "hybrid_nomissing_ckpt"
    ckpt.mkdir()
    save_file({k: v.detach().cpu().contiguous() for k, v in mdl_nomissing.state_dict().items()},
              str(ckpt / rq3_predict.HYBRID_WEIGHTS_FILE))
    mdl_nomissing.encoder.config.save_pretrained(ckpt)
    spec = {
        "n_features": mdl_nomissing.n_features,
        "hidden": 8,
        "dropout": 0.1,
        "groups": list(fm_nomissing.groups),
        "feature_names": list(fm_nomissing.feature_names_),
    }
    (ckpt / rq3_predict.HYBRID_SPEC_FILE).write_text(json.dumps(spec), encoding="utf-8")
    joblib.dump(fm_nomissing, ckpt / rq3_predict.HYBRID_FEATURES_FILE)

    proba, classes = rq3_predict.predict_with_hybrid(
        [ckpt],
        ["<b>TUYỂN GẤP</b> đóng phí 500k 🔥", "   "],
        batch_size=2,
        max_length=64,
        device="cpu",
        tokenizer=TinyTok(),
    )
    assert classes == ("clean", "warning", "seeding")
    assert proba.shape == (2, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
