import csv
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.load import LABELS
from src.eval import lock
from src.ocr import rq3_predict, rq3_synthetic


@pytest.mark.parametrize("model_id", ["b8_lr", "svm"])
def test_frozen_dataframe_checkpoint_accepts_free_text_without_refit(tmp_path, model_id):
    import joblib
    from src.models.frozen import build

    texts = [f"tuyển dụng {word}" for word in ("kế toán", "đóng phí", "quảng cáo") for _ in range(6)]
    frame = pd.DataFrame({"text": texts})
    full = build(model_id).fit(frame, np.repeat(LABELS, 6))
    weights = tmp_path / "model.joblib"
    joblib.dump(full, weights)
    expected_hash = lock.sha256_file(weights)
    estimator = rq3_predict.load_joblib_estimator(weights)
    actual, classes = rq3_predict.predict_with_estimator(estimator, texts)
    np.testing.assert_allclose(actual, full.predict_proba(frame), atol=1e-12)
    assert list(classes) == list(full.classes_)
    assert lock.sha256_file(weights) == expected_hash


def test_synthetic_rq3_uses_one_prediction_per_post_and_scores_only_after_g4(tmp_path, monkeypatch):
    rows, ocr_rows = [], []
    for post, count in (("03", 2), ("02", 1), ("01", 1)):
        for page in range(count, 0, -1):
            reference = tmp_path / f"{post}_{page}.txt"
            reference.write_text(f"ref {post}/{page}", encoding="utf-8")
            for quality in ("noisy", "clean"):
                ident = f"{reference.stem}_{quality}"
                kind = f"synthetic_{quality}"
                rows.append(dict(image_id=ident, image_type=kind, quality=quality,
                                 source_kind="frozen_test_split", source_group_id=post,
                                 page_index=page, page_count=count, ground_truth_path=reference.name,
                                 ground_truth_sha256=lock.sha256_file(reference)))
                ocr_rows.append(dict(image_id=ident, image_type=kind, pipeline=rq3_predict.DEFAULT_PIPELINE,
                                     text=f"{quality} {post}/{page}"))
    dataset_manifest = tmp_path / "manifest.json"
    dataset_manifest.write_text(json.dumps(rows), encoding="utf-8")
    ocr_csv = tmp_path / "ocr_outputs.csv"
    with ocr_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ocr_rows[0].keys())
        writer.writeheader()
        writer.writerows(ocr_rows)
    (tmp_path / "run_status.json").write_text(json.dumps(
        {"status": "completed", "manifest_sha256": lock.sha256_file(dataset_manifest)}), encoding="utf-8")

    weights = tmp_path / "model.joblib"
    weights.write_bytes(b"frozen model fixture")
    manifest = tmp_path / "freeze.yaml"
    manifest.write_text(yaml.safe_dump({"data_version": "v2", "models": [
        {"model_id": "dummy", "commit": "a" * 40, "weights": str(weights),
         "sha256": lock.sha256_file(weights), "predictor": "src.models.dummy:predict_test",
         "config": {"seed": 42}},
    ]}), encoding="utf-8")
    marker = tmp_path / "test_lock.yaml"
    out = tmp_path / "preds"
    report = tmp_path / "report.md"
    reads = []

    def read_labels(**kwargs):
        reads.append(kwargs)
        return pd.DataFrame({"recruitment_id": ["03", "01", "02"], "label": [LABELS[2], LABELS[0], LABELS[1]]})

    monkeypatch.setattr(lock, "read_test_labels", read_labels)
    score_argv = ["--dataset", str(tmp_path), "--preds-dir", str(out), "--manifest", str(manifest),
                  "--marker", str(marker), "--out", str(report)]
    with pytest.raises(SystemExit) as exc:
        rq3_synthetic.main(score_argv)
    assert exc.value.code == 2
    assert not reads and not report.exists()

    marker.write_text(yaml.safe_dump({"data_version": "v2", "models": ["dummy"], "n_test": 3,
                                      "manifest_sha256": lock.sha256_file(manifest)}), encoding="utf-8")
    inputs = []

    class DummyEstimator:
        classes_ = np.asarray(LABELS)

        def predict_proba(self, texts):
            inputs.append(texts)
            return np.eye(3)[[0, 1, 0]] if texts[0].startswith("noisy") else np.eye(3)

    monkeypatch.setattr(rq3_predict, "load_joblib_estimator", lambda *args: DummyEstimator())
    predict_argv = ["--synthetic-dataset", str(tmp_path), "--ocr-csv", str(ocr_csv), "--out-dir", str(out),
                    "--model-id", "dummy", "--backend", "joblib", "--model-path", str(weights),
                    "--freeze-manifest", str(manifest), "--test-marker", str(marker)]
    assert rq3_predict.main(predict_argv) == 0
    assert inputs[0][-1].index("03/1") < inputs[0][-1].index("03/2")
    assert not reads

    rq3_synthetic.main(score_argv)
    output = report.read_text(encoding="utf-8")
    assert "| dummy | clean | 3 | 1.0000 | 1.0000 | +0.0000 |" in output
    assert "| dummy | noisy | 3 | 1.0000 | 0.5556 | -0.4444 |" in output
    assert "01/1" not in output
    with pytest.raises(SystemExit):
        rq3_synthetic.main(score_argv)
    assert reads == [{"version": "v2", "splits_dir": None, "marker_path": marker}]
