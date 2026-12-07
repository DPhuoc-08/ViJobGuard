import numpy as np

from src.eval.preds import read_preds, write_preds


def test_train_insample_kind_roundtrip(tmp_path):
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    write_preds("svm", "train_insample", ["a", "b"], proba, preds_dir=tmp_path)
    df = read_preds("svm", "train_insample", ["a", "b"], preds_dir=tmp_path)
    assert list(df.columns) == ["recruitment_id", "p_clean", "p_warning", "p_seeding"]
