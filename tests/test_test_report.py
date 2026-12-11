"""Test cho src.eval.test_report (B18-test, #205): dùng dữ liệu giả, không đọc test thật."""
import numpy as np
import pandas as pd
import pytest

from src.data.load import LABELS
from src.eval import test_report as T


def _fake(n: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = [f"r{i:03d}" for i in range(n)]
    truth = pd.DataFrame({"recruitment_id": ids, "label": rng.choice(LABELS, n)})

    def preds(model: str, fmt: str) -> pd.DataFrame:
        p = rng.dirichlet(np.ones(len(LABELS)), n)
        df = pd.DataFrame(p, columns=[f"p_{k}" for k in LABELS])
        df.insert(0, "recruitment_id", ids)
        return df.sample(frac=1, random_state=1)          # thứ tự dòng khác truth

    return truth, preds


def test_collect_aligns_predictions_to_truth_order():
    truth, preds = _fake()
    y, by_fmt = T.collect(["a", "b"], lambda: truth, preds)
    assert list(y) == list(truth["label"])
    assert set(by_fmt) == set(T.FORMATS)
    assert all(len(p) == len(truth) for f in by_fmt.values() for p in f.values())


def test_missing_ids_are_refused():
    truth, preds = _fake()
    with pytest.raises(ValueError, match="do not cover exactly"):
        T.collect(["a"], lambda: truth, lambda m, f: preds(m, f).iloc[:-1])


def test_markdown_is_titled_test_and_has_confusion_and_formats():
    truth, preds = _fake()
    y, by_fmt = T.collect(["a", "b"], lambda: truth, preds)
    md, res = T.build_markdown(y, by_fmt, "a", n=50, seed=42, fig_name=None)
    assert md.startswith("# B18-test")
    assert "tin test" in md and "tin val" not in md
    assert "Ma trận nhầm lẫn" in md and "| `b` | post |" in md
    assert res["paired"]["base"].iloc[0] == "a"
