import numpy as np
import pytest

from src.data.load import LABELS
from src.eval.preds import write_preds
from src.models import frozen
from tests.test_run_baseline import fake_split


def _train_val():
    train, val = fake_split(n=200, seed=0), fake_split(n=60, seed=1)
    return train, val


def test_build_knows_only_the_two_frozen_classic_models():
    assert frozen.build("b8_lr").named_steps["clf"].class_weight == "balanced"
    assert frozen.build("svm").named_steps["clf"].estimator.class_weight is None
    with pytest.raises(ValueError):
        frozen.build("phobert")


@pytest.mark.parametrize("model_id", ["b8_lr", "svm"])
def test_freeze_saves_when_val_matches_and_predictor_reproduces_it(tmp_path, model_id):
    train, val = _train_val()
    pipe = frozen.build(model_id).fit(frozen._inputs(train), train["label"].to_numpy())
    proba = frozen.proba_labels_order(pipe, val)
    write_preds(model_id, "val", val["recruitment_id"], proba, preds_dir=tmp_path / "preds")

    path = frozen.freeze(model_id, train, val, out_dir=tmp_path / "ck", preds_dir=tmp_path / "preds")
    assert path.exists()
    got = frozen.predict_sklearn(path, val.drop(columns=["label"]), {})
    assert got.shape == (len(val), len(LABELS))
    np.testing.assert_allclose(got, proba, atol=1e-9)
    np.testing.assert_allclose(got.sum(axis=1), 1, atol=1e-9)


def test_freeze_refuses_and_writes_nothing_when_refit_differs(tmp_path):
    train, val = _train_val()
    rng = np.random.default_rng(0)
    wrong = rng.dirichlet(np.ones(3), len(val))
    write_preds("b8_lr", "val", val["recruitment_id"], wrong, preds_dir=tmp_path / "preds")
    with pytest.raises(SystemExit, match="differs"):
        frozen.freeze("b8_lr", train, val, out_dir=tmp_path / "ck", preds_dir=tmp_path / "preds")
    assert not (tmp_path / "ck").exists()


def test_predictor_specs_match_lock_format():
    from src.eval.lock import PREDICTOR
    for spec in ("src.models.frozen:predict_sklearn", "src.models.frozen:predict_phobert"):
        assert PREDICTOR.match(spec)
