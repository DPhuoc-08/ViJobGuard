"""Test P1 (#126) trên dữ liệu giả; không cần data/."""
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.load import LABELS
from src.eval import calibration as cal
from src.eval.preds import write_preds


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def synthetic(n=3000, sharpen=1.0, seed=0):
    """Nhãn rút từ softmax(z); mô hình báo softmax(sharpen * z): sharpen > 1 là quá tự tin."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, (n, 3))
    true_p = softmax(z)
    y = np.array([rng.choice(3, p=p) for p in true_p])
    return softmax(sharpen * z), y


def test_apply_temperature_keeps_argmax_and_identity():
    p, _ = synthetic(200)
    assert np.allclose(cal.apply_temperature(p, 1.0), p, atol=1e-9)
    hot = cal.apply_temperature(p, 3.0)
    assert (hot.argmax(1) == p.argmax(1)).all()
    assert (hot.max(1) <= p.max(1) + 1e-12).all()          # T > 1 làm bớt tự tin
    assert np.allclose(hot.sum(1), 1)


def test_fit_temperature_recovers_overconfidence():
    p, y = synthetic(sharpen=2.0)
    t = cal.fit_temperature(p, y)
    assert 1.6 < t < 2.5
    assert cal.nll(cal.apply_temperature(p, t), y) < cal.nll(p, y)


def test_reliability_hand_computed_ece():
    # 2 tin: độ chắc 0.95 đúng, 0.55 sai; 10 bin → ECE = 0.5*|0.95-1| + 0.5*|0.55-0| = 0.3
    p = np.array([[0.95, 0.03, 0.02], [0.55, 0.40, 0.05]])
    ece, table = cal.reliability(p, np.array([0, 1]), n_bins=10)
    assert ece == pytest.approx(0.30)
    assert table["n"].sum() == 2


def test_calibrated_data_has_small_ece_and_overconfident_large():
    p, y = synthetic(sharpen=1.0, seed=1)
    q, _ = synthetic(sharpen=3.0, seed=1)
    assert cal.reliability(p, y)[0] < 0.04 < cal.reliability(q, y)[0]


def test_cross_fit_uses_other_folds():
    p, y = synthetic(sharpen=2.0, seed=2)
    fold = np.arange(len(y)) % 5
    out = cal.cross_fit(p, y, fold)
    assert out.shape == p.shape and (out.argmax(1) == p.argmax(1)).all()
    assert cal.reliability(out, y)[0] < cal.reliability(p, y)[0]


def test_threshold_by_budget_and_risk_coverage():
    rng = np.random.default_rng(3)
    conf = rng.random(1000)
    tau = cal.threshold_by_budget(conf, 0.2)
    assert (conf < tau).mean() == pytest.approx(0.2, abs=0.01)
    with pytest.raises(ValueError):
        cal.threshold_by_budget(conf, 0)
    correct_good = conf > 0.3                  # độ chắc xếp hạng đúng
    correct_rand = rng.random(1000) > 0.3
    cov, risk, aurc_good = cal.risk_coverage(conf, correct_good)
    assert cov[-1] == 1 and risk[-1] == pytest.approx(0.3, abs=0.01)
    assert aurc_good < cal.risk_coverage(conf, correct_rand)[2]


def test_review_report_beats_random_when_confidence_ranks_errors():
    p, y = synthetic(sharpen=1.0, seed=4)
    r = cal.review_report(y, p.argmax(1), p.max(1), cal.threshold_by_budget(p.max(1)), n=200)
    assert r["review_rate"] == pytest.approx(0.2, abs=0.01)
    assert r["delta"] > 0 and r["delta_ci_low"] > 0 and r["beats_random"]


def _fake_splits(n_train=600, n_val=300, seed=5):
    rng = np.random.default_rng(seed)
    tr = pd.DataFrame({"recruitment_id": [str(1000 + i) for i in range(n_train)],
                       "label": rng.choice(LABELS, n_train), "fold": np.arange(n_train) % 5})
    va = pd.DataFrame({"recruitment_id": [str(9000 + i) for i in range(n_val)], "label": rng.choice(LABELS, n_val)})
    return tr, va


def _fake_preds(truth, sharpen, seed):
    rng = np.random.default_rng(seed)
    y = np.array([LABELS.index(v) for v in truth["label"]])
    z = rng.normal(0, 1, (len(y), 3))
    z[np.arange(len(y)), y] += 1.5                           # lớp đúng có logit cao hơn
    return softmax(sharpen * z)


def test_select_then_evaluate_flow(tmp_path):
    tr, va = _fake_splits()
    preds = tmp_path / "preds"
    write_preds("m", "oof", tr["recruitment_id"], _fake_preds(tr, 2.5, 1), fold=tr["fold"], preds_dir=preds)
    write_preds("m", "oof_post", tr["recruitment_id"], _fake_preds(tr, 1.0, 2), fold=tr["fold"], preds_dir=preds)
    write_preds("m", "val", va["recruitment_id"], _fake_preds(va, 2.5, 3), preds_dir=preds)
    out = tmp_path / "p1_thresholds.yaml"
    res = cal.select(["m"], 0.2, preds, tmp_path / "fig", out, train=tr)
    reg = yaml.safe_load(out.read_text())["models"]["m"]
    assert reg["temperature"] > 1                           # dự đoán giả quá tự tin
    assert res["table"].iloc[0]["oof_review_rate"] == pytest.approx(0.2, abs=0.01)
    assert (tmp_path / "fig" / "H14_calibration.png").exists() and (tmp_path / "fig" / "H15_risk_coverage.png").exists()
    ev = cal.evaluate_registered(["m"], out, preds, tmp_path / "fig", n=100, require_commit=False, train=tr, val=va)
    t = ev["table"]
    assert list(t["data"]) == ["val", "oof (post)"]          # oof_page không có thì bỏ qua
    assert (t["ece_after"] < t["ece_before"]).iloc[0]
    assert "Hơn ngẫu nhiên" in (tmp_path / "fig" / "P1_evaluate_m.md").read_text(encoding="utf-8")


def test_evaluate_refuses_uncommitted_thresholds(tmp_path):
    probe = cal.ROOT / "reports" / "progress2" / "_p1_uncommitted_probe.yaml"
    probe.write_text(yaml.safe_dump({"models": {"m": {"temperature": 1.0, "tau": 0.5}}}), encoding="utf-8")
    try:
        assert not cal.file_is_committed(probe)
        with pytest.raises(RuntimeError, match="not committed"):
            cal.evaluate_registered(["m"], probe, tmp_path, tmp_path)
    finally:
        probe.unlink()


def _two_models(tmp_path):
    tr, va = _fake_splits()
    preds = tmp_path / "preds"
    for i, m in enumerate(("a", "b")):
        write_preds(m, "oof", tr["recruitment_id"], _fake_preds(tr, 2.0 + i, 10 + i), fold=tr["fold"], preds_dir=preds)
        write_preds(m, "val", va["recruitment_id"], _fake_preds(va, 2.0 + i, 20 + i), preds_dir=preds)
    return tr, va, preds


def test_select_adds_models_without_changing_registered_ones(tmp_path):
    tr, va, preds = _two_models(tmp_path)
    out, fig = tmp_path / "p1.yaml", tmp_path / "fig"
    cal.select(["a"], 0.2, preds, fig, out, train=tr)
    first = cal.registered(out)["a"]
    with pytest.raises(ValueError, match="already registers"):
        cal.select(["b"], 0.2, preds, fig, out, train=tr)            # thiếu "a" thì từ chối
    cal.select(["a", "b"], 0.2, preds, fig, out, train=tr)
    reg = cal.registered(out)
    assert list(reg) == ["a", "b"] and reg["a"] == first
    with pytest.raises(ValueError, match="may not change"):
        cal.select(["a", "b"], 0.3, preds, fig, out, train=tr)       # đổi ngân sách làm đổi τ của "a"
    assert cal.registered(out)["a"] == first                          # file không bị ghi khi từ chối


def test_evaluate_runs_once_per_model(tmp_path):
    tr, va, preds = _two_models(tmp_path)
    out, fig = tmp_path / "p1.yaml", tmp_path / "fig"
    cal.select(["a", "b"], 0.2, preds, fig, out, train=tr)
    kw = dict(n=50, require_commit=False, train=tr, val=va)
    cal.evaluate_registered(["a"], out, preds, fig, **kw)
    before = cal.evaluate_file("a", fig).read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="already evaluated"):
        cal.evaluate_registered(["a", "b"], out, preds, fig, **kw)
    assert not cal.evaluate_file("b", fig).exists()                   # từ chối trước khi đọc val
    cal.evaluate_registered(["b"], out, preds, fig, **kw)
    assert cal.evaluate_file("a", fig).read_text(encoding="utf-8") == before
    assert cal.evaluate_file("b_lr", fig).name == "P1_evaluate_b_lr.md"
    assert cal.evaluate_file("b8_lr", fig).name == "P1_evaluate.md"


def test_evaluate_rejects_unregistered_model_before_reading_val(tmp_path):
    tr, va, preds = _two_models(tmp_path)
    out = tmp_path / "p1.yaml"
    cal.select(["a"], 0.2, preds, tmp_path / "fig", out, train=tr)
    with pytest.raises(ValueError, match="no registered"):
        cal.evaluate_registered(["a", "b"], out, preds, tmp_path / "fig", n=50, require_commit=False, train=tr, val=va)
    assert not cal.evaluate_file("a", tmp_path / "fig").exists()


# ---------------------------------------------------------------- bước 3: test sau G4
def _test_setup(tmp_path, with_row=True):
    p, y = synthetic(600, sharpen=2.5, seed=7)
    ids = [f"t{i}" for i in range(len(y))]
    truth = pd.DataFrame({"recruitment_id": ids, "label": [LABELS[i] for i in y]})
    preds = {fmt: pd.DataFrame({"recruitment_id": ids[::-1], **{c: p[::-1, k] for k, c in enumerate(cal.PROB_COLS)}})
             for fmt in cal.TEST_FORMATS}                     # đảo thứ tự để kiểm bước căn theo id
    thr = tmp_path / "p1_thresholds.yaml"
    thr.write_text(yaml.safe_dump({"models": {"m": {"temperature": 2.0, "tau": 0.5}}}), encoding="utf-8")
    reg = tmp_path / "registry.csv"
    rows = [{"ngay": "2026-12-12", "nguoi": "x", "ma": "P1" + ("-test" if with_row else ""), "gia_thuyet": "",
             "du_doan": "", "ly_do": "", "phan_tich": ""}]
    pd.DataFrame(rows).to_csv(reg, index=False)
    return truth, preds, thr, reg


def test_evaluate_test_reports_three_formats_once(tmp_path):
    truth, preds, thr, reg = _test_setup(tmp_path)
    fig = tmp_path / "fig"
    res = cal.evaluate_test(["m"], lambda: truth, lambda m, f: preds[f], thr, fig, reg, n=50, require_commit=False)
    t = res["table"]
    assert list(t["data"]) == ["test (structured)", "test (page)", "test (post)"]
    assert (t["ece_after"] < t["ece_before"]).all()          # T = 2 làm dự đoán quá tự tin bớt tự tin
    text = (fig / cal.TEST_FILE).read_text(encoding="utf-8")
    assert text.startswith("# P1 bước 3") and "P1-test" in text and "| `m` | test (post) |" in text
    with pytest.raises(RuntimeError, match="written once"):
        cal.evaluate_test(["m"], lambda: truth, lambda m, f: preds[f], thr, fig, reg, n=50, require_commit=False)


def test_evaluate_test_needs_registry_row_before_reading_labels(tmp_path):
    truth, preds, thr, reg = _test_setup(tmp_path, with_row=False)

    def read_labels():
        raise AssertionError("labels must not be read without a registered P1-test row")
    with pytest.raises(RuntimeError, match="P1-test"):
        cal.evaluate_test(["m"], read_labels, lambda m, f: preds[f], thr, tmp_path, reg, n=50, require_commit=False)


def test_evaluate_test_rejects_incomplete_predictions(tmp_path):
    truth, preds, thr, reg = _test_setup(tmp_path)
    preds["page"] = preds["page"].iloc[1:]
    with pytest.raises(ValueError, match="do not cover exactly"):
        cal.evaluate_test(["m"], lambda: truth, lambda m, f: preds[f], thr, tmp_path, reg, n=50, require_commit=False)
