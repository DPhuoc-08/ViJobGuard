"""Test P1-mix (#217) trên dữ liệu giả; không cần data/, không đọc dự đoán thật."""
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import yaml

from src.eval import calibration as cal
from src.eval import calibration_mix as mix
from src.eval.preds import write_preds
from tests.test_calibration import _fake_preds, _fake_splits


def _setup(tmp_path, with_row=True):
    """Ba dạng OOF và val giả của bản trộn, một mô hình cũ `a` đã đăng ký qua P1."""
    tr, va = _fake_splits()
    preds, fig, thr, reg = tmp_path / "preds", tmp_path / "fig", tmp_path / "p1.yaml", tmp_path / "registry.csv"
    write_preds("a", "oof", tr["recruitment_id"], _fake_preds(tr, 2.0, 9), fold=tr["fold"], preds_dir=preds)
    for i, (kind, sharpen) in enumerate((("oof", 1.5), ("oof_page", 2.5), ("oof_post", 2.0))):
        write_preds(mix.MIXED_ID, kind, tr["recruitment_id"], _fake_preds(tr, sharpen, i), fold=tr["fold"], preds_dir=preds)
    write_preds(mix.MIXED_ID, "val", va["recruitment_id"], _fake_preds(va, 2.0, 5), preds_dir=preds)
    cal.select(["a"], 0.2, preds, fig, thr, train=tr)
    pd.DataFrame([{"ma": "P1-mix" if with_row else "P1"}]).to_csv(reg, index=False)
    return tr, va, dict(preds_dir=preds, fig_dir=fig, thresholds=thr, require_commit=False), reg


def _snapshot(fig):
    return {p.name: p.read_bytes() for p in fig.iterdir()}


def test_select_pools_app_formats_and_keeps_old_outputs_byte_identical(tmp_path):
    tr, _, kw, reg = _setup(tmp_path)
    yaml_before, figs_before = kw["thresholds"].read_bytes(), _snapshot(kw["fig_dir"])
    (kw["preds_dir"] / mix.MIXED_ID / "oof.csv").unlink()                  # bước chọn không cần dạng có cấu trúc
    (kw["preds_dir"] / mix.MIXED_ID / "val.csv").unlink()                  # và không cần val
    res = mix.select(registry=reg, train=tr, **kw)
    after = kw["thresholds"].read_bytes()
    assert after.startswith(yaml_before) and len(after) > len(yaml_before)
    figs_after = _snapshot(kw["fig_dir"])
    assert {k: figs_after[k] for k in figs_before} == figs_before and set(figs_after) - set(figs_before) == {mix.SELECT_NAME}
    entry = cal.registered(kw["thresholds"])[mix.MIXED_ID]
    assert entry == res["entry"] and entry["formats"] == ["page", "post"] and entry["temperature"] > 1
    assert yaml.safe_dump(yaml.safe_load(after), sort_keys=False).encode() == after   # ghi lại không đổi byte nào
    t = res["table"].set_index("format")
    assert t.loc["page + post", "review_rate"] == pytest.approx(0.2, abs=0.01)        # ngân sách áp trên hai dạng gộp
    assert t.loc["page + post", "ece_after_crossfit"] < t.loc["page + post", "ece_before"]
    with pytest.raises(RuntimeError, match="run once"):
        mix.select(registry=reg, train=tr, **kw)
    assert kw["thresholds"].read_bytes() == after


def test_select_needs_registry_row(tmp_path):
    tr, _, kw, reg = _setup(tmp_path, with_row=False)
    before = kw["thresholds"].read_bytes()
    with pytest.raises(RuntimeError, match="P1-mix"):
        mix.select(registry=reg, train=tr, **kw)
    assert kw["thresholds"].read_bytes() == before


def test_append_refuses_yaml_whose_last_key_is_not_models(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text("models:\n  a:\n    tau: 0.5\nextra:\n  b: 1\n", encoding="utf-8")
    before = p.read_bytes()
    with pytest.raises(RuntimeError, match="last key"):
        mix.append_entry(p, {"tau": 0.4})
    assert p.read_bytes() == before


def test_cross_select_does_not_use_the_held_out_fold():
    tr, _ = _fake_splits()
    y, fold = cal.label_index(tr["label"]), tr["fold"].to_numpy()
    probs = {"page": _fake_preds(tr, 2.0, 1), "post": _fake_preds(tr, 1.0, 2)}
    out, tau = mix.cross_select(probs, y, fold)
    changed = y.copy()
    changed[fold == 0] = (changed[fold == 0] + 1) % 3                       # đổi nhãn fold 0
    out2, tau2 = mix.cross_select(probs, changed, fold)
    assert all(np.array_equal(out[f][fold == 0], out2[f][fold == 0]) for f in probs)
    assert np.array_equal(tau[fold == 0], tau2[fold == 0])
    assert not np.array_equal(tau[fold != 0], tau2[fold != 0])


def test_evaluate_once_with_and_without_val(tmp_path):
    tr, va, kw, reg = _setup(tmp_path)
    with pytest.raises(ValueError, match="run `select` first"):
        mix.evaluate(train=tr, n=20, **kw)
    mix.select(registry=reg, train=tr, **kw)
    t = mix.evaluate(train=tr, n=20, **kw)["table"]                         # không truyền val: không được đọc
    assert list(t["data"]) == ["oof (page)", "oof (post)", "oof (structured)"]
    assert t["review_rate"].iloc[:2].mean() == pytest.approx(0.2, abs=0.03)
    with pytest.raises(RuntimeError, match="run once"):
        mix.evaluate(train=tr, n=20, **kw)
    (kw["fig_dir"] / mix.EVALUATE_NAME).unlink()
    t = mix.evaluate(with_val=True, train=tr, val=va, n=20, **kw)["table"]
    assert t["data"].iloc[-1] == "val (structured)" and t["better_folds"].iloc[-1] == ""
    entry = cal.registered(kw["thresholds"])[mix.MIXED_ID]
    p = cal.load_kind(mix.MIXED_ID, "val", va, kw["preds_dir"])
    expected = (cal.apply_temperature(p, entry["temperature"]).max(axis=1) < entry["tau"]).mean()
    assert t["review_rate"].iloc[-1] == pytest.approx(expected)


def test_p1_module_keeps_mix_entry_and_refuses_to_handle_it(tmp_path):
    tr, va, kw, reg = _setup(tmp_path)
    mix.select(registry=reg, train=tr, **kw)
    before, old_md = kw["thresholds"].read_bytes(), (kw["fig_dir"] / "P1_select.md").read_bytes()
    cal.select(["a"], 0.2, kw["preds_dir"], kw["fig_dir"], kw["thresholds"], train=tr)     # chạy lại P1 vẫn tái lập
    assert kw["thresholds"].read_bytes() == before and (kw["fig_dir"] / "P1_select.md").read_bytes() == old_md
    with pytest.raises(ValueError, match="other input formats"):
        cal.select(["a", mix.MIXED_ID], 0.2, kw["preds_dir"], kw["fig_dir"], kw["thresholds"], train=tr)
    with pytest.raises(ValueError, match="other input formats"):
        cal.evaluate_registered([mix.MIXED_ID], kw["thresholds"], kw["preds_dir"], kw["fig_dir"], require_commit=False,
                                train=tr, val=va)
