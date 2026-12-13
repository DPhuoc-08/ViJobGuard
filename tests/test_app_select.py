"""Test A2 (#217) trên dữ liệu giả; không cần data/."""
import numpy as np
import pandas as pd
import pytest

from src.data.load import LABELS
from src.eval.preds import read_preds, write_preds
from src.models import app_select as a2
from tests.test_run_baseline import fake_split


def _texts(train):
    """Ba dạng giả: page thêm tên trường, post bỏ nửa sau (như chỉ còn tiêu đề và mô tả)."""
    s = train["text"]
    return {"structured": s, "page": "tiêu đề: " + s, "post": s.str.split().str[:4].str.join(" ")}


def _setup(tmp_path, with_row=True):
    train = fake_split(200, seed=3)
    preds = tmp_path / "preds"
    rng = np.random.default_rng(0)
    for kind in ("oof", "oof_page", "oof_post"):
        p = rng.dirichlet(np.ones(3), len(train))
        write_preds(a2.FROZEN_ID, kind, train["recruitment_id"], p, fold=train["fold"].to_numpy(), preds_dir=preds)
    reg = tmp_path / "registry.csv"
    pd.DataFrame([{"ngay": "2026-12-13", "nguoi": "x", "ma": a2.REGISTRY_MA if with_row else "A1", "gia_thuyet": "",
                   "du_doan": "", "ly_do": "", "phan_tich": ""}]).to_csv(reg, index=False)
    return train, preds, reg


def test_run_writes_table_preds_and_runs_once(tmp_path):
    train, preds, reg = _setup(tmp_path)
    fig = tmp_path / "fig"
    res = a2.run(train, _texts(train), preds, fig, reg, require_commit=False)
    t = res["table"]
    assert list(t["format"]) == list(a2.FORMATS) and (t["n_folds"] == 5).all()
    assert res["chosen"] == a2.MIXED_ID                     # dự đoán giả của bản đóng băng là ngẫu nhiên
    for kind in ("oof", "oof_page", "oof_post"):
        df = read_preds(a2.MIXED_ID, kind, train["recruitment_id"], train.set_index("recruitment_id")["fold"], preds)
        assert len(df) == len(train)
    text = (fig / a2.OUT_NAME).read_text(encoding="utf-8")
    assert text.startswith("# A2") and f"`{a2.MIXED_ID}`" in text and "| post |" in text
    with pytest.raises(RuntimeError, match="run once"):
        a2.run(train, _texts(train), preds, fig, reg, require_commit=False)


def test_run_needs_registered_rule_before_training(tmp_path, monkeypatch):
    train, preds, reg = _setup(tmp_path, with_row=False)
    monkeypatch.setattr(a2, "mixed_oof", lambda *a, **k: pytest.fail("must not train without a registered A2 row"))
    with pytest.raises(RuntimeError, match="ma=A2"):
        a2.run(train, _texts(train), preds, tmp_path / "fig", reg, require_commit=False)


def test_mixed_oof_trains_on_three_copies_inside_each_fold(monkeypatch):
    train = fake_split(100, seed=1)
    sizes = []
    real = a2.build_pipeline

    def spy(*args, **kw):
        pipe = real(*args, **kw)
        fit = pipe.fit
        pipe.fit = lambda X, y: (sizes.append((len(X), set(X["recruitment_id"]))), fit(X, y))[1]
        return pipe
    monkeypatch.setattr(a2, "build_pipeline", spy)
    probs, classes = a2.mixed_oof(train, _texts(train))
    assert [n for n, _ in sizes] == [3 * 80] * 5            # 4 fold × 20 tin × 3 dạng
    for k, (_, ids) in enumerate(sizes):                    # fold giữ lại không có trong dữ liệu học
        assert not ids & set(train.loc[train["fold"] == k, "recruitment_id"])
    assert all(np.allclose(probs[f].sum(axis=1), 1) for f in a2.FORMATS)


def _table(page, post, structured, worse=(0, 0)):
    return pd.DataFrame([
        {"format": "structured", "delta_mean": structured, "worse_folds": 0, "n_folds": 5},
        {"format": "page", "delta_mean": page, "worse_folds": worse[0], "n_folds": 5},
        {"format": "post", "delta_mean": post, "worse_folds": worse[1], "n_folds": 5}])


@pytest.mark.parametrize("args,chosen", [
    ((0.01, 0.03, -0.005), a2.MIXED_ID),
    ((0.01, 0.03, -0.02), a2.FROZEN_ID),                      # dạng có cấu trúc giảm quá 0,01
    ((-0.001, 0.03, 0.0), a2.FROZEN_ID),                      # page không tăng
    ((0.01, 0.03, 0.0, (0, 2)), a2.FROZEN_ID),                # post kém hơn ở 2/5 fold
])
def test_decide_follows_registered_rule(args, chosen):
    got, reasons = a2.decide(_table(*args))
    assert got == chosen and len(reasons) == 5
    assert all(r.startswith(("pass", "fail")) for r in reasons)


def test_compare_reports_fold_deltas():
    y = np.array(LABELS * 10)
    fold = np.repeat(np.arange(5), 6)
    frozen = {f: np.array(["clean"] * 30, dtype=object) for f in a2.FORMATS}
    mixed = {f: y.copy() for f in a2.FORMATS}
    t = a2.compare(y, fold, frozen, mixed)
    assert (t["delta_mean"] > 0).all() and (t["worse_folds"] == 0).all()
