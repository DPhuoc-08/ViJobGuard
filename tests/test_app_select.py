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


# ---------------------------------------------------------------- bước 2: val một lần
def _val_setup(tmp_path, chosen=a2.MIXED_ID, row=a2.VAL_MA):
    train, preds, _ = _setup(tmp_path)
    val = fake_split(60, seed=9, with_fold=False)
    write_preds(a2.FROZEN_ID, "val", val["recruitment_id"], np.random.default_rng(1).dirichlet(np.ones(3), len(val)),
                preds_dir=preds)
    fig = tmp_path / "fig"
    fig.mkdir()
    (fig / a2.OUT_NAME).write_text(f"# A2\n\n**Mô hình chọn cho app: `{chosen}`.**\n", encoding="utf-8")
    reg = tmp_path / "registry_val.csv"
    pd.DataFrame([{"ngay": "2026-12-13", "nguoi": "x", "ma": row, "gia_thuyet": "", "du_doan": "", "ly_do": "",
                   "phan_tich": ""}]).to_csv(reg, index=False)
    from tests.test_evaluate import HEADER
    results = tmp_path / "results.csv"
    results.write_text(HEADER + "\n", encoding="utf-8")
    kw = dict(texts=_texts(train), val_text=val["text"], preds_dir=preds, fig_dir=fig, registry=reg, results=results,
              checkpoint=tmp_path / "ck" / "m.joblib", require_commit=False)
    return train, val, kw


def test_val_once_writes_row_preds_checkpoint_and_runs_once(tmp_path):
    train, val, kw = _val_setup(tmp_path)
    res = a2.val_once(train, val, **kw)
    assert res["row"]["che_do"] == "val" and res["row"]["ma"] == a2.VAL_MA and "delta vs base" in res["row"]["ghi_chu"]
    assert len(read_preds(a2.MIXED_ID, "val", val["recruitment_id"], preds_dir=kw["preds_dir"])) == len(val)
    assert len(res["sha256"]) == 64 and (tmp_path / "ck" / "m.joblib").exists()
    assert "không có số test" in res["path"].read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="run once"):
        a2.val_once(train, val, **kw)
    assert len(pd.read_csv(kw["results"])) == 1             # lần thứ hai không ghi thêm dòng


@pytest.mark.parametrize("chosen,row,match", [(a2.FROZEN_ID, a2.VAL_MA, "does not choose"), (a2.MIXED_ID, "A2", "ma=A2-val")])
def test_val_once_refuses_before_reading_val(tmp_path, monkeypatch, chosen, row, match):
    train, val, kw = _val_setup(tmp_path, chosen, row)
    monkeypatch.setattr(a2, "fit_mixed", lambda *a, **k: pytest.fail("must not fit or read val"))
    with pytest.raises(RuntimeError, match=match):
        a2.val_once(train, val, **kw)
