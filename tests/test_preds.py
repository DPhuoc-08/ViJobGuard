import numpy as np
import pandas as pd
import pytest

from src.data.load import LABELS
from src.eval.preds import (COLUMNS, predicted_labels, proba_in_label_order, read_preds, validate, write_preds)

IDS = [str(1000 + i) for i in range(10)]


def proba(n=10, seed=0):
    p = np.random.default_rng(seed).random((n, 3)) + 0.05
    return p / p.sum(axis=1, keepdims=True)


def test_roundtrip_val(tmp_path):
    p = proba()
    path = write_preds("m1", "val", IDS, p, preds_dir=tmp_path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(COLUMNS["val"])
    back = read_preds("m1", "val", expected_ids=IDS, preds_dir=tmp_path)
    assert list(back["recruitment_id"]) == IDS
    assert np.allclose(back[["p_clean", "p_warning", "p_seeding"]].to_numpy(), p, atol=1e-7)


def test_roundtrip_oof_has_fold_last(tmp_path):
    folds = np.arange(10) % 5
    path = write_preds("m1", "oof", IDS, proba(), fold=folds, preds_dir=tmp_path)
    assert path.read_text(encoding="utf-8").splitlines()[0].endswith(",fold")
    back = read_preds("m1", "oof", expected_folds=pd.Series(folds, index=IDS), preds_dir=tmp_path)
    assert list(back["fold"]) == list(folds)


def test_sklearn_class_order_is_reordered():
    alphabetical = ["clean", "seeding", "warning"]          # model.classes_ của LogisticRegression
    p = np.array([[0.7, 0.2, 0.1]])                          # clean 0.7, seeding 0.2, warning 0.1
    out = proba_in_label_order(p, alphabetical)
    assert out.tolist() == [[0.7, 0.1, 0.2]]
    with pytest.raises(ValueError):
        proba_in_label_order(p, ["a", "b", "c"])


def test_rejects_bad_files(tmp_path):
    good = pd.DataFrame({"recruitment_id": IDS, "p_clean": 0.2, "p_warning": 0.3, "p_seeding": 0.5}).astype(str)
    validate(good, "val")
    for mutate, msg in [
        (lambda d: d.assign(p_clean="0.9"), "sum to 1"),
        (lambda d: d.assign(p_clean="-0.2", p_seeding="1.0"), r"\[0, 1\]"),
        (lambda d: d.assign(p_clean=""), "numbers"),
        (lambda d: pd.concat([d, d.iloc[:1]]), "duplicated"),
        (lambda d: d.rename(columns={"p_clean": "p_x"}), "columns"),
        (lambda d: d.iloc[:0], "no rows"),
    ]:
        with pytest.raises(ValueError, match=msg):
            validate(mutate(good.copy()), "val")
    with pytest.raises(ValueError, match="ids differ"):
        validate(good, "val", expected_ids=IDS[:-1] + ["999"])
    with pytest.raises(ValueError, match="columns"):
        validate(good, "oof")                                # oof needs fold
    with pytest.raises(ValueError, match="fold"):
        validate(good.assign(fold="7"), "oof")
    with pytest.raises(ValueError, match="fold does not match"):
        validate(good.assign(fold="1"), "oof", expected_folds=pd.Series(0, index=IDS))


def test_write_rules(tmp_path):
    with pytest.raises(ValueError, match="fold"):
        write_preds("m1", "oof", IDS, proba(), preds_dir=tmp_path)
    with pytest.raises(ValueError, match="must not"):
        write_preds("m1", "val", IDS, proba(), fold=np.zeros(10), preds_dir=tmp_path)
    with pytest.raises(ValueError, match="model_id"):
        write_preds("Bad-Name", "val", IDS, proba(), preds_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        read_preds("nope", "val", preds_dir=tmp_path)


def test_predicted_labels_argmax_with_tie_to_first_label():
    df = pd.DataFrame({"p_clean": [0.5, 0.2, 0.1], "p_warning": [0.5, 0.6, 0.1], "p_seeding": [0.0, 0.2, 0.8]})
    assert list(predicted_labels(df)) == ["clean", "warning", "seeding"]
    assert set(predicted_labels(df)) <= set(LABELS)


# ---- Dạng đầu vào (kế hoạch v4): oof_page, oof_post cùng cột, cùng luật kiểm với oof ----
@pytest.mark.parametrize("kind", ["oof_page", "oof_post"])
def test_format_kinds_follow_oof_rules(tmp_path, kind):
    fold = np.arange(10) % 5
    path = write_preds("m1", kind, IDS, proba(), fold=fold, preds_dir=tmp_path)
    assert path.name == f"{kind}.csv"
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(COLUMNS["oof"])
    back = read_preds("m1", kind, IDS, pd.Series(fold, index=IDS), preds_dir=tmp_path)
    assert list(back["fold"]) == list(fold)
    with pytest.raises(ValueError, match="need `fold`"):
        write_preds("m1", kind, IDS, proba(), preds_dir=tmp_path)
    with pytest.raises(ValueError, match="fold does not match"):
        read_preds("m1", kind, IDS, pd.Series((fold + 1) % 5, index=IDS), preds_dir=tmp_path)


def test_no_val_for_format_kinds(tmp_path):
    with pytest.raises(ValueError, match="kind must be one of"):
        write_preds("m1", "val_page", IDS, proba(), preds_dir=tmp_path)


# ---- #172: thư mục chỉ có val.csv (phobert_ens, phobert_s4x) ----

def _fake_load_data(monkeypatch):
    import src.data.split as split

    def fake(name, **kw):
        n = IDS
        df = pd.DataFrame({"recruitment_id": n})
        if name == "train":
            df["fold"] = [i % 5 for i in range(len(n))]
        return df
    monkeypatch.setattr(split, "load_data", fake)


def test_parse_kinds():
    from src.eval.preds import parse_kinds
    assert parse_kinds("val") == ("val",)
    assert parse_kinds("oof, val") == ("oof", "val")
    for bad in ("", " , ", "test", "val,vall"):
        with pytest.raises(ValueError, match="--kinds"):
            parse_kinds(bad)


def test_val_only_dir_passes_with_kinds_val_only(tmp_path, monkeypatch, capsys):
    from src.eval.preds import main
    _fake_load_data(monkeypatch)
    write_preds("ens", "val", IDS, proba(), preds_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="oof.csv"):      # mặc định vẫn đòi đủ oof + val
        main(["ens", "--preds-dir", str(tmp_path)])
    main(["ens", "--kinds", "val", "--preds-dir", str(tmp_path)])
    assert "ens/val.csv: OK" in capsys.readouterr().out


def test_dir_missing_both_still_fails(tmp_path, monkeypatch):
    from src.eval.preds import main
    _fake_load_data(monkeypatch)
    (tmp_path / "ens").mkdir()
    for argv in (["ens"], ["ens", "--kinds", "val"], ["ens", "--kinds", "oof,val"]):
        with pytest.raises(FileNotFoundError):
            main([*argv, "--preds-dir", str(tmp_path)])


def test_kinds_val_still_validates_val_content(tmp_path, monkeypatch):
    from src.eval.preds import main
    _fake_load_data(monkeypatch)
    write_preds("ens", "val", IDS, proba(), preds_dir=tmp_path)
    df = pd.read_csv(tmp_path / "ens" / "val.csv")
    df.loc[0, "p_clean"] = 0.9                                   # tổng khác 1
    df.to_csv(tmp_path / "ens" / "val.csv", index=False)
    with pytest.raises(ValueError, match="sum to 1"):
        main(["ens", "--kinds", "val", "--preds-dir", str(tmp_path)])
