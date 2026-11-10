import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer

from src.data.load import LABELS
from src.data.split import write_splits
from src.models.run_baseline import (
    build_pipeline,
    describe,
    log_result,
    main,
    run_cv,
    run_val,
)
from tests.test_evaluate import HEADER

CUES = {"clean": "lương rõ ràng công ty", "warning": "liên hệ sau không rõ", "seeding": "thu nhập khủng việc nhẹ"}


def fake_split(n=200, seed=0, with_fold=True):
    """Tin giả: mỗi nhãn có cụm từ riêng (đúng với xác suất 0,8) cộng nhiễu."""
    rng = np.random.default_rng(seed)
    label = rng.choice(LABELS, n, p=[0.45, 0.33, 0.22])
    cue = np.where(rng.random(n) < 0.8, label, rng.choice(LABELS, n))
    noise = rng.choice(["tuyển", "nhân viên", "bán hàng", "kho", "ca", "quận"], (n, 4))
    text = [f"{CUES[c]} {' '.join(w)}" for c, w in zip(cue, noise)]
    df = pd.DataFrame({"recruitment_id": [f"{seed}-{i}" for i in range(n)], "label": label, "text": text,
                       "text_base": [t.upper() for t in text]})
    df["fold"] = np.arange(n) % 5 if with_fold else -1
    return df


class FitSpy(BaseEstimator, TransformerMixin):
    """Đặc trưng ngoài giả: ghi lại các recruitment_id mà nó được fit."""

    def __init__(self, log=None):
        self.log = log

    def fit(self, X, y=None):
        self.log.append(set(X["recruitment_id"]))
        return self

    def transform(self, X):
        return np.zeros((len(X), 1))


def test_cv_refits_inside_each_fold_and_beats_dummies():
    train = fake_split()
    log = []
    lr = run_cv(train, extra=FitSpy(log))
    assert len(lr["fold_scores"]) == 5 and len(log) == 5
    for k, seen in enumerate(log):                       # mỗi lần fit chỉ thấy 4 fold còn lại
        assert seen == set(train.loc[train["fold"] != k, "recruitment_id"])
    assert lr["macro_f1"] > 0.6 and lr["std"] >= 0
    assert lr["pred"].shape == (len(train),) and set(lr["pred"]) <= set(LABELS)
    majority = run_cv(train, "majority")
    stratified = run_cv(train, "stratified")
    assert set(majority["pred"]) == {"clean"}
    assert majority["macro_f1"] < 0.3 and stratified["macro_f1"] < lr["macro_f1"]
    assert lr["macro_f1"] == pytest.approx(np.mean(lr["fold_scores"]))


def test_cv_is_deterministic_and_rejects_bad_input():
    train = fake_split()
    assert run_cv(train, "stratified")["fold_scores"] == run_cv(train, "stratified")["fold_scores"]
    with pytest.raises(ValueError, match="fold -1"):
        run_cv(fake_split(with_fold=False))
    with pytest.raises(ValueError, match="unknown labels"):
        run_cv(train.assign(label="CLEAN"))
    with pytest.raises(ValueError, match="unknown model"):
        build_pipeline("svm")


def test_text_col_and_transform_hooks():
    train = fake_split()
    seen = []

    def lower_and_log(s):
        seen.append(s)
        return s.lower()

    res = run_cv(train, text_col="text_base", transform=lower_and_log)
    assert res["macro_f1"] == pytest.approx(run_cv(train)["macro_f1"])
    assert seen and all(s.isupper() for s in seen)
    assert "text_base" in res["desc"] and "lower_and_log" in res["desc"]
    with pytest.raises(ValueError, match="text column"):
        run_cv(train, text_col="body")


def test_extra_features_are_stacked_next_to_tfidf():
    train = fake_split(400)
    # Đặc trưng ngoài mạnh hơn văn bản: cờ "nhãn thật là seeding" giấu trong một cột không phải nhãn.
    train["flag"] = (train["label"] == "seeding").astype(float) * 10
    strong = FunctionTransformer(lambda df: df[["flag"]].to_numpy())
    assert run_cv(train)["f1_seeding"] < 0.95
    assert run_cv(train, extra=strong)["f1_seeding"] == 1.0
    assert "extra=FunctionTransformer" in describe(extra=strong)


def test_extra_never_sees_label_columns():
    train = fake_split().assign(explanation="x", title_aspect="POSITIVE")
    seen = []
    spy = FunctionTransformer(lambda df: seen.append(set(df.columns)) or np.zeros((len(df), 1)))
    run_cv(train, extra=spy)
    run_val(train, fake_split(50, seed=1, with_fold=False), extra=spy, n=20)
    assert seen and all(not ({"label", "explanation", "title_aspect"} & cols) for cols in seen)
    assert all("text" in cols for cols in seen)


def test_val_fits_on_full_train_and_accepts_other_val():
    train, val = fake_split(), fake_split(120, seed=1, with_fold=False)
    log = []
    res = run_val(train, val, extra=FitSpy(log), n=200)
    assert log == [set(train["recruitment_id"])]
    rep = res["report"]
    assert rep["n_samples"] == len(val) and rep["ci_low"] < rep["macro_f1"] < rep["ci_high"]
    other = fake_split(60, seed=2, with_fold=False)
    assert run_val(train, other, n=50)["report"]["n_samples"] == 60


def test_log_result_rows(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text(HEADER + "\n", encoding="utf-8")
    train, val = fake_split(), fake_split(120, seed=1, with_fold=False)
    log_result(run_cv(train), nguoi="Hiệp", ma="B8", path=path)
    log_result(run_val(train, val, "majority", n=100), nguoi="Hiệp", ma="B8", ghi_chu="thử", path=path)
    out = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(out["che_do"]) == ["cv", "val"] and set(out["phien_ban_du_lieu"]) == {"v2"}
    assert out.loc[0, "ktc95"] == "" and out.loc[0, "ghi_chu"].startswith("std ")
    assert out.loc[0, "f1_seeding"] != ""
    assert out.loc[1, "ktc95"] != "" and out.loc[1, "mo_ta"] == "Dummy most_frequent"
    assert out.loc[1, "ghi_chu"] == "thử"


@pytest.fixture
def splits_dir(tmp_path):
    def frame(split, df):
        return df.assign(split=split, cluster_id=np.arange(len(df)), cluster_size=1, max_sim_train=0.0)
    train, val = fake_split(), fake_split(120, seed=1, with_fold=False)
    test = fake_split(10, seed=3, with_fold=False)
    write_splits({"train": frame("train", train), "val": frame("val", val),
                  "test": frame("test", test), "removed": frame("val", test.iloc[:0])}, tmp_path / "v2")
    return tmp_path / "v2"


def test_cli_both_modes_write_one_row_per_model(splits_dir, tmp_path, capsys):
    results = tmp_path / "results.csv"
    results.write_text(HEADER + "\n", encoding="utf-8")
    common = ["--splits-dir", str(splits_dir), "--results", str(results), "--nguoi", "Hiệp", "--ma", "B8"]
    main(["--mode", "cv", *common])
    main(["--mode", "val", "--models", "lr", "--n", "100", *common])
    out = pd.read_csv(results, dtype=str, keep_default_na=False)
    assert list(out["che_do"]) == ["cv", "cv", "cv", "val"]
    assert out["mo_ta"].str.startswith("TF-IDF").sum() == 2
    printed = capsys.readouterr().out
    assert "Macro F1" in printed and "+/-" in printed and "95% CI" in printed
    assert printed.isascii()


def test_log_result_passes_delta_f1_p0(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text(HEADER + "\n", encoding="utf-8")
    train, val = fake_split(), fake_split(120, seed=1, with_fold=False)
    log_result(run_cv(train, "majority"), nguoi="Hiệp", ma="B8", delta_f1_p0="+0.0123", path=path)
    log_result(run_val(train, val, "majority", n=50), nguoi="Hiệp", ma="B8", delta_f1_p0="-0.0050", path=path)
    log_result(run_cv(train, "majority"), nguoi="Hiệp", ma="B8", path=path)
    out = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(out["delta_f1_p0"]) == ["+0.0123", "-0.0050", ""]


def test_cli_rejects_no_log_in_val_mode(splits_dir, tmp_path, capsys):
    results = tmp_path / "results.csv"
    results.write_text(HEADER + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["--mode", "val", "--no-log", "--models", "majority", "--splits-dir", str(splits_dir),
              "--results", str(results), "--nguoi", "Hiệp", "--ma", "B8"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "--no-log is only allowed with --mode cv" in captured.err
    assert "Macro F1" not in captured.out                             # không in điểm val nào
    assert results.read_text(encoding="utf-8") == HEADER + "\n"


def test_cli_requires_metadata_unless_no_log(splits_dir, tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--mode", "cv", "--splits-dir", str(splits_dir)])
    results = tmp_path / "untouched.csv"
    main(["--mode", "cv", "--models", "majority", "--no-log", "--splits-dir", str(splits_dir),
          "--results", str(results)])
    assert not results.exists()
