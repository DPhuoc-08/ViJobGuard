import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

from src.data.load import LABELS
from src.eval.preds import read_preds, write_preds
from src.models.b8_baseline import GRID
from src.eval.evaluate import macro_f1
from src.models.svm import (MA, MODEL_ID, argmax_labels, build_svm, describe, formats_cv, formats_from_preds, grid_cv,
                            main, oof_cv, replace_formats_section)
from tests.test_evaluate import HEADER
from tests.test_run_baseline import fake_split, splits_dir  # noqa: F401  (splits_dir là fixture)


def split_with_fields(**kw):
    df = fake_split(**kw)
    return df.assign(title=df["text"].str.split().str[:2].str.join(" "), body=df["text"])


def test_pipeline_is_calibrated_linear_svc_with_cfg_params():
    cfg = dict(ngram_range=(1, 1), C=10.0, class_weight="balanced")
    pipe = build_svm(cfg)
    clf = pipe.named_steps["clf"]
    assert isinstance(clf, CalibratedClassifierCV) and clf.method == "sigmoid" and clf.cv == 3
    assert isinstance(clf.estimator, LinearSVC) and clf.estimator.C == 10 and clf.estimator.class_weight == "balanced"
    assert pipe.named_steps["tfidf"].ngram_range == (1, 1) and pipe.named_steps["tfidf"].min_df == 2
    assert describe(cfg) == "TF-IDF syllable 1-1gram + LinearSVC C=10 class_weight=balanced, sigmoid calibration cv=3 (text)"


def test_argmax_labels_follow_label_order_and_ties_go_first():
    proba = np.array([[0.2, 0.5, 0.3], [0.4, 0.4, 0.2]])                  # cột theo classes_ chữ cái
    got = argmax_labels(proba, ["clean", "seeding", "warning"])
    assert list(got) == ["seeding", "clean"]                              # hòa → nhãn đứng trước trong LABELS


def test_oof_cv_formats_do_not_change_structured_and_are_valid_probabilities():
    train = split_with_fields()
    cfg = GRID[0]
    plain = oof_cv(train, cfg)
    both = oof_cv(train, cfg, formats=("page", "post"))
    assert set(both["proba"]) == {"structured", "page", "post"}
    np.testing.assert_allclose(both["proba"]["structured"], plain["proba"]["structured"])
    for p in both["proba"].values():
        assert p.shape == (len(train), 3) and np.allclose(p.sum(axis=1), 1) and (p >= 0).all()
    assert both["fold_scores"] == plain["fold_scores"] and len(both["fold_scores"]) == 5
    assert not np.allclose(both["proba"]["post"], both["proba"]["structured"])   # dạng khác → xác suất khác


def test_grid_cv_covers_grid_and_rejects_unfolded_train():
    train = split_with_fields()
    table, results = grid_cv(train, [GRID[0], GRID[-1]])
    assert list(table["config"]) == [0, 1] and len(results) == 2
    with pytest.raises(ValueError, match="fold -1"):
        oof_cv(train.assign(fold=-1), GRID[0])


@pytest.fixture
def run(splits_dir, tmp_path):  # noqa: F811
    results = tmp_path / "results.csv"
    results.write_text(HEADER + "\n", encoding="utf-8")
    preds = tmp_path / "preds"
    val = pd.read_csv(splits_dir / "val.csv", dtype={"recruitment_id": str})
    rng = np.random.default_rng(0)
    write_preds("b8_lr", "val", val["recruitment_id"], rng.dirichlet([1, 1, 1], len(val)), classes=LABELS, preds_dir=preds)
    args = ["--splits-dir", str(splits_dir), "--results", str(results), "--preds-dir", str(preds),
            "--figures-dir", str(tmp_path / "figs"), "--n", "50", "--nguoi", "Hiệp", "--gia-thuyet", "SVM gần LR"]
    return args, results, preds, tmp_path / "figs"


def test_full_run_writes_valid_preds_rows_and_blocks_second_val(run, splits_dir, capsys):  # noqa: F811
    args, results, preds, figs = run
    main(args)
    rows = pd.read_csv(results, dtype=str, keep_default_na=False)
    assert (rows["ma"] == MA).all() and list(rows["che_do"]) == ["cv"] * 12 + ["val"]
    assert rows["ghi_chu"].str.contains("selected").sum() == 1 and rows["ktc95"].iloc[-1] != ""
    train = pd.read_csv(splits_dir / "train.csv", dtype={"recruitment_id": str})
    val = pd.read_csv(splits_dir / "val.csv", dtype={"recruitment_id": str})
    folds = train.set_index("recruitment_id")["fold"]
    for kind in ("oof", "oof_page", "oof_post"):
        assert len(read_preds(MODEL_ID, kind, train["recruitment_id"], folds, preds)) == len(train)
    assert len(read_preds(MODEL_ID, "val", val["recruitment_id"], preds_dir=preds)) == len(val)
    assert not (preds / MODEL_ID / "val_page.csv").exists() and not (preds / MODEL_ID / "test.csv").exists()
    md = (figs / "M1_svm.md").read_text(encoding="utf-8")
    assert md.count("**(selected)**") == 1 and "Difference SVM" in md and "## 4. Input formats" in md
    assert capsys.readouterr().out.isascii()

    before = results.read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2 and "Val is run once" in capsys.readouterr().err
    assert results.read_text(encoding="utf-8") == before


def test_cv_only_never_reads_val_or_writes(splits_dir, tmp_path, capsys):  # noqa: F811
    (splits_dir / "val.csv").unlink()
    out = main(["--cv-only", "--splits-dir", str(splits_dir), "--results", str(tmp_path / "r.csv"),
                "--preds-dir", str(tmp_path / "p")])
    assert len(out["grid"]) == 12 and not (tmp_path / "r.csv").exists() and not (tmp_path / "p").exists()
    assert "val not read" in capsys.readouterr().out


def test_formats_section_is_mean_over_folds_not_pooled(run, splits_dir):  # noqa: F811
    args, results, preds, figs = run
    main(args)
    train = pd.read_csv(splits_dir / "train.csv", dtype={"recruitment_id": str})
    table = formats_from_preds(train, preds).set_index("input_format")
    from src.eval.compare import aligned_labels
    y, fold = train["label"].to_numpy(), train["fold"].to_numpy()
    for kind, name in (("oof", "structured"), ("oof_page", "page"), ("oof_post", "post")):
        pred = aligned_labels(MODEL_ID, kind, train, preds)
        per_fold = [macro_f1(y[fold == f], pred[fold == f]) for f in sorted(set(fold))]
        assert table.loc[name, "macro_f1"] == pytest.approx(np.mean(per_fold))
        assert table.loc[name, "std"] == pytest.approx(np.std(per_fold, ddof=1))
    md = (figs / "M1_svm.md").read_text(encoding="utf-8")
    assert "mean ± sd over the 5 folds" in md and "folds worse" in md and "not the mean over folds" not in md


def test_formats_only_rewrites_section_4_without_val_or_results(run, splits_dir, capsys):  # noqa: F811
    args, results, preds, figs = run
    main(args)
    md_path = figs / "M1_svm.md"
    md = md_path.read_text(encoding="utf-8")
    marker = "## Nhận xét"
    md_path.write_text(md.replace(marker, marker + "\n\nGHI CHU GIU LAI"), encoding="utf-8")
    before = results.read_text(encoding="utf-8")
    (splits_dir / "val.csv").unlink()                                  # chỉ đọc oof: val không được đụng tới
    main(["--formats-only", "--splits-dir", str(splits_dir), "--preds-dir", str(preds), "--figures-dir", str(figs)])
    new = md_path.read_text(encoding="utf-8")
    assert "GHI CHU GIU LAI" in new and new.count("## 4. Input formats") == 1 and "folds worse" in new
    assert results.read_text(encoding="utf-8") == before and "val not read" in capsys.readouterr().out
