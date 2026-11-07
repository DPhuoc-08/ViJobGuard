import pandas as pd
import pytest

from src.data.load import LABELS
from src.models.b8_baseline import (
    GRID,
    confusion_notes,
    grid_cv,
    main,
    pick_best,
    split_params,
)
from src.models.run_baseline import build_pipeline, describe, run_cv
from tests.test_evaluate import HEADER
from tests.test_run_baseline import fake_split, splits_dir  # noqa: F401  (splits_dir là fixture)


def test_grid_is_the_12_configs_of_issue_20():
    assert len(GRID) == 12 and len({tuple(sorted(c.items(), key=str)) for c in GRID}) == 12
    assert {c["ngram_range"] for c in GRID} == {(1, 1), (1, 2)}
    assert {c["C"] for c in GRID} == {0.1, 1.0, 10.0}
    assert {c["class_weight"] for c in GRID} == {None, "balanced"}


def test_pipeline_params_override_defaults_and_reject_typos():
    pipe = build_pipeline(tfidf_params={"ngram_range": (1, 1)}, lr_params={"C": 10, "class_weight": "balanced"})
    tfidf = pipe.named_steps["features"].transformer_list[0][1].named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    assert tfidf.ngram_range == (1, 1) and tfidf.min_df == 2 and tfidf.sublinear_tf
    assert clf.C == 10 and clf.class_weight == "balanced" and clf.max_iter == 2000
    with pytest.raises(ValueError, match="unknown lr params"):
        build_pipeline(lr_params={"c": 1})
    assert describe() == "TF-IDF syllable 1-2gram + LR (text)"            # mặc định không đổi (#16)
    assert describe(tfidf_params={"ngram_range": (1, 1)}, lr_params={"C": 0.1, "class_weight": "balanced"}) \
        == "TF-IDF syllable 1-1gram + LR C=0.1 class_weight=balanced (text)"


def test_grid_cv_matches_run_cv_and_picks_highest_mean():
    train = fake_split()
    grid = [GRID[0], GRID[-1]]
    table, results = grid_cv(train, grid)
    assert list(table["config"]) == [0, 1]
    for cfg, row, res in zip(grid, table.itertuples(), results):
        again = run_cv(train, **split_params(cfg))
        assert row.macro_f1 == pytest.approx(again["macro_f1"]) and res["fold_scores"] == again["fold_scores"]
    tie = pd.DataFrame({"macro_f1": [0.5, 0.7, 0.7], "std": [0.01] * 3})
    assert pick_best(tie) == 1                                               # bằng nhau → cấu hình đứng trước


def test_confusion_notes_sorted_by_row_share():
    cm = pd.DataFrame([[8, 1, 1], [5, 4, 1], [1, 6, 3]], index=list(LABELS), columns=list(LABELS))
    notes = confusion_notes(cm)
    assert len(notes) == 6
    assert notes[0] == "true seeding predicted as warning: 6 of 10 (60.0%)"
    assert notes[1] == "true warning predicted as clean: 5 of 10 (50.0%)"


@pytest.fixture
def results_csv(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text(HEADER + "\n", encoding="utf-8")
    return path


def test_full_run_logs_grid_and_val_once(splits_dir, results_csv, tmp_path, capsys):  # noqa: F811
    figs = tmp_path / "figs"
    args = ["--splits-dir", str(splits_dir), "--results", str(results_csv), "--figures-dir", str(figs),
            "--n", "50", "--nguoi", "Hiệp", "--gia-thuyet", "balanced giúp seeding"]
    out = main(args)
    rows = pd.read_csv(results_csv, dtype=str, keep_default_na=False)
    assert (rows["ma"] == "B8").all()
    assert list(rows["che_do"]) == ["cv"] * 12 + ["val"] * 3
    assert rows["ghi_chu"].str.contains("selected").sum() == 1
    val = rows[rows["che_do"] == "val"]
    assert list(val["mo_ta"].str[:5]) == ["Dummy", "Dummy", "TF-ID"] and (val["ktc95"] != "").all()
    assert val["gia_thuyet"].iloc[-1] == "balanced giúp seeding"
    md = (figs / "B8_baseline.md").read_text(encoding="utf-8")
    assert md.count("**(best)**") == 1 and "Majority class" in md and "Stratified random" in md
    assert "B8_confusion.png" in md and (figs / "B8_confusion.png").stat().st_size > 0
    assert out["confusion"].to_numpy().sum() == 120
    assert capsys.readouterr().out.isascii()

    before = results_csv.read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as exc:                                   # val chỉ chạy một lần
        main(args)
    assert exc.value.code == 2 and "Val is run once" in capsys.readouterr().err
    assert results_csv.read_text(encoding="utf-8") == before


def test_cv_only_never_reads_val_or_writes(splits_dir, tmp_path, capsys):  # noqa: F811
    (splits_dir / "val.csv").unlink()                                        # đọc val thì sẽ lỗi
    results, figs = tmp_path / "untouched.csv", tmp_path / "figs"
    out = main(["--cv-only", "--splits-dir", str(splits_dir), "--results", str(results),
                "--figures-dir", str(figs)])
    assert len(out["grid"]) == 12 and not results.exists() and not figs.exists()
    assert "val not read" in capsys.readouterr().out


@pytest.mark.parametrize("given", [["--gia-thuyet", "x"], ["--nguoi", "Hiệp"], ["--nguoi", "Hiệp", "--gia-thuyet", " "]])
def test_real_run_requires_nguoi_and_hypothesis_before_reading_val(splits_dir, results_csv, given, capsys):  # noqa: F811
    (splits_dir / "val.csv").unlink()                                        # đọc val thì lỗi khác, không phải SystemExit
    with pytest.raises(SystemExit) as exc:
        main(["--splits-dir", str(splits_dir), "--results", str(results_csv), *given])
    assert exc.value.code == 2
    assert "is required" in capsys.readouterr().err
    assert results_csv.read_text(encoding="utf-8") == HEADER + "\n"


def test_failed_save_writes_no_rows_and_can_run_again(splits_dir, results_csv, tmp_path, monkeypatch):  # noqa: F811
    figs = tmp_path / "figs"
    args = ["--splits-dir", str(splits_dir), "--results", str(results_csv), "--figures-dir", str(figs),
            "--n", "50", "--nguoi", "Hiệp", "--gia-thuyet", "x"]

    def disk_full(*_, **__):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr("src.viz.style.save_fig", disk_full)
        with pytest.raises(OSError, match="disk full"):
            main(args)
    assert results_csv.read_text(encoding="utf-8") == HEADER + "\n"          # chốt chặn val chưa bị kích hoạt
    main(args)
    rows = pd.read_csv(results_csv, dtype=str, keep_default_na=False)
    assert (rows["che_do"] == "val").sum() == 3
    assert (figs / "B8_baseline.md").exists() and (figs / "B8_confusion.png").exists()


def test_markdown_states_actual_run_settings(splits_dir, results_csv, tmp_path):  # noqa: F811
    figs = tmp_path / "figs"
    main(["--splits-dir", str(splits_dir), "--results", str(results_csv), "--figures-dir", str(figs), "--n", "50",
          "--seed", "7", "--text-col", "text_base", "--nguoi", "Hiệp", "--gia-thuyet", "x"])
    md = (figs / "B8_baseline.md").read_text(encoding="utf-8")
    assert "(50 resamples, seed 7)" in md and "Text column `text_base`" in md
    assert "1000 resamples" not in md
