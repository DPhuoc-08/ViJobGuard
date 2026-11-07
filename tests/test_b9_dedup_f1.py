import numpy as np
import pandas as pd
import pytest

from src.data.split import load_data, write_splits
from src.eval.evaluate import macro_f1
from src.models.b9_dedup_f1 import (
    LR_PARAMS,
    TFIDF_PARAMS,
    kept_mask,
    main,
    measure,
    original_val,
    paired_delta,
)
from src.models.run_baseline import run_val
from tests.test_evaluate import HEADER
from tests.test_run_baseline import CUES, fake_split

SIMS = [0.75, 0.85, 0.92, 0.97]          # độ giống với train của các tin val bị loại


def fake_data(n_removed=40):
    """train/val như test_run_baseline; tin val bị loại là bản sao của tin train (mô hình "nhớ" được)."""
    train, val = fake_split(), fake_split(120, seed=1, with_fold=False)
    test = fake_split(10, seed=3, with_fold=False)

    def frame(split, df, sim=0.0, reason=None):
        df = df.assign(split=split, cluster_id=np.arange(len(df)), cluster_size=1, max_sim_train=sim)
        return df if reason is None else df.assign(drop_reason=reason)

    # bản sao của các tin train có cụm từ khớp nhãn: mô hình đã học đúng những tin này
    clear = train[[t.startswith(CUES[lab]) for t, lab in zip(train["text"], train["label"])]]
    copies = clear.iloc[:n_removed].assign(recruitment_id=[f"dup-{i}" for i in range(n_removed)], fold=-1)
    gone_val = frame("val", copies, np.resize(SIMS, n_removed), "train_neighbor")
    gone_val.loc[0, "max_sim_train"] = 0.3       # trùng hash với tin train: loại ở mọi ngưỡng
    gone_test = frame("test", test.iloc[:3], 0.9, "train_neighbor")
    removed = pd.concat([gone_val, gone_test], ignore_index=True)
    return {"train": frame("train", train), "val": frame("val", val), "test": frame("test", test),
            "removed": removed}


@pytest.fixture
def splits_dir(tmp_path):
    write_splits(fake_data(), tmp_path / "v2")
    return tmp_path / "v2"


def test_original_val_adds_only_removed_val_rows_and_masks_follow_thresholds(splits_dir):
    val, removed = load_data("val", splits_dir=splits_dir), load_data("removed", splits_dir=splits_dir)
    full = original_val(val, removed)
    assert len(full) == len(val) + 40                                   # 3 tin test bị loại không được thêm
    assert (full["split"] == "val").all() and (full["drop_reason"].iloc[: len(val)] == "").all()
    assert kept_mask(full, 0.7).sum() == len(val)
    sims = full["max_sim_train"].iloc[len(val):]
    for t, back in ((0.8, 0.75), (0.9, 0.85), (0.95, 0.92)):
        expected = len(val) + int((sims[1:] <= back).sum())           # dòng hash (sim 0.3) không quay lại
        assert kept_mask(full, t).sum() == expected, t
    with pytest.raises(ValueError, match="below the frozen threshold"):
        kept_mask(full, 0.5)
    with pytest.raises(ValueError, match="both val.csv and removed.csv"):
        original_val(val, removed.assign(recruitment_id=val["recruitment_id"].iloc[0]))
    with pytest.raises(ValueError, match="no val rows"):
        original_val(val, removed[removed["split"] == "test"])


def test_after_equals_a_plain_val_run_and_copies_of_train_score_higher(splits_dir):
    train, val, removed = (load_data(s, splits_dir=splits_dir) for s in ("train", "val", "removed"))
    out = measure(train, val, removed, n=200)
    plain = run_val(train, val, "lr", n=200, tfidf_params=TFIDF_PARAMS, lr_params=LR_PARAMS)["report"]
    after = out["reports"]["after"]
    # cùng mô hình, cùng val.csv → giống hệt một lần run_val trên val.csv (B8), kể cả KTC
    for key in ("macro_f1", "ci_low", "ci_high", "f1_clean", "f1_warning", "f1_seeding"):
        assert after[key] == pytest.approx(plain[key]), key
    reps = out["reports"]
    assert (reps["before"]["n_samples"], reps["after"]["n_samples"], reps["removed"]["n_samples"]) == (160, 120, 40)
    assert reps["removed"]["macro_f1"] > reps["after"]["macro_f1"]      # mô hình "nhớ" tin train
    assert out["delta"]["delta"] == pytest.approx(reps["before"]["macro_f1"] - reps["after"]["macro_f1"])
    assert out["delta"]["delta"] > 0
    th = out["thresholds"]
    assert list(th["n_val"]) == [160, 120, *(int(kept_mask(out["full"], t).sum()) for t in (0.8, 0.9, 0.95))]
    assert th.loc[1, "macro_f1"] == pytest.approx(after["macro_f1"])


def test_paired_delta_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.choice(["clean", "warning", "seeding"], 300)
    pred = np.where(rng.random(300) < 0.7, y, rng.choice(["clean", "warning", "seeding"], 300))
    kept = np.arange(300) >= 50
    pred[:50] = y[:50]                                                   # phần bị loại đoán đúng hết
    d = paired_delta(y, pred, kept, n=300)
    assert d["delta"] == pytest.approx(macro_f1(y, pred) - macro_f1(y[kept], pred[kept]))
    assert d["ci_low"] <= d["delta"] <= d["ci_high"] and d["ci_low"] > 0


def test_cli_writes_two_rows_and_markdown_then_refuses_a_second_run(splits_dir, tmp_path, capsys):
    results = tmp_path / "results.csv"
    results.write_text(HEADER + "\n", encoding="utf-8")
    common = ["--splits-dir", str(splits_dir), "--results", str(results), "--figures-dir", str(tmp_path),
              "--n", "100", "--nguoi", "Hiệp"]
    with pytest.raises(SystemExit):
        main(common)                                                     # thiếu giả thuyết
    assert pd.read_csv(results).empty

    main([*common, "--gia-thuyet", "F1 trước cao hơn sau"])
    out = pd.read_csv(results, dtype=str, keep_default_na=False)
    assert list(out["ma"]) == ["B9", "B9"] and list(out["che_do"]) == ["val", "val"]
    assert out["mo_ta"].str.endswith(("(160 posts)", "(120 posts)")).all()
    assert out["mo_ta"].iloc[0].endswith("before dedup (160 posts)")
    assert "removed posts only (n=40)" in out["ghi_chu"].iloc[0] and out["ktc95"].ne("").all()
    md = (tmp_path / "B9_dedup_f1.md").read_text(encoding="utf-8")
    assert "| Removed posts only | 40 |" in md and "| >= 0.95 |" in md and "## Nhận xét" in md
    assert "no B8 val row" in md
    assert "Wrote 2 rows" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        main([*common, "--gia-thuyet", "lần hai"])
    assert len(pd.read_csv(results)) == 2
