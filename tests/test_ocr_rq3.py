"""Tests for B21 / RQ3 (#129) on self-created per-image points and prediction tables."""
import numpy as np
import pandas as pd
import pytest

from src.ocr.rq3 import (flip_table, flips_for_model, load_points, main, needs_review, read_image_preds,
                         select_threshold, split_groups, threshold_table)


def write_preds(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["image_id", "p_clean", "p_warning", "p_seeding"]).to_csv(path, index=False)


def sample_points() -> pd.DataFrame:
    return pd.DataFrame([
        dict(image_id="r1", image_type="real", group="g1", mean_conf=0.95, cer=0.05),
        dict(image_id="r2", image_type="real", group="g1", mean_conf=0.90, cer=0.08),
        dict(image_id="r3", image_type="real", group="g2", mean_conf=0.60, cer=0.20),
        dict(image_id="r4", image_type="real", group="g3", mean_conf=np.nan, cer=0.40),
        dict(image_id="r5", image_type="real", group="g4", mean_conf=0.85, cer=0.12),
        dict(image_id="r6", image_type="real", group="g5", mean_conf=0.50, cer=0.35),
        dict(image_id="s1", image_type="synthetic_clean", group="s1", mean_conf=0.99, cer=0.01),
    ])


def test_read_image_preds_validates_columns_and_probabilities(tmp_path):
    good = tmp_path / "good.csv"
    write_preds(good, [("r1", "0.800000", "0.100000", "0.100000"),
                       ("r2", "0.100000", "0.450000", "0.450000")])
    series = read_image_preds(good)
    assert series["r1"] == "clean"
    assert series["r2"] == "warning"  # tie resolves to earlier label in LABELS

    bad_sum = tmp_path / "bad_sum.csv"
    write_preds(bad_sum, [("r1", "0.5", "0.2", "0.1")])
    with pytest.raises(ValueError, match="sum to 1"):
        read_image_preds(bad_sum)


def test_load_points_keeps_only_unique_real_images(tmp_path):
    path = tmp_path / "points.csv"
    sample_points().to_csv(path, index=False)
    pts = load_points(path)
    assert list(pts["image_id"]) == ["r1", "r2", "r3", "r4", "r5", "r6"]

    dup = pd.concat([sample_points(), sample_points().iloc[[0]]], ignore_index=True)
    dup.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicated image_id"):
        load_points(path)


def test_flips_and_flip_table_by_cer_bins(tmp_path):
    pts = sample_points().query("image_type == 'real'").reset_index(drop=True)[["image_id", "group", "mean_conf", "cer"]]
    mdir = tmp_path / "b8_lr"
    write_preds(mdir / "reference.csv", [
        ("r1", 0.8, 0.1, 0.1), ("r2", 0.8, 0.1, 0.1), ("r3", 0.8, 0.1, 0.1),
        ("r4", 0.8, 0.1, 0.1), ("r5", 0.8, 0.1, 0.1), ("r6", 0.8, 0.1, 0.1),
    ])
    write_preds(mdir / "ocr.csv", [
        ("r1", 0.8, 0.1, 0.1), ("r2", 0.8, 0.1, 0.1), ("r3", 0.1, 0.8, 0.1),
        ("r4", 0.1, 0.1, 0.8), ("r5", 0.8, 0.1, 0.1), ("r6", 0.1, 0.8, 0.1),
    ])
    flips = flips_for_model(pts, mdir)
    assert list(flips) == [False, False, True, True, False, True]
    table = flip_table(pts, {"b8_lr": flips}, [0.1, 0.25])
    row = table.loc["`b8_lr`"]
    assert row["images"] == 6 and row["flips"] == 3
    assert row["CER < 10%"] == "0/2 (0.0%)"
    assert row["10% ≤ CER < 25%"] == "1/2 (50.0%)"
    assert row["CER ≥ 25%"] == "2/2 (100.0%)"


def test_split_groups_keeps_same_source_group_together():
    groups = pd.Series(["g1", "g1", "g2", "g2", "g3", "g4"])
    mask = split_groups(groups, 0.5, seed=42)
    assert mask.iloc[0] == mask.iloc[1]
    assert mask.iloc[2] == mask.iloc[3]
    assert 0 < mask.sum() < len(groups)


def test_select_threshold_always_reviews_missing_confidence_and_minimizes_tau():
    conf = pd.Series([np.nan, 0.55, 0.70, 0.92])
    flip = pd.Series([True, True, False, False])
    # Missing confidence is already sent to review (1/2 flips = 50% recall at tau=0).
    assert select_threshold(conf, flip, 0.5) == 0.0
    # To catch both flips (100% recall), tau must exceed 0.55 but not reach 0.70.
    tau = select_threshold(conf, flip, 1.0)
    assert 0.55 < tau < 0.70
    assert list(needs_review(conf, tau)) == [True, True, False, False]


def test_cli_writes_b21_report(tmp_path):
    points_path = tmp_path / "points.csv"
    sample_points().to_csv(points_path, index=False)
    preds_dir = tmp_path / "preds"
    for model in ("b8_lr", "svm"):
        write_preds(preds_dir / model / "reference.csv", [
            ("r1", 0.8, 0.1, 0.1), ("r2", 0.8, 0.1, 0.1), ("r3", 0.8, 0.1, 0.1),
            ("r4", 0.8, 0.1, 0.1), ("r5", 0.8, 0.1, 0.1), ("r6", 0.8, 0.1, 0.1),
        ])
        write_preds(preds_dir / model / "ocr.csv", [
            ("r1", 0.8, 0.1, 0.1), ("r2", 0.8, 0.1, 0.1), ("r3", 0.1, 0.8, 0.1),
            ("r4", 0.1, 0.1, 0.8), ("r5", 0.8, 0.1, 0.1), ("r6", 0.1, 0.8, 0.1),
        ])
    figures = tmp_path / "figures"
    assert main([
        "--points", str(points_path),
        "--preds-dir", str(preds_dir),
        "--models", "b8_lr", "svm",
        "--target-recall", "0.5",
        "--figures-dir", str(figures),
    ]) == 0
    report = (figures / "B21_ocr_flip.md").read_text(encoding="utf-8")
    assert "# B21: OCR-induced prediction flips" in report
    assert "`b8_lr`" in report and "`svm`" in report
    assert "selection" in report and "evaluation" in report
