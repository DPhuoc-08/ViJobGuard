"""Tests for B21 / RQ3 (#129) on self-created per-image points and prediction tables."""
import numpy as np
import pandas as pd
import pytest

from src.ocr.rq3 import (evaluation_threshold_table, flip_table, flips_for_model, group_bootstrap_recall,
                         load_points, main, needs_review, prepare_free_texts, read_image_preds,
                         select_threshold, select_thresholds_only, split_groups, write_image_preds)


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


def test_prepare_free_texts_and_write_image_preds(tmp_path):
    cleaned = prepare_free_texts(["<b>Tuyển GẤP</b> nhân viên 🔥\n\n  lương 10 TRIỆU"])
    assert cleaned == ["tuyển gấp nhân viên\nlương 10 triệu"]
    assert "(trống)" not in cleaned[0]

    out = write_image_preds(
        tmp_path / "b8_lr" / "ocr.csv",
        ["r1", "r2"],
        np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]]),
        classes=["seeding", "warning", "clean"],
    )
    labels = read_image_preds(out)
    assert labels["r1"] == "clean" and labels["r2"] == "seeding"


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


def test_select_only_never_reads_evaluation_split_rows(tmp_path):
    pts = sample_points().query("image_type == 'real'").reset_index(drop=True)[["image_id", "group", "mean_conf", "cer"]]
    sel_mask = split_groups(pts["group"], 0.5, seed=42)
    sel_ids = set(pts.loc[sel_mask, "image_id"])
    eval_ids = set(pts.loc[~sel_mask, "image_id"])
    assert sel_ids and eval_ids

    preds_dir = tmp_path / "preds"
    # Deliberately put invalid probabilities on every evaluation-split row; --select-only must ignore them completely.
    ref_rows = [(iid, 0.8, 0.1, 0.1) if iid in sel_ids else (iid, "INVALID", "999", "-5") for iid in pts["image_id"]]
    ocr_rows = [
        (iid, 0.1, 0.8, 0.1) if iid in sel_ids and iid in {"r3", "r4", "r6"}
        else ((iid, 0.8, 0.1, 0.1) if iid in sel_ids else (iid, "BROKEN", "NA", "NA"))
        for iid in pts["image_id"]
    ]
    write_preds(preds_dir / "b8_lr" / "reference.csv", ref_rows)
    write_preds(preds_dir / "b8_lr" / "ocr.csv", ocr_rows)

    taus, summary = select_thresholds_only(pts, preds_dir, ["b8_lr"], target_recall=0.5,
                                           selection_fraction=0.5, seed=42)
    assert "b8_lr" in taus and summary.loc["`b8_lr`", "images"] == int(sel_mask.sum())

    # Evaluation-split rows must still fail when full evaluation is attempted.
    with pytest.raises(ValueError, match="probabilities must be numbers"):
        flips_for_model(pts, preds_dir / "b8_lr", subset=False)


def test_group_bootstrap_recall_bounds():
    review = pd.Series([True, True, False, True])
    flip = pd.Series([True, False, True, True])
    groups = pd.Series(["g1", "g2", "g3", "g4"])
    low, high = group_bootstrap_recall(review, flip, groups, n_resamples=200, seed=42)
    assert 0.0 <= low <= high <= 1.0

    no_flip = pd.Series([False, False, False, False])
    lo_nan, hi_nan = group_bootstrap_recall(review, no_flip, groups, n_resamples=50, seed=42)
    assert np.isnan(lo_nan) and np.isnan(hi_nan)


def test_two_step_cli_select_only_then_evaluate_with_registered_tau(tmp_path, capsys):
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

    # Step 1: --select-only prints tau and does NOT write B21_ocr_flip.md.
    assert main([
        "--points", str(points_path),
        "--preds-dir", str(preds_dir),
        "--models", "b8_lr", "svm",
        "--target-recall", "0.5",
        "--select-only",
        "--figures-dir", str(figures),
    ]) == 0
    out1 = capsys.readouterr().out
    assert "registry.csv" in out1 and not (figures / "B21_ocr_flip.md").exists()

    # Step 2: --tau evaluates once on evaluation split and writes B21_ocr_flip.md with CI and app-model note.
    assert main([
        "--points", str(points_path),
        "--preds-dir", str(preds_dir),
        "--models", "b8_lr", "svm",
        "--tau", "b8_lr=0.65", "svm=0.65",
        "--figures-dir", str(figures),
    ]) == 0
    report = (figures / "B21_ocr_flip.md").read_text(encoding="utf-8")
    assert "# B21: OCR-induced prediction flips" in report
    assert "preprocess_free_text()" in report
    assert "flips caught [95% CI]" in report
    assert "winning model selected at G2" in report
    assert "`b8_lr`" in report and "`svm`" in report

    # Combining --select-only and --tau is rejected.
    with pytest.raises(SystemExit):
        main([
            "--points", str(points_path), "--preds-dir", str(preds_dir),
            "--models", "b8_lr", "--select-only", "--target-recall", "0.5", "--tau", "b8_lr=0.65",
        ])
