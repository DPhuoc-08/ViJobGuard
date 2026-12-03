"""Tests for B21 / RQ3 (#129) on self-created per-image points and prediction tables."""
import json
import shlex

import numpy as np
import pandas as pd
import pytest

from src.ocr.rq3 import (flip_table, flips_for_model,
                         group_bootstrap_gain_over_random, group_bootstrap_recall, load_points, main,
                         needs_review, prepare_free_texts, read_image_preds, review_summary,
                         select_threshold, select_thresholds_only, split_groups, write_image_preds)


def write_preds(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["image_id", "p_clean", "p_warning", "p_seeding"]).to_csv(path, index=False)


def write_model_predictions(preds_dir, model, image_ids, flipped_ids):
    model_dir = preds_dir / model
    clean = (0.8, 0.1, 0.1)
    warning = (0.1, 0.8, 0.1)
    write_preds(model_dir / "reference.csv", [(iid, *clean) for iid in image_ids])
    write_preds(model_dir / "ocr.csv", [(iid, *(warning if iid in flipped_ids else clean)) for iid in image_ids])


def cli_inputs(tmp_path, points, *models):
    points_path = tmp_path / "points.csv"
    points.to_csv(points_path, index=False)
    preds_dir = tmp_path / "preds"
    figures = tmp_path / "figures"
    args = ["--points", str(points_path), "--preds-dir", str(preds_dir), "--models", *models,
            "--figures-dir", str(figures)]
    return args, preds_dir, figures / "B21_ocr_flip.md"


def printed_handoff(stdout):
    return shlex.split(next(line.strip() for line in stdout.splitlines() if line.startswith("  --tau ")))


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


def test_prepare_free_texts_preserves_missing_text_as_empty():
    assert prepare_free_texts([None, float("nan"), ""]) == ["", "", ""]


def test_write_image_preds_preserves_near_tied_argmax(tmp_path):
    adjacent = np.nextafter(0.5, 1.0)
    probabilities = [(0.4999998, 0.5000002, 0.0), (0.5, adjacent, 0.0)]
    out = write_image_preds(tmp_path / "ocr.csv", ["r1", "r2"], probabilities)

    assert read_image_preds(out).tolist() == ["warning", "warning"]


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


@pytest.mark.parametrize("corruption, error", [
    ("prediction duplicate", "duplicated image_id"),
    ("points duplicate", "duplicated image_id"),
    ("mean_conf", "mean_conf must contain numbers"),
    ("cer", "cer must contain numbers"),
])
def test_select_only_ignores_held_out_data_errors(tmp_path, capsys, corruption, error):
    points = sample_points().query("image_type == 'real'").reset_index(drop=True)
    selected = split_groups(points["group"], 0.5, seed=42)
    held_out = points.loc[~selected].iloc[[0]]
    image_ids = points["image_id"].tolist()
    selection_ids = set(points.loc[selected, "image_id"])
    if corruption == "points duplicate":
        points = pd.concat([points, held_out], ignore_index=True)
    elif corruption in ("mean_conf", "cer"):
        points[corruption] = points[corruption].astype(object)
        points.loc[held_out.index, corruption] = "INVALID"

    args, preds_dir, report = cli_inputs(tmp_path, points, "b8_lr")
    write_model_predictions(preds_dir, "b8_lr", image_ids, selection_ids)
    if corruption == "prediction duplicate":
        ocr_path = preds_dir / "b8_lr" / "ocr.csv"
        with ocr_path.open("a", encoding="utf-8") as file:
            file.write(f"{held_out['image_id'].iloc[0]},0.8,0.1,0.1\n")

    assert main([*args, "--select-only", "--target-recall", "0.8"]) == 0
    handoff = printed_handoff(capsys.readouterr().out)
    with pytest.raises(ValueError, match=error) as exc:
        main([*args, *handoff])
    assert "INVALID" not in str(exc.value)
    assert not report.exists()


def test_group_bootstrap_recall_bounds():
    review = pd.Series([True, True, False, True])
    flip = pd.Series([True, False, True, True])
    groups = pd.Series(["g1", "g2", "g3", "g4"])
    low, high = group_bootstrap_recall(review, flip, groups, n_resamples=200, seed=42)
    assert 0.0 <= low <= high <= 1.0

    no_flip = pd.Series([False, False, False, False])
    lo_nan, hi_nan = group_bootstrap_recall(review, no_flip, groups, n_resamples=50, seed=42)
    assert np.isnan(lo_nan) and np.isnan(hi_nan)


def test_group_bootstrap_gain_over_random_and_review_summary():
    # Positive gain: every group reviews 1 of 2 images (50%) and catches 1 of 1 flip (100%) -> +50.0 pp gain.
    conf_pos = pd.Series([0.4, 0.9, 0.4, 0.9, 0.4, 0.9, 0.4, 0.9])
    review_pos = needs_review(conf_pos, tau=0.5)
    flip_pos = pd.Series([True, False, True, False, True, False, True, False])
    groups = pd.Series(["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"])
    low_pos, high_pos = group_bootstrap_gain_over_random(review_pos, flip_pos, groups, n_resamples=200, seed=42)
    assert low_pos == pytest.approx(0.5) and high_pos == pytest.approx(0.5)
    summary_pos = review_summary(conf_pos, flip_pos, tau=0.5, groups=groups, n_resamples=200, seed=42)
    assert summary_pos["gain vs random pp [95% CI]"] == "+50.0 [+50.0, +50.0]"
    summary_no_groups = review_summary(conf_pos, flip_pos, tau=0.5, groups=None)
    assert summary_no_groups["gain vs random pp [95% CI]"] == "+50.0"

    # Zero / no-gain: g1, g3 beat random (+50 pp), g2, g4 lose to random (-50 pp) -> 0 pp point estimate, CI spans 0.
    flip_zero = pd.Series([True, False, False, True, True, False, False, True])
    low_zero, high_zero = group_bootstrap_gain_over_random(review_pos, flip_zero, groups, n_resamples=200, seed=42)
    assert low_zero < 0.0 < high_zero
    summary_zero = review_summary(conf_pos, flip_zero, tau=0.5, groups=groups, n_resamples=200, seed=42)
    assert summary_zero["gain vs random pp [95% CI]"].startswith("+0.0 [")

    # 0-flip edge case: returns (nan, nan) and "N/A" in review_summary.
    no_flip = pd.Series([False] * len(conf_pos))
    lo_nan, hi_nan = group_bootstrap_gain_over_random(review_pos, no_flip, groups, n_resamples=50, seed=42)
    assert np.isnan(lo_nan) and np.isnan(hi_nan)
    summary_na = review_summary(conf_pos, no_flip, tau=0.5, groups=groups, n_resamples=50, seed=42)
    assert summary_na["gain vs random pp [95% CI]"] == "N/A"

    # Negative gain: every flip is auto-accepted (0% caught) while 50% of images are reviewed -> -50.0 pp.
    flip_neg = pd.Series([False, True, False, True, False, True, False, True])
    summary_neg = review_summary(conf_pos, flip_neg, tau=0.5, groups=groups, n_resamples=200, seed=42)
    assert summary_neg["gain vs random pp [95% CI]"] == "-50.0 [-50.0, -50.0]"


def test_gain_over_random_paired_resampling_uneven_groups_and_formatting():
    # Paired-resampling invariant: g1 reviews 2/2 and catches 1/1 (100% - 100% = 0),
    # g2 reviews 0/2 and catches 0/1 (0% - 0% = 0). Under paired group resampling every replicate has gain == 0;
    # fixing review.mean() = 0.5 or unpaired draws would produce non-zero CI bounds.
    review_paired = pd.Series([True, True, False, False])
    flip_paired = pd.Series([True, False, True, False])
    groups_paired = pd.Series(["g1", "g1", "g2", "g2"])
    low_p, high_p = group_bootstrap_gain_over_random(review_paired, flip_paired, groups_paired,
                                                     n_resamples=300, seed=42)
    assert low_p == pytest.approx(0.0) and high_p == pytest.approx(0.0)

    # Uneven group sizes + 0-flip group: g1 has 3 items (1 reviewed, 0 flips), g2 has 1 item (1 reviewed, 1 flip caught).
    # Valid replicates always include >= 1 copy of g2; skips all-g1 replicates (0 flips) without returning nan.
    review_uneven = pd.Series([True, False, False, True])
    flip_uneven = pd.Series([False, False, False, True])
    groups_uneven = pd.Series(["g1", "g1", "g1", "g2"])
    low_u, high_u = group_bootstrap_gain_over_random(review_uneven, flip_uneven, groups_uneven,
                                                     n_resamples=300, seed=42)
    # In any valid replicate with a copies of g1 and b >= 1 copies of g2:
    # caught/flips = 1.0, reviewed/total = (a + b) / (3a + b) in [0.5, 1.0], so gain in [0.0, 0.5].
    assert 0.0 <= low_u <= high_u <= 0.5

    # Single-group deterministic point estimate.
    conf_single = pd.Series([0.2, 0.8])
    flip_single = pd.Series([True, False])
    groups_single = pd.Series(["only", "only"])
    s_single = review_summary(conf_single, flip_single, tau=0.5, groups=groups_single, n_resamples=50, seed=42)
    assert s_single["gain vs random pp [95% CI]"] == "+50.0 [+50.0, +50.0]"

    # Near-zero negative gain in (-0.05, 0.0) must format as "+0.0", never "-0.0":
    # N=150, reviewed=59 (39.3333%), flips=28, caught=11 (39.2857%) -> gain = -0.0476 pp.
    conf_near = pd.Series([0.2] * 59 + [0.8] * 91)
    flip_near = pd.Series([True] * 11 + [False] * 48 + [True] * 17 + [False] * 74)
    s_near = review_summary(conf_near, flip_near, tau=0.5, groups=None)
    assert s_near["gain vs random pp [95% CI]"] == "+0.0"

    # All-0-flip bootstrap replicates (tiny n_resamples where only the 0-flip groups are drawn) -> [N/A], never +nan.
    conf_sparse = pd.Series([0.2] * 20 + [0.8])
    flip_sparse = pd.Series([False] * 20 + [True])
    groups_sparse = pd.Series([f"g{i}" for i in range(21)])
    # With n_resamples=1 and seed=0, check that NaN CI renders [N/A] instead of +nan if encountered.
    for seed in range(20):
        lo_s, hi_s = group_bootstrap_gain_over_random(needs_review(conf_sparse, 0.5), flip_sparse,
                                                      groups_sparse, n_resamples=1, seed=seed)
        if np.isnan(lo_s):
            s_sparse = review_summary(conf_sparse, flip_sparse, tau=0.5, groups=groups_sparse,
                                      n_resamples=1, seed=seed)
            assert "nan" not in s_sparse["gain vs random pp [95% CI]"].lower()
            assert s_sparse["gain vs random pp [95% CI]"].endswith("[N/A]")
            assert s_sparse["flips caught [95% CI]"].endswith("[N/A])")
            break
    else:
        pytest.fail("Expected at least one 1-resample seed to draw 0 flips")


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
    assert "gain vs random pp [95% CI]" in report
    assert "gain vs random pp = flips caught % - review %" in report
    assert "outperforms random review" in report
    assert "winning model selected at G2" in report
    assert "`b8_lr`" in report and "`svm`" in report

    # Combining --select-only and --tau is rejected.
    with pytest.raises(SystemExit):
        main([
            "--points", str(points_path), "--preds-dir", str(preds_dir),
            "--models", "b8_lr", "--select-only", "--target-recall", "0.5", "--tau", "b8_lr=0.65",
        ])


def test_printed_tau_preserves_80_percent_caught_flips(tmp_path, capsys):
    points = pd.DataFrame({
        "image_id": [f"r{i}" for i in range(10)],
        "image_type": "real",
        "group": ["g1"] * 5 + ["g2"] * 5,
        "mean_conf": [0.55] * 4 + [0.90] + [0.55] * 4 + [0.90],
        "cer": 0.1,
    })
    args, preds_dir, report = cli_inputs(tmp_path, points, "b8_lr")
    write_model_predictions(preds_dir, "b8_lr", points["image_id"], set(points["image_id"]))

    assert main([*args, "--select-only", "--target-recall", "0.8"]) == 0
    selection = capsys.readouterr().out
    handoff = printed_handoff(selection)
    printed_tau = handoff[handoff.index("--tau") + 1].split("=", 1)[1]
    assert float(printed_tau) == np.nextafter(0.55, np.inf)
    assert f"| `b8_lr` | {printed_tau} | 5 | 5 | 4 | 80.0 | 4/5 (80.0%" in selection

    assert main([*args, *handoff]) == 0
    assert f"| `b8_lr` | {printed_tau} | 5 | 5 | 4 | 80.0 | 4/5 (80.0%" in report.read_text(encoding="utf-8")


@pytest.fixture
def saved_selection(tmp_path, capsys):
    points = sample_points()
    args, preds_dir, report = cli_inputs(tmp_path, points, "b8_lr", "svm")
    real_ids = points.loc[points["image_type"] == "real", "image_id"].tolist()
    write_model_predictions(preds_dir, "b8_lr", real_ids, {"r3", "r5"})
    write_model_predictions(preds_dir, "svm", real_ids, {"r3"})
    manifest_path = tmp_path / "selection files" / "selection.json"
    assert main([*args, "--select-only", "--target-recall", "0.8", "--seed", "0", "--select-frac", "0.8",
                 "--selection-out", str(manifest_path)]) == 0
    return args, manifest_path, report, capsys.readouterr().out


def test_manifest_evaluates_exact_held_out_groups_and_reports_zero_flip_model(saved_selection):
    args, manifest_path, report, selection = saved_selection
    tau = float(np.nextafter(0.85, np.inf))
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == {
        "seed": 0, "select_frac": 0.8, "target_recall": 0.8,
        "selection_groups": ["g1", "g3", "g4", "g5"], "eval_groups": ["g2"],
        "taus": {"b8_lr": tau, "svm": None},
    }
    assert f"| `b8_lr` | {tau!r} | 5 | 1 |" in selection
    assert "| `svm` | N/A | 5 | 0 | N/A |" in selection
    assert not report.exists()

    assert main([*args, "--selection-manifest", str(manifest_path)]) == 0
    text = report.read_text(encoding="utf-8")
    assert "| `b8_lr` | 6 | 2 |" in text
    assert "| `svm` | 6 | 1 |" in text
    assert f"| `b8_lr` | {tau!r} | 1 | 1 | 1 | 100.0 | 1/1 (100.0%" in text
    assert "| `svm` | N/A | 1 | 1 | N/A | N/A | N/A | N/A | N/A |" in text

    handoff = printed_handoff(selection)
    assert handoff == ["--tau", f"b8_lr={tau!r}", "svm=none", "--seed", "0", "--select-frac", "0.8",
                       "--selection-manifest", str(manifest_path)]
    assert main([*args, *handoff]) == 0
    assert report.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("override, error", [
    (["--seed", "42"], "--seed"),
    (["--select-frac", "0.5"], "--select-frac"),
    (["--selection-fraction", "0.5"], "--select-frac"),
    (["--tau", "b8_lr=0.85", "svm=none"], "--tau"),
])
def test_manifest_rejects_mismatched_cli_settings(saved_selection, override, error):
    args, manifest_path, report, _ = saved_selection
    with pytest.raises(ValueError, match=f"{error} does not match the selection manifest"):
        main([*args, "--selection-manifest", str(manifest_path), *override])
    assert not report.exists()


@pytest.mark.parametrize("field, wrong_group", [("selection_groups", "g2"), ("eval_groups", "g1")])
def test_manifest_rejects_mismatched_groups(saved_selection, field, wrong_group):
    args, manifest_path, report, _ = saved_selection
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field][0] = wrong_group
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=f"{field} do not match the input split"):
        main([*args, "--selection-manifest", str(manifest_path)])
    assert not report.exists()


def test_selection_out_refuses_to_overwrite_existing_file_or_symlink(saved_selection, tmp_path):
    import os

    args, manifest_path, _, _ = saved_selection
    original_bytes = manifest_path.read_bytes()
    with pytest.raises(FileExistsError, match="overwrite"):
        main([*args, "--select-only", "--target-recall", "0.8", "--seed", "0", "--select-frac", "0.8",
              "--selection-out", str(manifest_path)])
    assert manifest_path.read_bytes() == original_bytes

    dangling = tmp_path / "dangling_manifest.json"
    missing_target = tmp_path / "does_not_exist.json"
    os.symlink(missing_target, dangling)
    with pytest.raises(FileExistsError, match="overwrite"):
        main([*args, "--select-only", "--target-recall", "0.8", "--seed", "0", "--select-frac", "0.8",
              "--selection-out", str(dangling)])
    assert dangling.is_symlink() and not missing_target.exists()


def test_b21_of_order_free_bins_and_source_type_tables(tmp_path):
    from src.ocr.rq3 import (attach_order_free_errors, attach_real_source_types,
                             order_free_flip_table, source_flip_table)

    pts = pd.DataFrame([
        dict(image_id="real_001", image_type="real", group="g1", mean_conf=0.95, cer=0.45),
        dict(image_id="real_002", image_type="real", group="g2", mean_conf=0.90, cer=0.40),
        dict(image_id="real_003", image_type="real", group="g3", mean_conf=0.80, cer=0.08),
        dict(image_id="real_004", image_type="real", group="g4", mean_conf=0.60, cer=0.18),
    ])
    points_path = tmp_path / "points.csv"
    pts.to_csv(points_path, index=False)

    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    # real_001: transposed columns -> high CER in points, 0.0 order-free error
    (refs_dir / "real_001.txt").write_text("tuyen dung nhan vien kinh doanh", encoding="utf-8")
    # real_002: 2 of 25 non-space chars wrong -> 8% order-free error (5% <= order-free < 10%)
    (refs_dir / "real_002.txt").write_text("abcdefghijklmnopqrstuvwxy", encoding="utf-8")
    # real_003: exact match -> 0% order-free error (< 5%)
    (refs_dir / "real_003.txt").write_text("cong ty tnhh abc tuyen gap", encoding="utf-8")
    # real_004: 5 of 20 chars wrong -> 25% order-free error (>= 10%)
    (refs_dir / "real_004.txt").write_text("0123456789abcdefghij", encoding="utf-8")

    ocr_csv = tmp_path / "ocr_outputs.csv"
    pd.DataFrame([
        dict(image_id="real_001", pipeline="vietocr:vgg_transformer", image_type="real",
             text="kinh doanh nhan vien tuyen dung"),
        dict(image_id="real_002", pipeline="vietocr:vgg_transformer", image_type="real",
             text="abcdefghijklmnopqrstuvwxz"[:-1] + "zz"),
        dict(image_id="real_003", pipeline="vietocr:vgg_transformer", image_type="real",
             text="cong ty tnhh abc tuyen gap"),
        dict(image_id="real_004", pipeline="vietocr:vgg_transformer", image_type="real",
             text="0123456789abcdezzzzz"),
    ]).to_csv(ocr_csv, index=False)

    # Include UTF-8 BOM in real_meta.csv just like data/ocr_pairs/real/real_meta.csv.
    real_meta = tmp_path / "real_meta.csv"
    real_meta.write_text(
        "\ufeffimage_id,source_type\n"
        "real_001,recruitment_website\n"
        "real_002,recruitment_website\n"
        "real_003,facebook_post\n"
        "real_004,facebook_post\n",
        encoding="utf-8",
    )

    loaded = load_points(points_path)
    enriched = attach_real_source_types(attach_order_free_errors(loaded, ocr_csv, refs_dir), real_meta)
    assert enriched["order_free_cer"].iloc[0] == pytest.approx(0.0)
    assert 0.05 <= enriched["order_free_cer"].iloc[1] < 0.10
    assert enriched["order_free_cer"].iloc[2] == pytest.approx(0.0)
    assert enriched["order_free_cer"].iloc[3] >= 0.10

    flips = {"b8_lr": pd.Series([False, False, False, True], index=enriched.index)}
    of_tbl = order_free_flip_table(enriched, flips, [0.05, 0.10]).loc["`b8_lr`"]
    assert of_tbl["order-free < 5%"] == "0/2 (0.0%)"
    assert of_tbl["5% ≤ order-free < 10%"] == "0/1 (0.0%)"
    assert of_tbl["order-free ≥ 10%"] == "1/1 (100.0%)"

    src_tbl = source_flip_table(enriched, flips).loc["`b8_lr`"]
    assert src_tbl["recruitment_website flip % [95% CI]"].startswith("0/2 (0.0% [")
    assert src_tbl["facebook_post flip % [95% CI]"].startswith("1/2 (50.0% [")
    assert "facebook (all) flip % [95% CI]" not in src_tbl

    split_fb = enriched.copy()
    split_fb["source_type"] = [
        "recruitment_website",
        "recruitment_website",
        "public_facebook_recruitment_page",
        "public_facebook_recruitment_group",
    ]
    split_fb_tbl = source_flip_table(split_fb, flips).loc["`b8_lr`"]
    assert split_fb_tbl["public_facebook_recruitment_page flip % [95% CI]"].startswith("0/1 (0.0% [")
    assert split_fb_tbl["public_facebook_recruitment_group flip % [95% CI]"].startswith("1/1 (100.0% [")
    assert split_fb_tbl["facebook (all) flip % [95% CI]"].startswith("1/2 (50.0% [")

    preds_dir = tmp_path / "preds"
    write_model_predictions(preds_dir, "b8_lr", enriched["image_id"].tolist(), {"real_004"})
    figures = tmp_path / "figures"
    assert main([
        "--points", str(points_path),
        "--preds-dir", str(preds_dir),
        "--models", "b8_lr",
        "--tau", "b8_lr=0.7",
        "--ocr-csv", str(ocr_csv),
        "--references", str(refs_dir),
        "--real-meta", str(real_meta),
        "--figures-dir", str(figures),
    ]) == 0
    report = (figures / "B21_ocr_flip.md").read_text(encoding="utf-8")
    assert "## Supplementary analysis (B21-of): order-free character error and image source" in report
    assert "order-free < 5%" in report
    assert "recruitment_website flip % [95% CI]" in report
    assert "facebook_post flip % [95% CI]" in report
