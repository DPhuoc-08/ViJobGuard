"""H13 (OCR confidence vs CER) on self-created OCR output rows; no real image or transcript is used."""
import json
import math

import pandas as pd
import pytest

from src.ocr.confidence_cer import (correlation_table, image_points, main, mean_confidence, spearman,
                                    spearman_ci)
from tests.test_ocr_cer_table import write_run

PIPE = "vietocr:vgg_transformer"


def row(image_id, kind, confs, chars, edits, pipeline=PIPE):
    return dict(image_id=image_id, pipeline=pipeline, image_type=kind, line_confidences=json.dumps(confs),
                reference_chars=str(chars), edits=str(edits), cer=str(edits / chars), edits_no_diacritics=str(edits))


def test_mean_confidence_skips_lines_without_a_score_and_never_imputes():
    assert mean_confidence("[0.5, 1.0, null]") == 0.75
    assert mean_confidence([0.2, float("nan"), 0.4]) == pytest.approx(0.3)
    assert mean_confidence("[]") is None and mean_confidence("[null]") is None


def test_points_keep_only_scored_rows_of_the_selected_pipeline():
    rows = [row("a", "real", [0.9], 100, 5), row("a", "real", [0.1], 100, 50, pipeline="paddle:other"),
            dict(image_id="b", pipeline=PIPE, image_type="real", line_confidences="[0.8]", reference_chars=""),
            row("c", "real", [], 50, 50)]
    points = image_points(rows, groups={"a": "post-1"})
    assert list(points["image_id"]) == ["a", "c"]
    assert points.loc[0, "group"] == "post-1" and points.loc[1, "group"] == "c"
    assert points.loc[0, "cer"] == 0.05 and math.isnan(points.loc[1, "mean_conf"])
    with pytest.raises(ValueError, match="Duplicate image_id"):
        image_points([row("a", "real", [0.9], 100, 5)] * 2)


def test_spearman_uses_ranks_and_is_undefined_for_tiny_or_constant_input():
    assert spearman([1, 2, 3, 4], [1, 4, 9, 16]) == pytest.approx(1.0)       # monotone, not linear
    assert spearman([1, 2, 3, 4], [8, 6, 4, 1]) == pytest.approx(-1.0)
    assert math.isnan(spearman([1, 2], [2, 1])) and math.isnan(spearman([1, 2, 3], [5, 5, 5]))


def test_bootstrap_resamples_whole_source_groups():
    # Hai ảnh của cùng một tin luôn đi cùng nhau: chỉ có 2 nhóm nên không đủ để lấy mẫu lại.
    points = pd.DataFrame(dict(group=["g1", "g1", "g2", "g2"], mean_conf=[0.9, 0.8, 0.5, 0.4],
                               cer=[0.1, 0.2, 0.5, 0.6]))
    assert all(math.isnan(v) for v in spearman_ci(points))
    many = pd.DataFrame(dict(group=[f"g{i}" for i in range(30)], mean_conf=[i / 30 for i in range(30)],
                             cer=[1 - i / 30 for i in range(30)]))
    low, high = spearman_ci(many, n_resamples=200)
    assert low == pytest.approx(-1.0) and high == pytest.approx(-1.0)


def test_table_follows_b7_order_and_counts_images_without_confidence():
    rows = [row(f"s{i}", "synthetic_clean", [1 - i / 10], 100, i) for i in range(5)]
    rows += [row(f"r{i}", "real", [0.5 + i / 20], 100, 40 - 5 * i) for i in range(4)]
    rows += [row("r_empty", "real", [], 100, 100)]
    table = correlation_table(image_points(rows), n_resamples=100)
    assert list(table.index) == ["synthetic_clean", "real"]
    assert table.loc["synthetic_clean", "Spearman rho"] == -1.0
    real = table.loc["real"]
    assert real["images"] == 5 and real["images without confidence"] == 1 and real["source groups"] == 4
    assert real["Spearman rho"] == -1.0 and real["median confidence"] == 0.575


def test_command_writes_table_and_figure_from_completed_runs(tmp_path):
    synthetic = [row(f"s{i}", "synthetic_clean", [0.95 - i / 50, 0.9], 100, i) for i in range(6)]
    real = [row(f"r{i}", "real", [0.9 - i / 20, None], 80, 4 + 6 * i) for i in range(6)]
    write_run(tmp_path / "synthetic", synthetic)
    write_run(tmp_path / "real", real)
    figures = tmp_path / "figures"
    points = tmp_path / "private" / "points.csv"
    assert main([str(tmp_path / "synthetic"), str(tmp_path / "real"), "--figures-dir", str(figures),
                 "--points-out", str(points)]) == 0
    exported = pd.read_csv(points)
    assert len(exported) == 12 and list(exported.columns) == ["image_id", "image_type", "group", "mean_conf", "cer",
                                                              "reference_chars"]
    report = (figures / "H13_confidence_cer.md").read_text(encoding="utf-8")
    assert "\n| image type | images | images without confidence |" in report
    assert "\n| synthetic_clean | 6 | 0 | 6 |" in report
    assert "\n| real | 6 | 0 | 6 |" in report and "| -1.0 |" in report
    assert "|  | image type |" not in report and "\n| 0 |" not in report
    assert "not from this table" in report and (figures / "H13_confidence_cer.png").stat().st_size > 0
    write_run(tmp_path / "running", real, status="running")
    with pytest.raises(RuntimeError, match="not completed"):
        main([str(tmp_path / "running"), "--figures-dir", str(tmp_path / "other")])
    assert not (tmp_path / "other").exists()
