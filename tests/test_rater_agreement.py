"""Rater agreement (#51) on self-made label files; no recruitment data."""
import csv

import pytest

from src.eval.rater_agreement import LABELS, agreement, main, read_labels, report


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "label", "reason"])
        w.writerows(rows)
    return path


def test_perfect_agreement_gives_kappa_one(tmp_path):
    rows = [(f"real_{i:03}", LABELS[i % 3], "r") for i in range(1, 13)]
    a = read_labels(write(tmp_path / "a.csv", rows))
    b = read_labels(write(tmp_path / "b.csv", rows))
    res = agreement(a, b)
    assert res["agree"] == 12 and res["kappa"] == pytest.approx(1.0)
    assert res["disagreements"] == []


def test_kappa_matches_hand_computation_and_lists_disagreements(tmp_path):
    # 10 ảnh: 8 đồng ý; p_o = 0,8. real_005 c->w, real_008 w->c nên biên A = B = c5 w3 s2 -> p_e = (25+9+4)/100 = 0,38
    a_rows = [("real_001", "clean", "a"), ("real_002", "clean", "a"), ("real_003", "clean", "a"),
              ("real_004", "clean", "a"), ("real_005", "clean", "full info"), ("real_006", "warning", "a"),
              ("real_007", "warning", "a"), ("real_008", "warning", "x"), ("real_009", "seeding", "a"),
              ("real_010", "seeding", "a")]
    b_rows = [r if r[0] not in ("real_005", "real_008") else (r[0], "warning" if r[0] == "real_005" else "clean", "b")
              for r in a_rows]
    res = agreement(read_labels(write(tmp_path / "a.csv", a_rows)), read_labels(write(tmp_path / "b.csv", b_rows)))
    assert res["agree"] == 8
    assert res["kappa"] == pytest.approx((0.8 - 0.38) / (1 - 0.38))
    assert [d[0] for d in res["disagreements"]] == ["real_005", "real_008"]
    assert res["disagreements"][0][1:] == ("clean", "full info", "warning", "b")
    text = report(res, ("A", "B"))
    assert "8/10" in text and "real_005" in text and "Disagreements (2)" in text


@pytest.mark.parametrize("bad", [[("real_001", "", "")], [("real_001", "fake", "")],
                                 [("real_001", "clean", ""), ("real_001", "warning", "")]])
def test_invalid_label_files_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        read_labels(write(tmp_path / "x.csv", bad))


def test_different_image_sets_are_rejected(tmp_path):
    a = read_labels(write(tmp_path / "a.csv", [("real_001", "clean", ""), ("real_002", "clean", "")]))
    b = read_labels(write(tmp_path / "b.csv", [("real_001", "clean", ""), ("real_003", "clean", "")]))
    with pytest.raises(ValueError, match="Different image sets"):
        agreement(a, b)


def test_command_writes_report(tmp_path):
    rows = [("real_001", "clean", ""), ("real_002", "warning", ""), ("real_003", "seeding", "")]
    out = tmp_path / "B17.md"
    assert main([str(write(tmp_path / "a.csv", rows)), str(write(tmp_path / "b.csv", rows)),
                 "--names", "D", "P", "--out", str(out)]) == 0
    assert "Cohen's kappa" in out.read_text(encoding="utf-8")


def test_ai_report_does_not_claim_independent_human_annotation():
    labels = {"real_001": ("clean", ""), "real_002": ("warning", "")}
    res = agreement(labels, labels)
    text = report(res, ("AI_A", "AI_B"), "ai")
    assert "Exploratory AI" in text
    assert "does not complete" in text
    assert "Two independent raters" not in text
    assert "provenance is unspecified" in report(res, ("A", "B"))
