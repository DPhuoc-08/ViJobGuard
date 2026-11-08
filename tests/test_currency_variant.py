import numpy as np
import pandas as pd
import pytest

from src.models.currency_variant import MA, compare, main, p0_check
from src.models.run_baseline import run_cv
from tests.test_evaluate import HEADER
from tests.test_run_baseline import fake_split, splits_dir  # noqa: F401  (splits_dir là fixture)


def money_split(n=200, seed=0):
    """Mỗi tin có một số tiền viết theo dạng ngẫu nhiên; dạng viết không liên quan tới nhãn."""
    df = fake_split(n, seed)
    rng = np.random.default_rng(seed)
    forms = ["15tr", "15 triệu", "15.000.000", "15.000.000 đồng"]
    df["text"] = [f"{t} lương {forms[i]}" for t, i in zip(df["text"], rng.integers(0, 4, n))]
    return df


def test_variant_only_changes_the_text_seen_by_tfidf():
    train = money_split()
    out = compare(train, n=100)
    assert out["p0"]["fold_scores"] == run_cv(train, "lr")["fold_scores"]      # P0 là baseline #16 nguyên vẹn
    assert out["variant"]["desc"].endswith("transform=normalize_currency)")
    np.testing.assert_allclose(out["fold_deltas"],
                               np.array(out["variant"]["fold_scores"]) - np.array(out["p0"]["fold_scores"]))
    assert out["delta"] == pytest.approx(np.mean(out["fold_deltas"]))
    assert out["oof"]["ci_low"] <= out["oof"]["delta"] <= out["oof"]["ci_high"]


def test_p0_check_reads_the_logged_cv_row(tmp_path):
    p0 = {"desc": "TF-IDF syllable 1-2gram + LR (text)", "macro_f1": 0.62121}
    path = tmp_path / "results.csv"
    path.write_text(HEADER + "\n2026-11-06,Hiệp,B8,TF-IDF syllable 1-2gram + LR (text),,v2,cv,0.6212,,,,,,\n",
                    encoding="utf-8")
    assert p0_check(p0, path).startswith("P0 matches")
    assert p0_check({**p0, "macro_f1": 0.60}, path).startswith("MISMATCH")
    assert p0_check({**p0, "desc": "other"}, path).startswith("no cv row")


def test_cli_writes_one_row_with_delta_then_refuses_a_duplicate(splits_dir, tmp_path, capsys):  # noqa: F811
    results = tmp_path / "results.csv"
    results.write_text(HEADER + "\n", encoding="utf-8")
    common = ["--splits-dir", str(splits_dir), "--results", str(results), "--n", "100"]
    main([*common, "--no-log"])
    assert pd.read_csv(results).empty
    with pytest.raises(SystemExit):
        main([*common, "--nguoi", "Hiệp"])                                       # thiếu giả thuyết
    main([*common, "--nguoi", "Hiệp", "--gia-thuyet", "chuẩn hóa tiền tăng nhẹ Macro F1"])
    out = pd.read_csv(results, dtype=str, keep_default_na=False)
    assert len(out) == 1 and out.loc[0, "ma"] == MA and out.loc[0, "che_do"] == "cv"
    assert out.loc[0, "delta_f1_p0"].startswith(("+", "-")) and "fold deltas" in out.loc[0, "ghi_chu"]
    assert out.loc[0, "mo_ta"].endswith("transform=normalize_currency)")
    printed = capsys.readouterr().out
    assert "Delta Macro F1" in printed and "Wrote 1 row" in printed
    with pytest.raises(SystemExit):
        main([*common, "--nguoi", "Hiệp", "--gia-thuyet", "lần hai"])
    assert len(pd.read_csv(results)) == 1
