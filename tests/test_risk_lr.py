import numpy as np
import pandas as pd
import pytest

from src.features.risk import RISK_COLS
from src.models.risk_lr import MA_A, MA_B, RiskFeatures, compare, main, run_risk_only_cv
from src.models.run_baseline import run_cv
from tests.test_evaluate import HEADER
from tests.test_run_baseline import fake_split, splits_dir  # noqa: F401  (splits_dir là fixture)


def risky_split(n=200, seed=0):
    """Nhãn warning/seeding hay có từ khóa rủi ro hơn clean, để đặc trưng có tín hiệu."""
    df = fake_split(n, seed)
    rng = np.random.default_rng(seed)
    extra = np.where(df["label"] == "clean", "", rng.choice(["tuyển gấp zalo", "đặt cọc trước", ""], n))
    df["text_base"] = df["text_base"] + " " + pd.Series(extra, index=df.index)
    return df


def test_scaler_is_fitted_on_the_given_rows_only():
    df = risky_split()
    a, b = df.iloc[:100], df.iloc[100:]
    fa, fb = RiskFeatures().fit(a), RiskFeatures().fit(b)
    assert not np.allclose(fa.scaler_.mean_, fb.scaler_.mean_)
    assert fa.transform(a).shape == (100, len(RISK_COLS))
    np.testing.assert_allclose(fa.transform(a).mean(axis=0), 0, atol=1e-9)    # chuẩn hóa theo chính phần train


def test_risk_only_cv_uses_the_fold_column_and_is_deterministic():
    train = risky_split()
    one, two = run_risk_only_cv(train), run_risk_only_cv(train)
    assert one["fold_scores"] == two["fold_scores"]
    assert len(one["fold_scores"]) == 5 and len(one["pred"]) == len(train)
    with pytest.raises(ValueError, match="fold -1"):
        run_risk_only_cv(train.assign(fold=-1))


def test_compare_gives_both_deltas_against_the_right_baseline():
    train = risky_split()
    out = compare(train)
    assert out["p0"]["fold_scores"] == run_cv(train, "lr")["fold_scores"]
    assert out["majority"]["desc"] == "Dummy most_frequent"
    assert out["tfidf_risk"]["desc"].endswith("extra=RiskFeatures)")
    assert out["a"]["mean"] == pytest.approx(out["risk_only"]["macro_f1"] - out["majority"]["macro_f1"])
    assert out["b"]["mean"] == pytest.approx(out["tfidf_risk"]["macro_f1"] - out["p0"]["macro_f1"])
    np.testing.assert_allclose(out["b"]["folds"],
                               np.array(out["tfidf_risk"]["fold_scores"]) - np.array(out["p0"]["fold_scores"]))
    assert out["a"]["mean"] > 0          # đặc trưng rủi ro tốt hơn đoán lớp đa số trên dữ liệu có tín hiệu


def test_cli_writes_two_rows_then_refuses_a_duplicate(splits_dir, tmp_path):  # noqa: F811
    results = tmp_path / "results.csv"
    results.write_text(HEADER + "\n", encoding="utf-8")
    common = ["--splits-dir", str(splits_dir), "--results", str(results)]
    with pytest.raises(SystemExit):
        main(common + ["--nguoi", "Hiệp"])                       # thiếu giả thuyết
    main(common + ["--nguoi", "Hiệp", "--gia-thuyet-a", "ha", "--gia-thuyet-b", "hb"])
    rows = pd.read_csv(results, dtype=str, keep_default_na=False)
    assert list(rows["ma"]) == [MA_A, MA_B]
    assert list(rows["gia_thuyet"]) == ["ha", "hb"] and set(rows["che_do"]) == {"cv"}
    assert rows["delta_f1_p0"].str.match(r"^[+-]\d\.\d{4}$").all()
    assert not rows["ghi_chu"].str.contains("bootstrap|\[", regex=True).any()   # luật 3 ở #4: CV không có KTC
    with pytest.raises(SystemExit):
        main(common + ["--nguoi", "Hiệp", "--gia-thuyet-a", "ha", "--gia-thuyet-b", "hb"])
    assert len(pd.read_csv(results)) == 2
