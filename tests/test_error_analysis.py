import numpy as np
import pandas as pd
import pytest

from src.data.load import LABELS
from src.eval.error_analysis import (CODES, HIDDEN, confusion_rows, pool_mask, reading_sample, render, score_codes)

C, W, S = (LABELS.index(x) for x in ("clean", "warning", "seeding"))


def onehot(idx, k=3):
    p = np.full((len(idx), k), 0.1)
    p[np.arange(len(idx)), idx] = 0.8
    return p


def train_df():
    labels = ["clean"] * 4 + ["warning"] * 10 + ["seeding"] * 10
    return pd.DataFrame({"recruitment_id": [str(i) for i in range(24)], "label": labels,
                         "cluster_id": list(range(4)) + [100] * 2 + list(range(110, 118)) + list(range(200, 210)),
                         "fold": [i % 5 for i in range(24)]})


def probas():
    pred_a = [C] * 4 + [C] * 6 + [W] * 4 + [C] * 3 + [S] * 7      # warning: 6/10 → clean; seeding: 3/10
    pred_b = [C] * 4 + [C] * 5 + [W] * 5 + [C] * 3 + [S] * 7
    pred_c = [C] * 4 + [W] * 10 + [S] * 10
    return {"a": onehot(pred_a), "b": onehot(pred_b), "c": onehot(pred_c)}


def test_confusion_rows_counts_and_denominators():
    rows = confusion_rows(train_df(), probas()).set_index(["model", "label"])
    assert rows.loc[("a", "warning"), "n"] == 10 and rows.loc[("a", "warning"), "to_clean"] == 6
    assert rows.loc[("a", "warning"), "rate"] == pytest.approx(0.6)
    assert rows.loc[("a", "seeding"), "to_clean"] == 3
    assert rows.loc[("c", "warning"), "to_clean"] == 0 and rows.loc[("c", "warning"), "to_other"] == 0
    assert 0 <= rows["lo"].min() and rows["hi"].max() <= 1


def test_pool_needs_at_least_two_models_saying_clean():
    t, p = train_df(), probas()
    pool = pool_mask(t, p)
    assert not pool[:4].any()                        # nhãn clean không bao giờ vào mẫu
    assert pool[4:10].sum() == 5                     # a và b cùng đoán clean ở 5 tin warning
    assert pool_mask(t, p, min_models=3).sum() <= pool.sum()
    assert pool_mask(t, {"c": p["c"]}, min_models=1).sum() == 0


def test_reading_sample_one_per_cluster_balanced_and_reproducible():
    t = train_df()
    pool = (t["label"] != "clean").to_numpy()
    sheet, key, stats = reading_sample(t, pool, n_per_label=5, seed=42)
    assert len(sheet) == 10 and sorted(sheet["stt"]) == list(range(1, 11))
    assert sheet["nhan_goc"].value_counts().to_dict() == {"warning": 5, "seeding": 5}
    picked = t.set_index("recruitment_id").loc[key["recruitment_id"]]
    assert not picked["cluster_id"].duplicated().any()
    assert stats["pool_warning"] == 10 and stats["clusters_warning"] == 9    # cụm 100 có 2 tin
    again = reading_sample(t, pool, n_per_label=5, seed=42)[1]
    assert again["recruitment_id"].tolist() == key["recruitment_id"].tolist()
    assert "p_clean" not in " ".join(sheet.columns)   # file đọc không có xác suất


def test_score_codes_validates_and_counts():
    t = train_df()
    pool = (t["label"] != "clean").to_numpy()
    sheet, key, _ = reading_sample(t, pool, n_per_label=5, seed=42)
    group = np.zeros(len(t), dtype=bool)
    group[:] = False
    codes = pd.DataFrame({"stt": sheet["stt"].astype(str), "ma": ["N1"] * 4 + ["N4"] * 3 + ["N5"] * 3, "ghi_chu": ""})
    out = score_codes(codes, key, sheet, group, t)
    assert out["n"] == 10 and out["counts"]["N1"] == 4 and out["counts"]["N4"] == 3
    assert out["n1n2"][:2] == (4, 10) and out["in_group_a"] == 0
    assert sum(sum(v[k] for k in CODES) for v in out["by_label"].values()) == 10
    with pytest.raises(ValueError, match="unknown codes"):
        score_codes(codes.assign(ma="N7"), key, sheet, group, t)
    with pytest.raises(ValueError, match="exactly one row"):
        score_codes(codes.iloc[:-1], key, sheet, group, t)


def test_render_reports_denominators_and_prediction_verdicts():
    t, p = train_df(), probas()
    conf = confusion_rows(t, p)
    comp = [{"measure": "majority", "n_a": 3, "rate_a": 0.5, "n_b": 17, "rate_b": 0.2, "diff": 0.3, "lo": -0.1, "hi": 0.5}]
    stats = {"pool": 5, "pool_clusters": 5, "pool_warning": 3, "clusters_warning": 3, "pool_seeding": 2, "clusters_seeding": 2, "n": 5}
    text = render(conf, comp, stats, 3, None)
    assert "Số tin" in text and "Chưa có kết quả gán mã" in text
    assert "chứa 0 hoặc âm, sai" in text


# ---------------------------------------------------------------- đối chiếu với cờ #127
def test_flag_crosscheck_groups_and_denominators():
    from src.eval.error_analysis import flag_crosscheck
    t, p = train_df(), probas()
    flag = np.zeros(len(t), dtype=bool)
    flag[4:8] = True                                  # 4 tin warning bị đoán clean (model a: dòng 4..9)
    flag[14] = True                                   # một tin seeding bị đoán clean ở model a
    out = flag_crosscheck(t, p, {"a": flag})[0]
    assert (out["n_m"], out["k_m"]) == (9, 5)         # a: 6 warning + 3 seeding bị đoán clean
    assert (out["n_r"], out["k_r"]) == (11, 0)        # đoán đúng: 4 warning + 7 seeding
    assert out["n_other"] == 0 and out["ci_m"][0] <= 5 / 9 <= out["ci_m"][1]
    assert out["lo"] <= out["diff"] <= out["hi"] and out["diff"] == pytest.approx(5 / 9)


def test_load_flags_errors_are_clear(tmp_path):
    from src.eval.error_analysis import load_flags
    t = train_df()
    with pytest.raises(FileNotFoundError, match="missing flag file"):
        load_flags(t, ("a",), tmp_path)
    good = pd.DataFrame({"recruitment_id": t["recruitment_id"][::-1], "label": t["label"][::-1], "flag": 0})
    good.to_csv(tmp_path / "p2_flags_a.csv", index=False)
    assert load_flags(t, ("a",), tmp_path)["a"].shape == (24,)      # đảo thứ tự dòng vẫn xếp lại đúng theo train
    good.drop(columns="flag").to_csv(tmp_path / "p2_flags_a.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_flags(t, ("a",), tmp_path)
    good.iloc[:-1].to_csv(tmp_path / "p2_flags_a.csv", index=False)
    with pytest.raises(ValueError, match="does not match train"):
        load_flags(t, ("a",), tmp_path)
    good.assign(label="clean").to_csv(tmp_path / "p2_flags_a.csv", index=False)
    with pytest.raises(ValueError, match="label differs"):
        load_flags(t, ("a",), tmp_path)
