"""Test P2 (#127): confident learning, đối chiếu cặp gần trùng, bảng đọc mù. Dữ liệu giả, không cần data/."""
import numpy as np
import pandas as pd
import pytest

from src.data.text import DEFAULT_ORDER
from src.eval import label_quality as lq


def test_thresholds_are_mean_self_confidence():
    proba = np.array([[.8, .1, .1], [.6, .3, .1], [.2, .7, .1], [.1, .2, .7]])
    y = np.array([0, 0, 1, 2])
    np.testing.assert_allclose(lq.per_class_thresholds(proba, y), [.7, .7, .7])
    with pytest.raises(ValueError, match="no post"):
        lq.per_class_thresholds(proba[:2], y[:2])


def test_suggested_label_is_argmax_among_classes_at_threshold():
    t = np.array([.5, .3, .6])
    proba = np.array([[.55, .40, .05],    # cả 0 và 1 đạt → argmax 0
                      [.45, .35, .20],    # chỉ 1 đạt → 1 dù p0 lớn hơn
                      [.40, .25, .35],    # không lớp nào đạt → -1
                      [.10, .30, .60]])   # 1 và 2 đạt → 2
    np.testing.assert_array_equal(lq.suggested_labels(proba, t), [0, 1, -1, 2])


def test_confident_joint_and_flags():
    y = np.array([0, 0, 1, 1, 2, 2])
    s = np.array([0, 1, 1, -1, 1, 2])
    c = lq.confident_joint(y, s)
    np.testing.assert_array_equal(c, [[1, 1, 0], [0, 1, 0], [0, 1, 1]])
    q = lq.estimate_joint(c, y)
    assert q.sum() == pytest.approx(1)
    np.testing.assert_allclose(q.sum(axis=1), np.bincount(y) / len(y))     # hàng của Q = tỉ lệ nhãn quan sát


def test_analyse_flags_only_off_diagonal():
    train = pd.DataFrame({"label": ["clean", "clean", "warning", "seeding", "seeding"]})
    proba = np.array([[.9, .05, .05], [.2, .7, .1], [.1, .8, .1], [.1, .2, .7], [.1, .8, .1]])
    res = lq.analyse(train, proba)
    # t = (0,55; 0,8; 0,4). Tin 2 (clean, p_warning 0,7 < 0,8) không đạt ngưỡng lớp nào nên không đếm, không gắn cờ;
    # tin 5 (seeding, p_warning 0,8 ≥ 0,8) có nhãn gợi ý warning → gắn cờ.
    np.testing.assert_allclose(res["thresholds"], [.55, .8, .4])
    np.testing.assert_array_equal(res["suggested"], [0, -1, 1, 2, 1])
    np.testing.assert_array_equal(res["flag"], [False, False, False, False, True])


def test_mismatched_pair_posts_uses_train_labels_and_both_in_train():
    train = pd.DataFrame({"recruitment_id": ["a", "b", "c", "d", "e"],
                          "label": ["warning", "seeding", "clean", "clean", "warning"]})
    pairs = pd.DataFrame({"id_a": ["a", "c", "d", "a"], "id_b": ["b", "d", "x", "e"],
                          "sim": [0.8, 0.9, 0.95, 0.65], "label_a": "", "label_b": ""})
    # a–b khác nhãn (giữ); c–d cùng nhãn; d–x có x ngoài train; a–e dưới 0,7
    np.testing.assert_array_equal(lq.mismatched_pair_posts(train, pairs), [True, True, False, False, False])


def test_cluster_bootstrap_diff():
    rng = np.random.default_rng(0)
    cluster = np.repeat(np.arange(200), 3)
    group = np.repeat(rng.random(200) < 0.3, 3)
    same = rng.random(600) < 0.2
    _, lo, hi = lq.cluster_bootstrap_diff(same, group, cluster, n_boot=300)
    assert lo < 0 < hi
    strong = np.where(group, rng.random(600) < 0.8, rng.random(600) < 0.1)
    d, lo, hi = lq.cluster_bootstrap_diff(strong, group, cluster, n_boot=300)
    assert lo > 0 and lo <= d <= hi


def test_jaccard():
    a, b = np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool)
    assert lq.jaccard(a, b) == pytest.approx(1 / 3)
    assert np.isnan(lq.jaccard(np.zeros(3, bool), np.zeros(3, bool)))


def _train(n=60):
    rows = []
    for i in range(n):
        r = {c: "" for c in DEFAULT_ORDER}
        r.update(title=f"Tin số {i}", body="Mô tả công việc", recruitment_id=f"id{i}",
                 label=("clean", "warning", "seeding")[i % 3])
        rows.append(r)
    return pd.DataFrame(rows)


def test_blind_sheet_hides_labels_and_key_matches():
    train = _train()
    y = lq.label_index(train["label"])
    res = {"flag": np.arange(60) % 2 == 0, "suggested": (y + 1) % 3}
    sheet, key = lq.blind_sample(train, res, n=20)
    assert list(sheet.columns) == ["stt", "noi_dung", "nhan_nguoi_doc", "ghi_chu"]
    joined = " ".join(sheet["noi_dung"])
    assert not any(lab in joined.lower() for lab in ("clean", "warning", "seeding"))
    assert key["recruitment_id"].is_unique and len(key) == 20
    picked = train.set_index("recruitment_id").loc[key["recruitment_id"]]
    assert (picked["label"].to_numpy() == key["nhan_goc"].to_numpy()).all()
    assert res["flag"][train.index[train["recruitment_id"].isin(key["recruitment_id"])]].all()
    with pytest.raises(ValueError, match="flagged"):
        lq.blind_sample(train, res, n=31)


def test_blind_sample_is_reproducible():
    train = _train()
    res = {"flag": np.ones(60, bool), "suggested": np.zeros(60, int)}
    assert lq.blind_sample(train, res, n=10)[1].equals(lq.blind_sample(train, res, n=10)[1])


def test_score_review_counts_unsure_as_not_different():
    sheet = pd.DataFrame({"stt": ["1", "2", "3", "4"], "noi_dung": "", "ghi_chu": "",
                          "nhan_nguoi_doc": ["warning", "Clean ", "khong_ro", "seeding"]})
    key = pd.DataFrame({"stt": ["1", "2", "3", "4"], "recruitment_id": list("abcd"),
                        "nhan_goc": ["seeding", "clean", "seeding", "warning"],
                        "nhan_goi_y": ["warning", "warning", "warning", "seeding"]})
    r = lq.score_review(sheet, key)
    assert (r["n"], r["diff"], r["unsure"], r["agree_suggested"]) == (4, 2, 1, 2)
    sheet.loc[0, "nhan_nguoi_doc"] = "spam"
    with pytest.raises(ValueError, match="nhan_nguoi_doc"):
        lq.score_review(sheet, key)


def test_implied_disagreement_matches_kappa_definition():
    counts = {"clean": 50, "warning": 30, "seeding": 20}
    p_e = .5 ** 2 + .3 ** 2 + .2 ** 2
    assert lq.implied_disagreement(0.6, counts) == pytest.approx(1 - (0.6 * (1 - p_e) + p_e))
    assert lq.implied_disagreement(1.0, counts) == pytest.approx(0)
    assert lq.implied_disagreement(0.6) == pytest.approx(0.2596, abs=1e-3)      # ViReCAX: khoảng 26%


def test_reference_lines_compare_ci_with_kappa_range():
    review = {"n": 50, "diff": 31, "ci": (0.482, 0.741), "diff_to_suggested": 24,
              "reader_counts": {"clean": 13, "warning": 14, "seeding": 23, "khong_ro": 0}}
    text = "\n".join(lq.reference_lines(review, {"seeding": 0.24}))
    assert "cao hơn cận trên" in text and "46,0%" in text and "24 tin" in text
    review["ci"] = (0.30, 0.6)
    assert "không cao hơn" in "\n".join(lq.reference_lines(review, {"seeding": 0.24}))


def test_chance_jaccard_matches_simulation():
    rng = np.random.default_rng(0)
    n, ka, kb = 2000, 400, 500
    sims = [lq.jaccard(np.isin(np.arange(n), rng.choice(n, ka, replace=False)),
                       np.isin(np.arange(n), rng.choice(n, kb, replace=False))) for _ in range(200)]
    assert lq.chance_jaccard(ka, kb, n) == pytest.approx(np.mean(sims), abs=0.01)
