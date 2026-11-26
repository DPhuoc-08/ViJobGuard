"""Test #116: ma trận đặc trưng fit theo fold, trên tin giả (không cần data/)."""
import numpy as np
import pandas as pd
import pytest

from src.data.text import DEFAULT_ORDER
from src.features.build_matrix import GROUP_COLS, GROUPS, FeatureMatrix
from src.models import hybrid


def fake_posts(n: int = 40, seed: int = 0) -> pd.DataFrame:
    """Tin giả đủ 19 trường; một nửa có lương, vài tin có từ khóa phí và chữ che giấu."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        r = {c: "" for c in DEFAULT_ORDER}
        r["title"] = "Tuyển nhân viên bán hàng" if i % 2 else "Cộng tác viên online tại nhà"
        r["body"] = ("Làm việc giờ hành chính, có bảo hiểm." if i % 3 else
                     "Việc nhẹ lương cao, đóng phí giữ chỗ 200k, liên hệ z.a.l.o ngay hôm nay")
        r["job_type"] = "Bán hàng" if i % 2 else "Khác"
        if i % 2:
            r["min_salary"], r["max_salary"], r["salary_type"] = f"{8 + rng.integers(0, 5)} triệu", "", "Theo tháng"
        r["company_name"] = "" if i % 4 == 0 else "Công ty ABC"
        r["recruitment_id"] = f"id{i}"
        r["label"] = ("clean", "warning", "seeding")[i % 3]
        r["fold"] = i % 5
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- build_matrix
def test_columns_follow_groups_in_fixed_order():
    df = fake_posts()
    fm = FeatureMatrix(groups=("obfuscation", "salary")).fit(df)
    assert fm.feature_names_ == list(GROUP_COLS["salary"] + GROUP_COLS["obfuscation"])
    full = FeatureMatrix().fit(df)
    assert full.n_features_ == sum(len(GROUP_COLS[g]) for g in GROUPS)
    X = full.transform(df)
    assert X.shape == (len(df), full.n_features_) and X.dtype == np.float32 and np.isfinite(X).all()


def test_fit_uses_only_the_train_fold():
    """Đổi dữ liệu fold giữ lại không làm đổi bất cứ thống kê nào đã fit."""
    df = fake_posts()
    fit, held = df[df.fold != 0], df[df.fold == 0]
    held_changed = held.copy()
    held_changed["body"] = "đóng phí đặt cọc z.a.l.o 0 9 1 2 3 4 5 6 7 8"
    held_changed["min_salary"] = "500 triệu"
    a = FeatureMatrix().fit(fit)
    b = FeatureMatrix().fit(fit)
    _ = b.transform(held_changed)
    np.testing.assert_array_equal(a.scaler_.mean_, b.scaler_.mean_)
    assert a.vocab_ == b.vocab_
    pd.testing.assert_frame_equal(a.job_stats_.table, b.job_stats_.table)
    np.testing.assert_array_equal(a.transform(held), b.transform(held))


def test_missing_group_only_for_structured():
    df = fake_posts()
    fm = FeatureMatrix().fit(df)
    for fmt in ("page", "post"):
        with pytest.raises(ValueError, match="missing"):
            fm.transform(df, input_format=fmt)
    with pytest.raises(ValueError, match="missing"):
        fm.transform_free_text(["việc nhẹ lương cao"])


def test_post_format_cannot_see_salary_fields():
    df = fake_posts()
    fm = FeatureMatrix(groups=("salary", "keyword")).fit(df)
    page, post = fm.raw_frame(df, "page"), fm.raw_frame(df, "post")
    assert page["salary_unreadable"].mean() < 1
    assert (post["salary_unreadable"] == 1).all() and (post["salary_mid_log"] == 0).all()


def test_free_text_matches_post_without_build_text():
    """Văn bản tự do dùng nguyên; khi trùng văn bản dạng post thì đặc trưng trùng nhau."""
    df = fake_posts()
    fm = FeatureMatrix(groups=("salary", "keyword", "obfuscation")).fit(df)
    from src.data.text import build_texts
    texts = build_texts(df, input_format="post")
    pd.testing.assert_frame_equal(fm.raw_free_text(texts).set_axis(df.index), fm.raw_frame(df, "post"))
    assert fm.transform_free_text(["Đóng phí giữ chỗ, z.a.l.o"]).shape == (1, fm.n_features_)


def test_bad_groups_rejected():
    for groups in ((), ("salary", "salary"), ("price",)):
        with pytest.raises(ValueError, match="groups"):
            FeatureMatrix(groups=groups).fit(fake_posts())


def test_kinds_for_secondary_formats():
    assert hybrid.kinds_for(GROUPS) == ["oof"]
    assert hybrid.kinds_for(("salary", "keyword", "obfuscation")) == ["oof", "oof_page", "oof_post"]
