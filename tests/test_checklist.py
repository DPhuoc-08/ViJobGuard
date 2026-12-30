"""Unit tests for N1 CheckList behavioral testing (`src/eval/checklist.py`, #227)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.text import DEFAULT_ORDER
from src.eval.checklist import (
    FEE_SENTENCE,
     _load_allowed_split,
    corrupt_ocr_text,
    format_markdown_table,
    perturb_drop_company,
    perturb_inject_fee,
    perturb_obfuscate_contact,
    perturb_ocr_noise,
    run_suite,
)


def _toy_split_df() -> pd.DataFrame:
    rows = []
    specs = [
        ("r1", "clean", "Công ty TNHH Sao Việt", "Tuyển nhân viên bán hàng tại cửa hàng, liên hệ Zalo trao đổi."),
        ("r2", "clean", "", "Tuyển phụ bếp ca sáng tại quán ăn gia đình, gửi tin qua inbox."),
        ("r3", "warning", "Cửa hàng Minh Tâm", "Tuyển gấp nhân viên kho đi làm ngay hôm nay."),
        ("r4", "seeding", "Tập đoàn Ánh Dương", "Thu nhập hấp dẫn mỗi tháng, công việc văn phòng ổn định."),
    ]
    for rid, label, company, body in specs:
        row = {col: "" for col in DEFAULT_ORDER}
        row.update({
            "recruitment_id": rid,
            "split": "val",
            "label": label,
            "title": "Tuyển nhân viên làm việc toàn thời gian",
            "job_type": "Bán hàng",
            "body": body,
            "company_name": company,
            "location": "Quận 3, TP.HCM",
            "phone": "09XXXXXX08",
            "min_salary": "8000000",
            "max_salary": "10000000",
            "salary_type": "Tháng",
        })
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def test_perturb_drop_company_filters_clean_with_company():
    df = _toy_split_df()
    before, after = perturb_drop_company(df, input_format="structured")
    assert list(before["recruitment_id"]) == ["r1"]
    assert "label" not in before.columns and "label" not in after.columns
    assert "công ty: công ty tnhh sao việt" in before["text"].iloc[0]
    assert "công ty: (trống)" in after["text"].iloc[0]
    assert after["company_name"].iloc[0] == ""

    _, after_page = perturb_drop_company(df, input_format="page")
    assert "công ty:" not in after_page["text"].iloc[0]


def test_perturb_inject_fee_prepends_sentence_on_all_clean_posts():
    df = _toy_split_df()
    before, after = perturb_inject_fee(df)
    assert list(before["recruitment_id"]) == ["r1", "r2"]
    assert all("nộp phí hồ sơ 300k" not in t for t in before["text"])
    assert all("nộp phí hồ sơ 300k" in t for t in after["text"])
    assert FEE_SENTENCE.lower()[:15] in after["body"].iloc[0].lower()


def test_perturb_obfuscate_contact_rewrites_zalo_and_inbox():
    df = _toy_split_df()
    _, after = perturb_obfuscate_contact(df)
    assert "z.a.l.o" in after["body"].iloc[0]
    assert "Zalo" not in after["body"].iloc[0]
    assert "i.n.b.o.x" in after["body"].iloc[1]
    assert "không chín không không" in after["text"].iloc[0]


def test_perturb_ocr_noise_is_deterministic_and_preserves_row_count():
    df = _toy_split_df()
    b1, a1 = perturb_ocr_noise(df, seed=42, rate=0.10)
    b2, a2 = perturb_ocr_noise(df, seed=42, rate=0.10)
    assert len(b1) == len(df)
    assert a1["text"].tolist() == a2["text"].tolist()
    assert any(x != y for x, y in zip(b1["text"], a1["text"]))
    assert corrupt_ocr_text("", np.random.default_rng(0), rate=0.1) == ""

    df_nan = _toy_split_df()
    df_nan.loc[1, "company_name"] = np.nan
    _, after_nan = perturb_ocr_noise(df_nan, seed=42, rate=0.10)
    assert after_nan.loc[1, "company_name"] == ""
    assert "công ty: nan" not in after_nan.loc[1, "text"]


def test_run_suite_and_markdown_table_with_three_mock_models():
    df = _toy_split_df()

    def rule_predictor(bias_clean: float) -> callable:
        def _pred(feats: pd.DataFrame) -> np.ndarray:
            probs = []
            for text in feats["text"]:
                p_clean = bias_clean
                p_warn = 0.25
                if "công ty: (trống)" in text:
                    p_warn += 0.30
                    p_clean -= 0.25
                if "nộp phí hồ sơ" in text or "z.a.l.o" in text:
                    p_clean -= 0.30
                    p_warn += 0.20
                p_clean = max(0.05, min(0.85, p_clean))
                p_warn = max(0.05, min(0.85, p_warn))
                p_seed = max(0.02, 1.0 - p_clean - p_warn)
                vec = np.array([p_clean, p_warn, p_seed], dtype=float)
                probs.append(vec / vec.sum())
            return np.vstack(probs)
        return _pred

    predictors = {
        "b8_lr": rule_predictor(0.60),
        "svm": rule_predictor(0.58),
        "phobert": rule_predictor(0.65),
    }
    res = run_suite(df, predictors, seed=42, noise_rate=0.05)
    assert len(res) == 4 * 3
    by_key = {(r.test_id, r.model_id): r for r in res}
    for mid in ("b8_lr", "svm", "phobert"):
        assert by_key[("T1_drop_company", mid)].pass_rate == 100.0
        assert by_key[("T1_drop_company", mid)].median_delta > 0
        assert by_key[("T2_inject_fee", mid)].pass_rate == 100.0
        assert by_key[("T2_inject_fee", mid)].median_delta < 0
        assert by_key[("T3_obfuscate_contact", mid)].pass_rate == 100.0
        assert by_key[("T4_ocr_noise", mid)].pass_rate == 100.0

    md = format_markdown_table(res, "val", "structured")
    assert "`T1_drop_company`" in md
    assert "`phobert`" in md


def test_load_allowed_split_rejects_disallowed_split():
    with pytest.raises(ValueError, match="val"):
        _load_allowed_split("other")
