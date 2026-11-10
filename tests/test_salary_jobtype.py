"""Test salary_jobtype.py (H4, #19) trên dữ liệu giả, không cần dữ liệu thật."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.eda.salary_jobtype import (_vn, no_salary_rate, plot_salary_jobtype, report, salary_frame,
                                    salary_quantiles, top_jobtype_shares)

NAN = np.nan


def make_df() -> pd.DataFrame:
    # clean: 4 tin, 1 không có lương; warning: 4 tin, 2 không có lương; seeding: 2 tin, đều có lương
    return pd.DataFrame({
        "label": ["clean"] * 4 + ["warning"] * 4 + ["seeding"] * 2,
        "salary_mid": [8, 10, 12, NAN, 9, NAN, NAN, 30, 7, 9],
        "job_type": ["Bán hàng", "Bán hàng", "Kế toán, thu ngân", "", "Bán hàng", "Lái xe, phụ xe",
                     "Lái xe, phụ xe", " ", "Bán hàng", "Kế toán, thu ngân"],
    })


def test_no_salary_rate_by_label_and_overall():
    rate = no_salary_rate(make_df())
    assert rate.to_dict() == {"clean": 25.0, "warning": 50.0, "seeding": 0.0, "all": 30.0}


def test_salary_quantiles_use_only_posts_with_salary():
    q = salary_quantiles(make_df())
    assert q.loc["clean", "posts with salary"] == 3 and q.loc["clean", "median"] == 10.0
    assert q.loc["warning", "posts with salary"] == 2 and q.loc["warning", "median"] == 19.5
    assert q.loc["all", "posts with salary"] == 7 and q.loc["all", "median"] == 9.0


def test_top_jobtype_shares_ranks_by_posts_and_skips_empty_job_type():
    shares = top_jobtype_shares(make_df(), k=2)
    assert shares.index.tolist() == ["Bán hàng", "Kế toán, thu ngân"]   # "" và " " không được xếp hạng
    assert shares["posts"].tolist() == [4, 2]
    assert shares.loc["Bán hàng", ["clean", "warning", "seeding"]].tolist() == [50.0, 25.0, 25.0]
    assert shares.loc["Kế toán, thu ngân", "warning"] == 0.0            # nhãn vắng mặt → 0, không mất cột
    assert np.allclose(shares[["clean", "warning", "seeding"]].sum(axis=1), 100)
    assert len(top_jobtype_shares(make_df(), k=10)) == 3                 # ít ngành hơn k thì lấy hết


def test_salary_frame_adds_salary_columns_from_raw_fields():
    raw = pd.DataFrame({"label": ["clean", "warning"], "job_type": ["Bán hàng", "Bán hàng"],
                        "min_salary": ["8.000.000", ""], "max_salary": ["10.000.000", ""],
                        "salary_type": ["Theo tháng", "Theo tháng"]})
    df = salary_frame(raw)
    assert df.loc[0, "salary_mid"] == pytest.approx(9.0)
    assert np.isnan(df.loc[1, "salary_mid"]) and df.loc[1, "salary_status"] == "empty"
    assert salary_frame(df) is df                                         # đã có cột lương thì không tính lại


def test_plot_has_log_salary_panel_and_one_bar_row_per_job_type():
    fig = plot_salary_jobtype(make_df(), k=2)
    ax_a, ax_b = fig.axes
    assert ax_a.get_yscale() == "log"
    assert len(ax_b.get_yticklabels()) == 2 and "n = 4" in ax_b.get_yticklabels()[0].get_text()
    assert len(ax_b.patches) == 2 * 3                                     # 2 ngành × 3 nhãn
    texts = " ".join(t.get_text() for t in ax_a.texts)
    assert "25,0%" in texts and "50,0%" in texts                         # % không có lương trên mỗi hộp
    plt.close(fig)


def test_report_and_vietnamese_number_format():
    text = report(make_df(), "v2", k=2)
    assert "| no salary (%) | 25.0 | 50.0 | 0.0 | 30.0 |" in text
    assert "| Bán hàng | 4 | 50.0 | 25.0 | 25.0 |" in text
    assert "2 posts with an empty `job_type`" in text and "## Nhận xét" in text
    assert _vn(1591, ",") == "1.591" and _vn(4.2, ".1f") == "4,2" and _vn(0.5, "g") == "0,5"
