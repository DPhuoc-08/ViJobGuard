import math

import pandas as pd
import pytest

from src.features.salary import (
    HOURS_PER_DAY,
    USD_VND,
    WEEKS_PER_MONTH,
    WORK_DAYS_PER_MONTH,
    add_salary_columns,
    normalize_salary,
    parse_salary,
    status_by_label,
)

NAN = math.nan
HOURLY = HOURS_PER_DAY * WORK_DAYS_PER_MONTH / 1000          # nghìn/giờ → triệu/tháng

# (min_salary, max_salary, salary_type) → (lo, hi, status), lo/hi theo triệu đồng/tháng
CASES = [
    # các dạng issue #17 yêu cầu
    (("15tr", "", ""), (15, NAN, "ok")),
    (("15–20 triệu", "", ""), (15, 20, "ok")),
    (("15.000.000", "20.000.000", "Theo tháng"), (15, 20, "ok")),
    (("$800", "", ""), (800 * USD_VND / 1e6, NAN, "ok")),
    (("500k/ngày", "", ""), (500 * WORK_DAYS_PER_MONTH / 1000, NAN, "ok")),
    (("20k/giờ", "", ""), (20 * HOURLY, NAN, "ok")),
    (("Thỏa thuận", "", "Thỏa thuận"), (NAN, NAN, "negotiable")),
    # dạng hay gặp khác
    (("8tr5", "10tr", ""), (8.5, 10, "ok")),
    (("7,5 triệu", "", ""), (7.5, NAN, "ok")),
    (("8", "10", "Theo tháng"), (8, 10, "ok")),                       # số trần theo tháng → triệu
    (("25", "30", "Theo giờ"), (25 * HOURLY, 30 * HOURLY, "ok")),     # số trần theo giờ → nghìn
    (("150.000", "", "Theo ngày"), (150 * WORK_DAYS_PER_MONTH / 1000, NAN, "ok")),
    (("2.000.000", "", "Theo tuần"), (2 * WEEKS_PER_MONTH, NAN, "ok")),
    (("120 triệu/năm", "", ""), (10, NAN, "ok")),
    (("20.000.000", "15.000.000", ""), (15, 20, "ok")),               # nhập ngược thì đổi chỗ
    (("Lên đến 30 triệu", "", ""), (NAN, 30, "ok")),
    (("1000 USD", "1.500 usd", ""), (1000 * USD_VND / 1e6, 1500 * USD_VND / 1e6, "ok")),
    (("20k/1h", "", ""), (20 * HOURLY, NAN, "ok")),                   # số 1 trong "/1h" không phải lương
    (("0", "0", "Theo tháng"), (NAN, NAN, "negotiable")),
    (("", "", "Theo tháng"), (NAN, NAN, "empty")),
    (("theo doanh số", "", ""), (NAN, NAN, "unparsed")),
    (("5.000.000.000", "", ""), (NAN, NAN, "out_of_range")),
    # review #17: lương tháng chọn nhầm salary_type "Theo ngày"/"Theo giờ" → đọc theo tháng
    (("9.000.000", "15.000.000", "Theo ngày"), (9, 15, "ok")),
    (("5.000.000", "7.000.000", "Theo giờ"), (5, 7, "ok")),
    (("300.000", "500.000", "Theo ngày"), (300 * WORK_DAYS_PER_MONTH / 1000, 13, "ok")),   # dưới ngưỡng: vẫn theo ngày
    (("1.500.000/ngày", "", "Theo ngày"), (1.5 * WORK_DAYS_PER_MONTH, NAN, "ok")),         # kỳ trả ghi sau số: giữ
    # review #17: số trần 100–999 theo tháng không rõ nghìn hay triệu → NaN
    (("500", "", "Theo tháng"), (NAN, NAN, "out_of_range")),
    (("300", "500", "Theo tháng"), (NAN, NAN, "out_of_range")),
    (("300-500", "", ""), (NAN, NAN, "out_of_range")),
    (("900", "7.800.000", "Theo tháng"), (NAN, 7.8, "ok")),                               # giữ mức đọc được
    (("99", "", "Theo tháng"), (99, NAN, "ok")),                                            # dưới 100 vẫn là triệu
    (("100", "", "Theo năm"), (100 / 12, NAN, "ok")),                                       # quy tắc chỉ cho kỳ tháng
]


@pytest.mark.parametrize("fields, expected", CASES, ids=[" | ".join(f) for f, _ in CASES])
def test_parse_salary(fields, expected):
    got = parse_salary(*fields)
    lo, hi, status = expected
    assert got.status == status
    assert got.lo == pytest.approx(lo, nan_ok=True)
    assert got.hi == pytest.approx(hi, nan_ok=True)
    assert normalize_salary(*fields) == pytest.approx((lo, hi), nan_ok=True)


def test_salary_period_records_monthly_reread():
    assert parse_salary("9.000.000", "15.000.000", "Theo ngày").period == "month"
    assert parse_salary("5.000.000", "7.000.000", "Theo giờ").period == "month"
    assert parse_salary("25", "30", "Theo giờ").period == "hour"                  # 25k/giờ: dưới ngưỡng
    assert parse_salary("500k/ngày", "", "").period == "day"
    assert parse_salary("1.500.000/ngày", "", "Theo ngày").period == "day"


def test_handles_nan_and_unicode_variants():
    assert parse_salary(NAN, None, "").status == "empty"
    assert parse_salary("thoả thuận", "", "").status == "negotiable"           # dấu đặt kiểu cũ
    assert parse_salary("15 - 20 TRIỆU", "", "").lo == pytest.approx(15)


def test_add_salary_columns_and_status_by_label():
    df = pd.DataFrame({
        "min_salary": ["10tr", "", "Thỏa thuận", "8", "abc", "12.000.000"],
        "max_salary": ["12tr", "", "", "", "", ""],
        "salary_type": ["Theo tháng", "", "Thỏa thuận", "Theo tháng", "", "Theo tháng"],
        "label": ["clean", "warning", "warning", "seeding", "warning", "clean"],
    })
    out = add_salary_columns(df)
    assert out["salary_mid"].tolist()[:1] == [pytest.approx(11)]
    assert out.loc[3, "salary_mid"] == pytest.approx(8)                       # chỉ một cận → lấy cận đó
    assert math.isnan(out.loc[1, "salary_mid"])
    assert out["salary_status"].tolist() == ["ok", "empty", "negotiable", "ok", "unparsed", "ok"]
    table = status_by_label(out)
    assert list(table.columns) == ["clean", "warning", "seeding", "all"]
    assert table.loc["unreadable", "clean"] == 0 and table.loc["unreadable", "warning"] == 100
    assert table.loc["unreadable", "all"] == pytest.approx(50)
    assert table.loc["empty", "warning"] == pytest.approx(33.3)
    shares = table[["clean", "warning", "seeding"]].drop(index="unreadable").sum()
    assert shares.tolist() == pytest.approx([100] * 3, abs=0.2)              # đã làm tròn 1 chữ số
