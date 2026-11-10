import pandas as pd
import pytest

from src.prep.currency import currency_changes, format_vnd, normalize_currency, parse_number, preview

CASES = [
    # ba dạng issue #23 nêu → cùng một dạng
    ("15tr", "15 triệu"),
    ("15 triệu", "15 triệu"),
    ("15.000.000", "15 triệu"),
    # biến thể hay gặp
    ("lương 15tr/tháng", "lương 15 triệu/tháng"),
    ("15 tr", "15 triệu"),
    ("15 triệu đồng", "15 triệu"),
    ("15,000,000đ", "15 triệu"),
    ("15000000 vnd", "15 triệu"),
    ("7tr5", "7,5 triệu"),
    ("7tr500", "7,5 triệu"),
    ("12,5tr", "12,5 triệu"),
    ("500k", "500 nghìn"),
    ("500.000đ/ngày", "500 nghìn/ngày"),
    ("1.500k", "1,5 triệu"),
    ("1.000đ", "1 nghìn"),
    ("1,5 tỷ", "1,5 tỷ"),
    ("8-10tr", "8 triệu - 10 triệu"),
    ("8 - 10 triệu", "8 triệu - 10 triệu"),
    ("8 đến 10 triệu", "8 triệu đến 10 triệu"),
    ("2.500.000 - 3.000.000 vnđ", "2,5 triệu - 3 triệu"),
    ("500-1tr", "500 - 1 triệu"),                      # số đầu không rõ đơn vị → giữ nguyên
    # số đủ chữ số kèm đơn vị thừa: không nhân thêm (review #23)
    ("7.500.000 tr", "7,5 triệu"),
    ("8.000.000 triệu", "8 triệu"),
    ("8.500tr", "8,5 triệu"),                          # một nhóm < 100.000 kèm tr: số thập phân
    ("7.000.000 - 9.000.000 tr", "7 triệu - 9 triệu"),
    ("4.500.000k", "4,5 triệu"),
    ("12.500 triệu", "12,5 triệu"),
    ("15.000.000.", "15 triệu."),                      # dấu chấm hết câu không bị nuốt
    ("lương tối thiểu: 9.000.000 | lương tối đa: 12.000.000", "lương tối thiểu: 9 triệu | lương tối đa: 12 triệu"),
    # không phải tiền → giữ nguyên
    ("15000000", "15000000"),                          # số liền không có chữ tiền tệ
    ("1.000 đơn hàng", "1.000 đơn hàng"),              # nhóm nghìn < 100.000, không có "đ"
    ("năm 2022 đã", "năm 2022 đã"),
    ("15 trên 20", "15 trên 20"),                      # "tr" là đầu một từ khác
    ("5km", "5km"),
    ("0901.234.567", "0901.234.567"),                  # dạng số điện thoại
    ("tuyển 5 nhân viên", "tuyển 5 nhân viên"),
    ("1.2.3tr", "1.2.3tr"),
]


@pytest.mark.parametrize("text, expected", CASES)
def test_normalize_currency(text, expected):
    assert normalize_currency(text) == expected
    assert normalize_currency(expected) == expected        # áp lần hai không đổi gì thêm


def test_three_forms_of_issue_23_share_tokens_after_normalization():
    forms = [normalize_currency(f"lương {s}") for s in ("15tr", "15 triệu", "15.000.000", "15.000.000 đồng")]
    assert len(set(forms)) == 1 and forms[0] == "lương 15 triệu"


def test_number_parsing_and_formatting():
    assert parse_number("15.000.000") == 15_000_000 and parse_number("15,000,000") == 15_000_000
    assert parse_number("7,5") == pytest.approx(7.5) and parse_number("7.5") == pytest.approx(7.5)
    assert parse_number("1.2.3") is None and parse_number("1.000,000") is None
    assert format_vnd(parse_number("2500000")) == "2,5 triệu"
    assert format_vnd(parse_number("1200000000")) == "1,2 tỷ"
    assert format_vnd(parse_number("999")) is None


def test_changes_and_preview_show_money_spans_only():
    text = "liên hệ anh xxx, lương 8-10tr, thưởng 500k"
    assert currency_changes(text) == [("8-10tr", "8 triệu - 10 triệu", "range"), ("500k", "500 nghìn", "unit")]
    report = preview(pd.Series([text, "không có số", "15.000.000"]), pd.Series(["clean", "warning", "clean"]))
    assert "2 / 3" in report and "clean 100.0%" in report and "warning 0.0%" in report
    assert "'8-10tr' -> '8 triệu - 10 triệu'" in report
    assert "liên hệ" not in report                          # không in ngữ cảnh quanh số tiền
