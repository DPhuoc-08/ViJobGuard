import pandas as pd
import pytest

from src.data.text import DEFAULT_FIELDS, build_text, build_texts

ROW = {"title": "Tuyển kế toán", "job_type": "Kế toán", "body": "Làm sổ sách",
       "company_name": "", "min_salary": "8.000.000", "label": "clean"}


def test_default_format_and_order():
    text = build_text(ROW)
    assert text.startswith("Tiêu đề: Tuyển kế toán | Ngành nghề: Kế toán | Mô tả: Làm sổ sách")
    assert text.index("Mô tả") < text.index("Công ty") < text.index("Lương tối thiểu")
    assert text.count(" | ") == len(DEFAULT_FIELDS) - 1


def test_missing_fields_are_explicit():
    text = build_text(ROW)
    assert "Công ty: (trống)" in text           # chuỗi rỗng
    assert "Chứng chỉ: (trống)" in text         # không có key
    assert "Học vấn: N/A" in build_text(ROW, empty="N/A")


def test_whitespace_only_counts_as_empty():
    assert build_text({"title": "   "}, fields=["title"]) == "Tiêu đề: (trống)"


def test_no_markers_and_custom_sep():
    text = build_text(ROW, fields=["title", "body"], markers=False, sep="\n")
    assert text == "Tuyển kế toán\nLàm sổ sách"


def test_custom_order():
    text = build_text(ROW, fields=["title", "company_name"], order=["company_name", "title"])
    assert text == "Công ty: (trống) | Tiêu đề: Tuyển kế toán"


def test_all_fields_used_by_default_like_virecax():
    text = build_text({**ROW, "phone": "09XXXXXX08"})
    assert "Điện thoại: 09XXXXXX08" in text
    assert "Người liên hệ: (trống)" in text
    assert text.endswith("Tuổi tối đa: (trống)")


def test_label_columns_rejected():
    with pytest.raises(ValueError, match="label columns"):
        build_text(ROW, fields=["title", "label"])
    assert "clean" not in build_text(ROW)


def test_unknown_field_rejected():
    with pytest.raises(ValueError, match="not in order"):
        build_text(ROW, fields=["title", "salary"])


def test_build_texts_keeps_index():
    df = pd.DataFrame([ROW, ROW], index=[10, 20])
    out = build_texts(df, fields=["title"])
    assert list(out.index) == [10, 20]
    assert (out == "Tiêu đề: Tuyển kế toán").all()
