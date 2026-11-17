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


# ---- Dạng đầu vào (plan-to-w10 v4, mục 5) ----
from src.data.clean import format_texts, preprocess_free_text  # noqa: E402
from src.data.split import SPLITS_DIR, VERSION  # noqa: E402
from src.data.text import INPUT_FORMATS  # noqa: E402

HAS_SPLITS = (SPLITS_DIR / VERSION / "train.csv").exists()


def test_skip_empty_drops_missing_fields():
    text = build_text(ROW, skip_empty=True)
    assert "(trống)" not in text and "Công ty" not in text
    assert text.startswith("Tiêu đề: Tuyển kế toán | Ngành nghề: Kế toán | Mô tả: Làm sổ sách")


def test_input_formats():
    df = pd.DataFrame([ROW])
    assert build_texts(df).iloc[0] == build_text(ROW)
    assert build_texts(df, input_format="page").iloc[0] == build_text(ROW, skip_empty=True)
    assert build_texts(df, input_format="post").iloc[0] == "Tuyển kế toán | Làm sổ sách"
    assert build_texts(df, input_format="post", sep=" </s> ").iloc[0] == "Tuyển kế toán </s> Làm sổ sách"
    assert set(INPUT_FORMATS) == {"structured", "page", "post"}


def test_input_format_errors():
    df = pd.DataFrame([ROW])
    with pytest.raises(ValueError, match="unknown input_format"):
        build_texts(df, input_format="free")
    with pytest.raises(ValueError, match="fixed by input_format"):
        build_texts(df, input_format="post", markers=True)


def test_post_of_empty_post_is_empty():
    assert build_texts(pd.DataFrame([{"company_name": "X"}]), input_format="post").iloc[0] == ""


def test_free_text_has_no_field_markers():
    out = preprocess_free_text("<b>Tuyển GẤP</b> nhân viên 🔥\n\n  lương 10 TRIỆU")
    assert out == "tuyển gấp nhân viên\nlương 10 triệu"


@pytest.mark.skipif(not HAS_SPLITS, reason="no data in data/splits/")
def test_structured_format_matches_frozen_text_column():
    from src.data.split import load_data

    for split in ("train", "val"):
        df = load_data(split)
        assert format_texts(df).equals(df["text"].rename("text"))


@pytest.mark.skipif(not HAS_SPLITS, reason="no data in data/splits/")
def test_page_and_post_have_no_missing_markers():
    from src.data.split import load_data

    df = load_data("train")
    page, post = format_texts(df, "page"), format_texts(df, "post")
    assert not page.str.contains(r"\(trống\)").any() and not post.str.contains(r"\(trống\)").any()
    assert not post.str.startswith("tiêu đề:").any()     # vài tin tự có chữ "tiêu đề:" trong mô tả
    assert (post.str.len() > 0).mean() > 0.99
