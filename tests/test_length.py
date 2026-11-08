"""Test length.py trên dữ liệu giả: token id tự dựng, không cần dữ liệu thật hay Java."""
import pandas as pd

from src.data.text import DEFAULT_ORDER
from src.eda.length import field_spans, group_table, length_frame, over_table, truncation_flags

SEP = 2   # id của </s> trong PhoBERT
IDS = [0, 7, 7, 2, 8, 2, 9, 9, 9, 2]   # <s>, 3 trường dài 2, 1, 3 token, mỗi trường đóng bằng </s>


def make_ids(field_len: int) -> list[int]:
    """Một tin giả có đủ 19 trường, mỗi trường dài field_len token."""
    return [0] + ([5] * field_len + [SEP]) * len(DEFAULT_ORDER)


def test_field_spans_finds_start_and_closing_sep():
    assert field_spans(IDS, SEP) == [(1, 3), (4, 5), (6, 9)]


def test_truncation_flags_keeps_first_max_len_minus_one_tokens():
    # max_len = 6 giữ vị trí 0..4: trường 2 vẫn trọn, trường 3 mất hẳn
    assert truncation_flags(IDS, SEP, max_len=6) == ([False, False, True], [False, False, True])
    # max_len = 8 giữ vị trí 0..6: trường 3 còn 1 token, tức bị cắt nhưng chưa mất hẳn
    assert truncation_flags(IDS, SEP, max_len=8) == ([False, False, False], [False, False, True])


def test_length_frame_counts_words_without_separators():
    df, ids = length_frame(pd.Series(["tuyển nhân_viên </s> Hà_Nội"]), ["clean"])
    assert df.loc[0, "words"] == 3
    assert df.loc[0, "tokens"] == len(ids[0]) == 6


def test_tables_by_label():
    # clean: 39 token, không bị cắt; warning: 286 token, chỉ mất trường cuối;
    # seeding: 590 token, COMPANY bắt đầu ở vị trí 218 (bị cắt dở), OTHER bắt đầu ở 342 (mất hẳn)
    ids = [make_ids(1), make_ids(14), make_ids(30)]
    df = pd.DataFrame({"label": ["clean", "warning", "seeding"], "tokens": [len(x) for x in ids]})
    over = over_table(df)
    assert over.loc["> 256"].tolist() == [0.0, 100.0, 100.0, 66.7]
    assert over.loc["> 512"].tolist() == [0.0, 0.0, 100.0, 33.3]
    groups = group_table(df, ids, SEP)
    assert groups.loc["TITLE fully lost"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert groups.loc["COMPANY fully lost"].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert groups.loc["COMPANY cut"].tolist() == [0.0, 0.0, 100.0, 33.3]
    assert groups.loc["OTHER fully lost"].tolist() == [0.0, 0.0, 100.0, 33.3]
    assert groups.loc["OTHER cut"].tolist() == over.loc["> 256"].tolist()   # trường cuối bị cắt ⇔ tin vượt 256
