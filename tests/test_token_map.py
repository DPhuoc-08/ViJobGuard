"""Test ánh xạ token PhoBERT ↔ ký tự (#29, #30). Tokenizer giả: cắt mỗi từ thành mảnh 3 ký tự, không cần mạng."""
import pandas as pd
import pytest

from src.eda.risk_after_cut import post_flags, sentence_positions
from src.models.truncation_variants import REORDER
from src.data.text import DEFAULT_ORDER
from src.prep.token_map import align, cut, solid, token_position


def tok(word):
    parts = [word[i:i + 3] for i in range(0, len(word), 3)]
    return [p + "@@" for p in parts[:-1]] + parts[-1:]


TEXT = "tiêu đề: kho | mô tả: xóa hàng"
SEG = "tiêu_đề : kho </s> mô_tả : xoá hàng"


def test_align_accepts_tone_placement_separators_and_control_chars():
    ends = align(TEXT, SEG, tok)
    assert ends[-1] == len(solid(TEXT)) == len(solid(SEG.replace("</s>", "|")))
    assert align("a\x08b 𝐋", "ab X", tok)[-1] == 3


def test_align_rejects_different_text():
    with pytest.raises(ValueError):
        align(TEXT, SEG + " thêm", tok)
    with pytest.raises(ValueError):
        align("kho", "kha", tok)


def test_positions_count_the_start_token():
    ends = align("abc def", "abc def", tok)
    assert [token_position(ends, i) for i in (0, 2, 3, 5)] == [1, 1, 2, 2]


def test_cut_keeps_whole_words_from_head_and_tail():
    text = "aaa bbb ccc ddd eeefff"
    ends = align(text, text, tok)
    assert cut(text, ends, 6) == text
    assert cut(text, ends, 2) == "aaa bbb"
    assert cut(text, ends, 5) == "aaa bbb ccc ddd"          # từ cuối chỉ còn một nửa nên bỏ
    assert cut(text, ends, 1, 2) == "aaa eeefff"


def test_a_risk_sentence_is_lost_only_after_the_kept_positions():
    for filler, lost in ((252, False), (254, True)):
        text = " ".join(["abc"] * (filler - 1)) + " abc. tuyển gấp"
        pos = sentence_positions(text, text, text, tok)
        assert len(pos) == 1 and post_flags(pos)["some_lost"] is lost, pos
    assert post_flags([]) == {k: False for k in post_flags([])}
    mixed = post_flags([(5, ("urgency",)), (300, ("urgency", "promise"))])
    assert mixed["some_lost"] and not mixed["all_lost"] and not mixed["urgency_lost"] and mixed["promise_lost"]


def test_reorder_is_a_permutation_of_the_fields():
    assert sorted(REORDER) == sorted(DEFAULT_ORDER) and REORDER.index("company_name") < REORDER.index("body")
    assert isinstance(pd.Series(REORDER).is_unique, bool) and pd.Series(REORDER).is_unique
