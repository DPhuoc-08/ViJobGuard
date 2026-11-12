import unicodedata

import pytest

from src.ocr.cer import character_errors, normalize_for_cer, strip_diacritics


def test_normalization_keeps_accents_case_digits_and_negation():
    value = "Không thu phí 30.000đ"
    assert normalize_for_cer(unicodedata.normalize("NFD", value)) == value
    assert normalize_for_cer(value) != normalize_for_cer("khong thu phi 30.000đ")


def test_normalization_drops_emoji_bullets_and_line_wraps_on_both_sides():
    assert normalize_for_cer("📌 Địa điểm:\n* A\n- B\n=> C") == "Địa điểm: A B C"
    assert normalize_for_cer("Ca 8h–12h") == "Ca 8h-12h"
    assert normalize_for_cer("Lương 20–40 triệu + 5%") == "Lương 20-40 triệu + 5%"


def test_cer_counts_substitutions_deletions_and_insertions():
    pytest.importorskip("jiwer")
    assert character_errors("phí", "phi")["substitutions"] == 1
    missing = character_errors("Không thu phí", "")
    assert missing["deletions"] == len("Không thu phí") and missing["cer"] == 1.0
    assert character_errors("a", "aaa")["cer"] == 2.0
    with pytest.raises(ValueError, match="reference"):
        character_errors("📌", "abc")


def test_strip_diacritics_keeps_case_digits_and_maps_d_with_stroke():
    assert strip_diacritics("Tuyển dụng Đà Nẵng, lương 8 triệu đ") == "Tuyen dung Da Nang, luong 8 trieu d"
    assert strip_diacritics(unicodedata.normalize("NFD", "KHÔNG thu phí")) == "KHONG thu phi"


def test_identical_text_and_nfd_versus_nfc_have_zero_cer():
    pytest.importorskip("jiwer")
    text = "Không thu phí ứng tuyển"
    assert character_errors(text, text)["cer"] == 0.0
    nfd = character_errors(unicodedata.normalize("NFC", text), unicodedata.normalize("NFD", text))
    assert nfd["cer"] == 0.0 and nfd["cer_no_diacritics"] == 0.0


def test_diacritic_errors_vanish_after_stripping_and_are_split_into_lost_and_changed():
    pytest.importorskip("jiwer")
    # í->i and ấ->â... : phí->phi, Không->Khong lose the mark; tuyển->tuyên, gấp->gâp keep a wrong one.
    errors = character_errors("Không thu phí, tuyển gấp", "Khong thu phi, tuyên gâp")
    assert errors["edits"] == 4 and errors["edits_no_diacritics"] == 0
    assert errors["accented_reference_chars"] == 4
    assert (errors["diacritic_lost"], errors["diacritic_changed"]) == (2, 2)


def test_wrong_digit_and_dropped_letter_remain_after_stripping():
    pytest.importorskip("jiwer")
    errors = character_errors("lương 8 triệu", "lương 3 triu")
    assert errors["edits"] == 2 and errors["edits_no_diacritics"] == 2
    assert errors["diacritic_lost"] == errors["diacritic_changed"] == 0
