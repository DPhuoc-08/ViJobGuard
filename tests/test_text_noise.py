"""Test text_noise.py trên câu tự soạn, không cần dữ liệu thật."""
import pandas as pd
import pytest

from src.eda.text_noise import (by_label, char_shares, describe_by_label, noise_flags, sentence_frames,
                                split_sentences)


def test_split_sentences_at_line_breaks_and_sentence_marks_and_drops_decoration():
    body = "Tuyển nhân viên bán hàng. Lương cao!\n-----\n- Làm ca sáng; nghỉ chủ nhật\n***"
    assert split_sentences(body) == ["Tuyển nhân viên bán hàng.", "Lương cao!", "- Làm ca sáng;", "nghỉ chủ nhật"]


def test_split_sentences_keeps_numbers_with_dots_together():
    assert split_sentences("Lương 8.000.000 đồng") == ["Lương 8.000.000 đồng"]


def test_sentence_frames_count_sentences_per_post_and_words_per_sentence():
    posts, sents = sentence_frames(pd.Series(["Một hai ba. Bốn", "Năm"]), pd.Series(["clean", "seeding"]))
    assert posts["sentences"].tolist() == [2, 1]
    assert sents["words"].tolist() == [3, 1, 1]
    assert sents["label"].tolist() == ["clean", "clean", "seeding"]


def test_char_shares_ignore_whitespace_and_anonymization_masks():
    shares = char_shares("Ab 1, + 😀 <XXX> 09XXXXXX08")   # còn 6 ký tự: A b 1 , + 😀
    assert shares["upper"] == pytest.approx(100 / 6)
    assert shares["digit"] == pytest.approx(100 / 6)
    assert shares["punctuation"] == pytest.approx(100 / 6)
    assert shares["special"] == pytest.approx(100 / 6)     # "+" là ký tự đặc biệt, emoji không tính vào đây
    assert shares["emoji"] == pytest.approx(100 / 6)
    assert char_shares("   ")["digit"] == 0.0


def test_noise_flags():
    df = pd.DataFrame({
        "text_orig": ["<br>Tuyển", "Tuyển", "Tuyển", "Tuyén"],          # dòng cuối: dấu sắc tách rời, chưa NFC
        "text_base": ["Tuyển", "Xem www.vieclam.vn", "Gửi cv@example.com", "𝐊 Tuyển 😀"],
    })
    flags = noise_flags(df)
    assert flags["html"].tolist() == [True, False, False, False]
    assert flags["url"].tolist() == [False, True, False, False]            # email không phải URL
    assert flags["emoji"].tolist() == [False, False, False, True]
    assert flags["styled"].tolist() == [False, False, False, True]
    assert flags["not_nfc"].tolist() == [False, False, False, True]


def test_tables_by_label():
    df = pd.DataFrame({"label": ["clean", "clean", "warning", "seeding"], "x": [1, 3, 5, 7]})
    t = describe_by_label(df, "x")
    assert t.loc["clean", "mean"] == 2.0 and t.loc["all", "median"] == 4.0
    b = by_label(df[["x"]], df["label"], scale=10)
    assert b.loc["x"].tolist() == [20.0, 50.0, 70.0, 40.0]
