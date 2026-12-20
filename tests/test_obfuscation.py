"""Obfuscation detector on self-created text; the frozen splits are never opened."""
import pandas as pd
import pytest

from src.data.clean import clean_value
from src.features.obfuscation import (CATEGORIES, detect, fit_vocabulary, flag_frame, rate_table,
                                      review_sample)

VOCAB = fit_vocabulary(["Tuyển dụng nhân viên, lương cao, liên hệ zalo hoặc inbox"] * 30)


def kinds(text):
    return {kind for kind, _ in detect(text, VOCAB)}


def test_vocabulary_keeps_words_seen_often_enough_in_train():
    vocab = fit_vocabulary(["tuyển tuyển tuyển nảt"], min_count=3)
    assert "tuyển" in vocab and "nảt" not in vocab


@pytest.mark.parametrize("text", ["Liên hệ z.a.l.o 09XXXXXX08", "kết bạn Z@lo nhé", "nhắn za lo",
                                  "kết bạn ZaL0 hoặc gọi", "liên hệ Za-Lo"])
def test_contact_app_names_written_to_dodge_filters(text):
    assert "contact_spelling" in kinds(text)


@pytest.mark.parametrize("text", ["Liên hệ zalo 09XXXXXX08", "ZALO: 09XXXXXX08", "Zalo/Facebook"])
def test_plain_contact_words_are_not_obfuscation(text):
    assert "contact_spelling" not in kinds(text)


def test_letters_split_by_inserted_characters_that_form_a_known_word():
    assert "inserted_chars" in kinds("T.U.Y.Ể.N gấp, L.ư.ơ.n.g cao")
    assert "inserted_chars" in kinds("N-H-Â-N V-I-Ê-N bán hàng")


@pytest.mark.parametrize("text", ["Người liên hệ: N.T.T", "gặp V.T.T.N", "gặp C M Q L", "TP.HCM", "C.T.Y",
                                  "Q.L.N.S", "N*V*K*D"])
def test_author_name_masks_and_abbreviations_are_not_inserted_characters(text):
    assert "inserted_chars" not in kinds(text)


@pytest.mark.parametrize("text", ["gọi 0 9 1 2 3 4 5 6 7 8", "SĐT 0.9.1.2.3.4.5.6.7.8", "SĐT 0️⃣8️⃣7️⃣8️⃣2️⃣7️⃣7️⃣9️⃣1️⃣4️⃣"])
def test_phone_digits_split_one_by_one_or_written_as_keycaps(text):
    assert "split_digits" in kinds(text)


@pytest.mark.parametrize("text", ["Điện thoại: 09XXXXXX08", "SĐT 0332******", "gọi 0912 345 678",
                                  "Lương 6.666.666 đ", "ca 7 8 9 giờ"])
def test_masked_grouped_and_short_numbers_are_not_split_digits(text):
    assert "split_digits" not in kinds(text)


@pytest.mark.parametrize("text", ["Liên hệ: Không Chín Bảy Bảy Bảy Ba Bảy Năm Không Ba",
                                  "(không.ba.ba.hai.năm.một.năm.tám.hai.ba)",
                                  "liên hệ không chin ba tám ba tám năm sáu"])
def test_phone_numbers_written_as_words(text):
    assert "number_words" in kinds(text)


def test_few_number_words_are_ordinary_text():
    assert "number_words" not in kinds("làm việc năm ngày, nghỉ hai ngày, ba ca")


def test_cyrillic_letters_mixed_into_latin_words_and_styled_letters():
    assert "homoglyph" in kinds("Cần tuyển gấр nhân viên")          # Cyrillic р
    assert "homoglyph" in kinds("v𝗂ệс làm")                           # styled 𝗂 + Cyrillic с
    assert "styled" in kinds("𝐓𝐔𝐘Ể𝐍 𝐃Ụ𝐍𝐆")
    assert kinds("Привет") == set()                                    # a whole Cyrillic word is not a lookalike


def test_abbreviations_without_a_vowel_are_not_inserted_characters_even_if_frequent():
    vocab = fit_vocabulary(["qlns nvkd tuyển"] * 30)
    assert not any(kind == "inserted_chars" for kind, _ in detect("Q.L.N.S và N*V*K*D", vocab))
    assert any(kind == "inserted_chars" for kind, _ in detect("T.U.Y.Ể.N", vocab))


def test_math_italic_h_and_double_struck_letters_are_styled_not_lookalikes():
    assert kinds("𝑘ℎ𝑜̂𝑛𝑔 cần") == {"styled"}          # ℎ is the math italic h (U+210E)
    assert kinds("ℂông việc") == {"styled"}
    assert "homoglyph" in kinds("Qᴜʏềɴ lợi")           # small capitals used as lookalikes


def test_mask_interleaved_by_the_dataset_authors_is_not_obfuscation():
    raw = "M.N" + "M.N".join("Tuyển nhân viên bán hàng")
    assert kinds(clean_value(raw)) == set()


def test_flag_frame_and_rates_by_label():
    df = pd.DataFrame({"text_base": ["Liên hệ z.a.l.o", "Lương cao", "gấр", "bình thường"],
                       "label": ["seeding", "clean", "warning", "clean"]})
    flags = flag_frame(df["text_base"], VOCAB)
    assert list(flags.columns) == [*CATEGORIES, "any", "any_except_styled"]
    assert flags["any"].tolist() == [True, False, True, False]
    assert flag_frame(pd.Series(["𝐓𝐔𝐘𝐄̂̉𝐍"]), VOCAB)[["any", "any_except_styled"]].iloc[0].tolist() == [True, False]
    table = rate_table(flags, df["label"])
    assert table.loc["any", "clean"] == 0.0 and table.loc["any", "seeding"] == 100.0
    assert table.loc["any", "n (clean)"] == 2


def test_review_sample_is_reproducible_and_only_takes_flagged_posts():
    df = pd.DataFrame({"recruitment_id": [f"id{i}" for i in range(30)],
                       "text_base": ["Liên hệ z.a.l.o" if i % 2 else "bình thường" for i in range(30)],
                       "label": ["clean"] * 30})
    flags = flag_frame(df["text_base"], VOCAB)
    first = review_sample(df, flags, VOCAB, size=5, seed=42)
    assert first.equals(review_sample(df, flags, VOCAB, size=5, seed=42))
    assert len(first) == 5 and first["matches"].str.contains("z.a.l.o").all()
    assert set(first.columns) >= {"recruitment_id", "categories", "matches", "context", "is_obfuscation"}


def test_existing_precision_preserved_when_no_review(tmp_path):
    from src.features.obfuscation import existing_precision, report

    p = tmp_path / "B10a_obfuscation.md"
    p.write_text("# B10a\n\n## Precision\n\nPrecision on 20 posts: 20/20 = 100%.\n\n## Nhận xét\n\n- note\n",
                 encoding="utf-8")
    prec = existing_precision(p)
    assert prec == "Precision on 20 posts: 20/20 = 100%."
    df = pd.DataFrame({"text_base": ["Liên hệ z.a.l.o", "Lương cao", "gấр"],
                       "label": ["seeding", "clean", "warning"]})
    md = report(df, VOCAB, "v2", review=None, existing_prec=prec)
    assert "Precision on 20 posts: 20/20 = 100%." in md and "not measured yet" not in md
