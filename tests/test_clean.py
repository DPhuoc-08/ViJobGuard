import unicodedata

import pandas as pd

from src.data.clean import clean_value, find_interleaved_mask, normalize_p0, preprocess
from src.data.text import DEFAULT_ORDER


def test_html_tags_removed_but_masks_kept():
    s = 'Liên hệ<br />chị <XXX><div class="phone-wrapper"><span>09XXXXXX21</span><span> SĐT </span></div>'
    assert clean_value(s) == "Liên hệ\nchị <XXX>\n09XXXXXX21 SĐT"


def test_less_than_sign_is_not_a_tag():
    assert clean_value("< 1 năm") == "< 1 năm"


def test_entities_nfc_and_whitespace():
    nfd = unicodedata.normalize("NFD", "Tuyển")
    assert clean_value(f"  {nfd}\t\tA &amp; B \n\n\n C ") == "Tuyển A & B\nC"
    assert unicodedata.is_normalized("NFC", clean_value(nfd))


def test_interleaved_mask_repaired():
    s = "M.NTM.NuM.NyM.NểM.NnM.N M.NgM.NấM.NpM.N"
    assert find_interleaved_mask(s) == "M.N"
    assert clean_value(s) == "Tuyển gấp"


def test_normal_and_spaced_text_not_treated_as_mask():
    assert find_interleaved_mask("Tuyển nhân viên bán hàng tại quận 1") is None
    assert find_interleaved_mask("T U Y Ể N  G Ấ P  N H Â N  V I Ê N") is None


def test_decorations_salary_and_all_mask_title_not_treated_as_mask():
    for s in ["999.999.999", "6.666.666", "<XXX> <XXX> <XXX> <XXX>     ",
              "=====Tuyển 22 NVKD=====", "🌺🌺🌺🌺🌺🌺🌺🌺🌺🌺🌺🌺 <br />Cửa hàng cần gấp 5 người",
              "= = = = = = = = = = = = = = = =<br />Tuyển 30 Nam Phụ kho siêu thị",
              "☎️☎️☎️☎️☎️☎️☎️☎️☎️☎️☎️🔜🔜<br />LIÊN HỆ chị H"]:
        assert find_interleaved_mask(s) is None, s


def test_p0_removes_emoji_lowercases_keeps_specials():
    assert normalize_p0("👉 Lương 8TR ✅ làm 20h/1 tuần ☎️ 09XXXXXX08") == "lương 8tr làm 20h/1 tuần 09xxxxxx08"


def test_p0_keeps_vietnamese_letters_and_negation():
    s = "Không yêu cầu kinh nghiệm, ĐƯỢC đào tạo — thưởng 5% (≥ 2 năm)"
    assert normalize_p0(s) == s.lower()


def test_preprocess_columns_and_age():
    row = {c: "" for c in DEFAULT_ORDER}
    row.update(title="👉 TUYỂN<br />GẤP", min_age="18.0", label="clean")
    out = preprocess(pd.DataFrame([row]))
    r = out.iloc[0]
    assert r["min_age"] == "18"
    assert r["text_orig"].startswith("Tiêu đề: 👉 TUYỂN<br />GẤP")
    assert r["text_base"].startswith("Tiêu đề: 👉 TUYỂN\nGẤP")
    assert r["text"].startswith("tiêu đề: tuyển\ngấp | ")
    assert "tuổi tối thiểu: 18 |" in r["text"]
