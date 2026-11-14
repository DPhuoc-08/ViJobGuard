import math
from pathlib import Path

import pandas as pd
import pytest

from src.data.text import DEFAULT_ORDER, build_text
from src.features.risk import (
    KEYWORD_FEATURES,
    MISSING_COLS,
    RISK_COLS,
    SPEC_VERSION,
    extract_risk,
    find_matches,
    fold,
    missing_flags,
    risk_features,
    risk_sentences,
    sentence_spans,
)

FILLED = {f: "x" for f in DEFAULT_ORDER}


def post(body: str, **fields) -> str:
    """Một tin đủ 19 trường (giá trị "x"), thay body và các trường được truyền."""
    return build_text({**FILLED, "body": body, **fields})


def counts(text: str) -> dict:
    return {k: v for k, v in risk_features(text).items() if k in KEYWORD_FEATURES and v}


# Câu tự soạn (không chép từ ViReCAX) → số lần khớp của từng đặc trưng; đặc trưng không ghi là 0.
# 21 ví dụ khớp / không khớp của docs/feature_spec.md mục 4–9, cộng dạng không dấu, chữ hoa, chữ kiểu, viết tắt.
SENTENCES = [
    # fee_request (mục 4), có quy tắc phủ định
    ("Ứng viên đóng phí hồ sơ 200k khi nhận việc.", {"fee_request": 1}),
    ("Cần ĐẶT CỌC đồng phục trước khi đi làm.", {"fee_request": 1}),
    ("Công ty không thu phí, hỗ trợ chi phí đi lại.", {}),
    ("Miễn phí hồ sơ, không cần đặt cọc.", {}),
    ("Không yêu cầu kinh nghiệm. Nộp phí 300k để giữ chỗ.", {"fee_request": 1}),  # phủ định ở câu trước
    # doc_request, doc_original (mục 5–6)
    ("Gửi ảnh CCCD 2 mặt qua tin nhắn để duyệt.", {"doc_request": 1}),
    ("Mang theo can cuoc cong dan khi phỏng vấn.", {"doc_request": 1}),
    ("Hồ sơ gồm đơn xin việc và sơ yếu lý lịch.", {}),
    ("Nộp bằng lái bản gốc cho quản lý giữ.", {"doc_request": 1, "doc_original": 1}),
    ("Công ty giữ lại giấy tờ trong thời gian thử việc.", {"doc_original": 1}),
    ("Nộp bản sao công chứng, không cần mang giấy tờ khác.", {}),
    # offplatform_contact (mục 7)
    ("Liên hệ Zalo để nhận việc.", {"offplatform_contact": 1}),
    ("Ứng viên inbox hoặc kết bạn Telegram với quản lý.", {"offplatform_contact": 3}),
    ("Tuyển nhân viên telesale làm tại văn phòng.", {}),
    ("Ib zl em nha", {"offplatform_contact": 2}),
    # urgency, promise (mục 8–9)
    ("TUYỂN GẤP 5 bạn, đi làm ngay trong tuần.", {"urgency": 2}),
    ("Chỉ còn 2 suất, nhanh tay đăng ký.", {"urgency": 2}),
    ("tuyen gap nv phuc vu, hom nay nhan ho so", {"urgency": 2}),
    ("𝐓𝐮𝐲𝐞̂̉𝐧 𝐠𝐚̂́𝐩 nhân viên kho", {"urgency": 1}),
    ("Công việc ổn định lâu dài, có lộ trình thăng tiến.", {}),
    ("Việc nhẹ lương cao, không cần vốn.", {"promise": 2}),
    ("Tạo thu nhập thụ động mỗi tháng.", {"promise": 1}),
    ("Lương cạnh tranh theo năng lực, xét tăng lương mỗi năm.", {}),
    # v1 (#37, B6): bổ sung sau khi đo trên 50 tin train
    ("Chỉ cần CMND gốc là nhận việc.", {"doc_request": 1, "doc_original": 1}),
    ("Có CCCD là đi làm luôn.", {"doc_request": 1, "urgency": 1}),
    ("_Nhận việc ngay trong ngày", {"urgency": 1}),          # "_" làm gạch đầu dòng
    ("Bên mình nhận gấp 3 bạn phụ bán hàng.", {"urgency": 1}),
    ("Tăng ca thì lương nhận gấp đôi.", {}),
    ("Có gì thắc mắc cứ hỏi, mình hướng dẫn công việc nhé.", {}),   # "nhé" gấp thành "nhe"
    ("Công việc nhẹ nhàng, phù hợp nữ.", {}),
]


@pytest.mark.parametrize("sentence, expected", SENTENCES, ids=[s for s, _ in SENTENCES])
def test_keyword_counts(sentence, expected):
    assert counts(post(sentence)) == expected


def test_fold_accents_case_styled_and_abbreviations():
    assert fold("TUYỂN GẤP")[0] == fold("tuyen gap")[0] == fold("𝐓𝐮𝐲𝐞̂̉𝐧 𝐠𝐚̂́𝐩")[0] == "tuyen gap"
    assert fold("Sđt, CCCD, BHXH, Đà Nẵng")[0] == "sdt, cccd, bhxh, da nang"
    # pos trỏ về ký tự gốc: chữ kiểu có dấu ghép rời làm bản gấp ngắn hơn
    text = "𝐠𝐚̂́𝐩"
    folded, pos = fold(text)
    assert folded == "gap" and len(pos) == 3 and len(text) == 5
    assert [text[p] for p in pos] == ["𝐠", "𝐚", "𝐩"]


def test_match_positions_point_into_original_text():
    text = post("Ứng viên 𝐓𝐮𝐲𝐞̂̉𝐧 𝐠𝐚̂́𝐩, liên hệ ZALO.")
    spans = {m.feature: text[m.start:m.end] for m in find_matches(text)}
    assert spans == {"urgency": "𝐓𝐮𝐲𝐞̂̉𝐧 𝐠𝐚̂́𝐩", "offplatform_contact": "ZALO"}


def test_missing_flags_only_after_field_name():
    text = build_text({**FILLED, "company_name": "", "max_age": "",
                       "body": "Ứng viên ghi (trống) nếu chưa có kinh nghiệm"})
    flags = missing_flags(text)
    assert flags["missing_company_name"] == 1
    assert flags["missing_max_age"] == 1          # trường cuối, không có " | " phía sau
    assert flags["missing_body"] == 0             # "(trống)" nằm giữa nội dung
    assert sum(flags.values()) == 2
    assert risk_features(text)["n_missing"] == 2
    # tin trống hết: đủ 19 cờ
    assert risk_features(build_text({}))["n_missing"] == len(DEFAULT_ORDER)


def test_keywords_do_not_fire_on_field_names_or_categorical_values():
    text = build_text({**FILLED, "contact_type": "Làm tại nhà", "salary_type": "Thỏa thuận",
                       "experience": "Không yêu cầu", "body": "Bán hàng tại cửa hàng"})
    assert counts(text) == {}


def test_extract_risk_dataframe():
    texts = pd.Series([post("Tuyển gấp, liên hệ zalo"), build_text({})], index=[10, 11])
    out = extract_risk(texts)
    assert list(out.columns) == list(RISK_COLS)
    assert list(out.index) == [10, 11]
    assert (out.dtypes == "int64").all()
    assert out.loc[10, "urgency"] == 1 and out.loc[10, "offplatform_contact"] == 1
    assert out.loc[10, "n_missing"] == 0 and out.loc[11, "n_missing"] == 19
    # list cũng được, index mặc định
    assert list(extract_risk(list(texts)).index) == [0, 1]


def test_extract_risk_unstructured_has_nan_missing_flags():
    ocr = build_text({"body": "TUYỂN GẤP. Đóng phí 200k. Liên hệ Zalo"})
    out = extract_risk([ocr], structured=False)
    assert out[list(MISSING_COLS) + ["n_missing"]].isna().to_numpy().all()
    assert out.loc[0, "urgency"] == 1 and out.loc[0, "fee_request"] == 1
    assert out[list(KEYWORD_FEATURES)].dtypes.eq("int64").all()
    assert math.isnan(risk_features(ocr, structured=False)["missing_title"])


def test_sentence_spans_keep_numbers_and_respect_field_separator():
    text = "Lương 15.000.000 tại TP.HCM. Đi làm ngay!\nLiên hệ | Mô tả: x"
    sents = [text[s:e] for s, e in sentence_spans(text)]
    assert sents == ["Lương 15.000.000 tại TP.HCM.", "Đi làm ngay!", "Liên hệ", "Mô tả: x"]


def test_risk_sentences_positions_and_features():
    text = post("Công việc ổn định. TUYỂN GẤP, liên hệ Zalo! Đóng phí 200k.\nKhông thu phí khác",
                title="Tuyển gấp bảo vệ")
    sents = risk_sentences(text)
    assert [s.sentence for s in sents] == [
        "Tiêu đề: Tuyển gấp bảo vệ",
        "TUYỂN GẤP, liên hệ Zalo!",
        "Đóng phí 200k.",
    ]
    assert [s.features for s in sents] == [("urgency",), ("offplatform_contact", "urgency"), ("fee_request",)]
    for s in sents:
        assert text[s.start:s.end] == s.sentence
    assert risk_sentences(post("Công việc ổn định lâu dài.")) == []


def test_non_string_input_raises():
    with pytest.raises(TypeError):
        risk_features(None)
    with pytest.raises(TypeError):
        extract_risk(pd.Series(["ok", float("nan")]))


def test_spec_version_matches_feature_spec_title():
    spec = Path(__file__).resolve().parents[1] / "docs" / "feature_spec.md"
    title = spec.read_text(encoding="utf-8").splitlines()[0]
    assert f", {SPEC_VERSION} (#34" in title, title
