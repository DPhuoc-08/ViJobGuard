"""Test lớp giải thích (#218). Mọi văn bản do nhóm tự viết, không lấy từ ViReCAX."""
import unicodedata

import pytest

from app import explain as ex
from app.explain import explain

CLEAN = ("Công ty TNHH Thử Nghiệm tuyển nhân viên kho tại Bình Dương. Lương 8-10 triệu/tháng, đóng bảo hiểm đầy đủ. "
         "Nộp hồ sơ tại văn phòng công ty.")


def keys(text):
    return [s.signal for s in explain(text)]


@pytest.mark.parametrize("text", [CLEAN, "", "   \n", "🎉🎉", "Công ty tuyển kế toán, không thu phí, lương 9 triệu."])
def test_no_signal_gives_empty_list(text):
    assert explain(text) == []


@pytest.mark.parametrize("extra, key", [
    ("Ứng viên đóng phí hồ sơ 200k trước khi nhận việc.", "fee_request"),
    ("Khi đi làm nộp CCCD gốc cho quản lý.", "doc_original"),
    ("Mang theo CCCD photo.", "doc_request"),
    ("Liên hệ qua Zalo để được tư vấn.", "offplatform_contact"),
    ("Kết bạn z.a.l.o để nhận việc.", "obfuscation"),
    ("Gọi 0 9 1 2 3 4 5 6 7 8 gặp quản lý.", "obfuscation"),
    ("Tuyển gấp, số lượng có hạn.", "urgency"),
    ("Việc nhẹ lương cao cho mọi người.", "promise"),
    ("Thu nhập lên đến 50 triệu/tháng.", "high_salary"),
])
def test_each_signal_quotes_the_user_text(extra, key):
    text = f"{CLEAN} {extra}"
    found = {s.signal: s for s in explain(text)}
    assert key in found
    s = found[key]
    assert s.quotes and all(q in text for q in s.quotes) and extra in s.quotes
    assert s.advice and s.source and s.url.startswith("https://")


@pytest.mark.parametrize("extra, fee", [
    ("Ko thu phí, ko trung gian.", False), ("K THU PHÍ.", False), ("Phỏng vấn trực tiếp kg mất phí.", False),
    ("Hoa hồng chia ngay khi khách hàng đặt cọc.", False), ("Không thu phí.", False),
    ("Nộp 200k đóng phí hồ sơ.", True), ("Nộp 200 k đóng phí hồ sơ.", True), ("Đặt cọc 500k khi nhận việc.", True),
    ("Ko cần kinh nghiệm nhưng phải đóng phí đào tạo.", True), ("Ko thu phí hồ sơ. Đóng phí đồng phục 300k.", True),
])
def test_denied_fees_and_customer_deposits_are_not_fee_requests(extra, fee):
    assert ("fee_request" in keys(f"{CLEAN} {extra}")) is fee


@pytest.mark.parametrize("text, missing", [
    ("Tuyển nhân viên bán hàng Quận 1, lương 8 triệu.", True), ("Cần người quản lý, việc không khó, lương 8 triệu.", True),
    ("Môi trường trẻ, am hiểu thị trường, lương 8 triệu.", True), ("Trưởng nhóm có tiềm năng, lương 8 triệu.", True),
    ("Có kinh nghiệm liên quan, lương 8 triệu.", True),
    ("Quán cần người phụ bếp, lương 8 triệu.", False), ("Trường mầm non tuyển cô nuôi, lương 8 triệu.", False),
    ("Tiệm bánh tuyển thợ, lương 8 triệu.", False), ("Xưởng may tuyển thợ, lương 8 triệu.", False),
    ("Tuyển người làm kho, lương 8 triệu.", False), ("CTY tuyển tài xế, lương 8 triệu.", False),
    ("quan com can nguoi phu bep, luong 8 trieu", False), ("Cần người phụ quan com, lương 8 triệu.", False),
    ("𝐐𝐮𝐚́𝐧 cần người phụ bếp, lương 8 triệu.", False),
])
def test_company_words_must_have_the_right_accents(text, missing):
    assert ("no_company" in keys(text)) is missing
    assert ("no_company" in keys(unicodedata.normalize("NFD", text))) is missing


def test_original_papers_are_not_repeated_as_ordinary_papers():
    assert "doc_request" not in keys(f"{CLEAN} Nộp CCCD gốc.")


@pytest.mark.parametrize("text, high", [
    ("Lương tối đa: 35.000.000", True), ("Lương 7.500.000tr", False), ("Lương 9500tr", False), ("Lương 2026", False),
    ("Lương 35.000.000đ", True), ("Lương: 25-40 triệu", True), ("thu nhập 31tr", True), ("lương 45000k", True),
    ("Lương 30 triệu", False), ("lương 8-10tr", False), ("Lương 300 triệu/năm", False), ("Lương 50k/giờ", False),
    ("Lương 35 nghìn 1 giờ", False), ("Doanh thu 500 triệu", False), ("Lương thỏa thuận, vốn 900 triệu", False),
])
def test_high_salary_reads_monthly_pay_only(text, high):
    assert ("high_salary" in keys(text)) is high


def test_absence_signals_have_no_quote_and_speak_about_the_text():
    found = {s.signal: s for s in explain("Tuyển người giúp việc, nhắn cho mình.")}
    assert {"no_company", "no_salary"} <= set(found)
    assert found["no_company"].quotes == [] and found["no_salary"].quotes == []
    assert "văn bản" in found["no_company"].title.lower() and "văn bản" in found["no_salary"].title.lower()
    assert "no_company" not in keys(CLEAN) and "no_salary" not in keys(CLEAN)


def test_ocr_noise_long_lines_and_repeats():
    noisy = "Tuyen dung nhan vien lương 8 triêụ/thang Cong ty ABC dông phí ~~ | ## \x0c dong phi ho so 100k ,, @@ zal0"
    assert {"fee_request", "obfuscation"} <= set(keys(noisy))
    long = "công ty lương 8 triệu " + "chữ " * 5000 + "đóng phí hồ sơ " + "chữ " * 5000
    q = next(s for s in explain(long) if s.signal == "fee_request").quotes
    assert all(len(x) <= ex.MAX_QUOTE_CHARS and x in long for x in q) and any("đóng phí" in x for x in q)
    many = CLEAN + "".join(f"\nĐóng phí lần {i}." for i in range(9))
    assert len(next(s for s in explain(many) if s.signal == "fee_request").quotes) == ex.MAX_QUOTES


def test_advice_is_complete_and_doc_is_in_sync():
    advice = ex.load_advice()
    expected = {"fee_request", "doc_original", "doc_request", "no_company", "offplatform_contact", "obfuscation", "promise",
                "high_salary", "urgency", "no_salary"}
    assert set(advice) == expected
    for a in advice.values():
        assert all(a[k].strip() for k in ("title", "advice", "source", "url", "basis")) and len(a["advice"].split()) <= 45
        assert not any(w in a["advice"].lower() for w in ("chắc chắn là lừa đảo", "đây là lừa đảo"))
    assert ex.DOC_FILE.read_text(encoding="utf-8") == ex.advice_table()
