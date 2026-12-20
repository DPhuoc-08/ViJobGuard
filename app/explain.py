"""Lớp giải thích của app (#218): dấu hiệu nên tự kiểm tra trong một văn bản tự do, kèm câu trích và khuyến nghị.

    explain(text) -> list[Signal]        # rỗng nếu không thấy dấu hiệu nào

Đây là lớp luật, chạy độc lập với mô hình phân loại: không đổi nhãn hay xác suất, và KHÔNG giải thích vì sao mô hình
chọn nhãn đó. Dấu hiệu cũng không phải kết luận: trên train, khoảng 35% tin CLEAN có ít nhất một nhóm từ khóa.

- Nhóm từ khóa lấy nguyên từ src/features/risk.py (spec v1); chữ bị che giấu lấy từ src/features/obfuscation.py, bỏ
  loại `styled` (thường chỉ để làm nổi tiêu đề) và `inserted_chars` (cần từ vựng học trên train).
- `no_company`, `no_salary` nói về VĂN BẢN, không nói về nhà tuyển dụng: chỉ bật khi không có từ nào về công ty, cửa
  hàng... hoặc về lương. Không dùng các cột missing_* của risk.py, vì chúng chỉ có nghĩa với dạng có cấu trúc.
- `high_salary`: lương tháng ghi trong văn bản cao hơn HIGH_SALARY.

Câu trích luôn là một đoạn nguyên văn của văn bản người dùng nhập. Không ghi log, không lưu. Khuyến nghị và nguồn nằm ở
app/advice.yaml; bảng cho người đọc ở docs/explanation_advice.md, tạo bằng `python -m app.explain`.
"""
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import yaml

from src.features.obfuscation import detect
from src.features.risk import find_matches, fold, sentence_spans

ADVICE_FILE = Path(__file__).with_name("advice.yaml")
DOC_FILE = Path(__file__).resolve().parents[1] / "docs/explanation_advice.md"
MAX_QUOTES = 3              # số câu trích tối đa cho mỗi dấu hiệu
MAX_QUOTE_CHARS = 180       # câu dài hơn (hay gặp ở văn bản OCR) thì cắt quanh chỗ khớp
MAX_SALARY = 500.0          # triệu đồng/tháng: cao hơn thì coi là gõ nhầm, như PLAUSIBLE_RANGE của salary.py
HIGH_SALARY = 30.0          # triệu đồng/tháng: phân vị 95 của lương tối đa trên train (tin có lương đọc được)
OBFUSCATION_TYPES = ("contact_spelling", "split_digits", "number_words", "homoglyph")

# Mọi mẫu dưới đây so trên bản gấp của risk.fold(): chữ thường, không dấu.
ORG_RE = re.compile(r"""\b(?:cong\ t[yi]|cty|tnhh|co\ phan|doanh\ nghiep|tap\ doan|group|corp|company|jsc|ltd|ngan\ hang
    |benh\ vien|phong\ kham|truong|trung\ tam|nha\ hang|khach\ san|quan|cafe|ca\ phe|coffee|tiem|cua\ hang|shop|showroom
    |sieu\ thi|xuong|nha\ may|co\ so|chi\ nhanh|van\ phong|spa|salon|studio|kho|resort|homestay|hop\ tac\ xa|agency)\b""",
                    re.VERBOSE)
# Từ một tiếng của ORG_RE dễ trùng từ khác khi bỏ dấu ("quận", "quản lý", "môi trường", "khó"): phải đúng dấu mới tính.
# Viết không dấu ("quan") chỉ tính khi cả văn bản không có dấu, hoặc khi đi liền tên món ("quan com").
AMBIGUOUS_ORG = {"quan": "quán", "truong": "trường", "tiem": "tiệm", "xuong": "xưởng", "kho": "kho"}
NOT_SCHOOL_AFTER_RE = re.compile(r"\s+hop\b")                    # trường hợp
NOT_SCHOOL_RE = re.compile(r"\b(?:thi|moi|hien|cong)\s+$")       # thị trường, môi trường, hiện trường, công trường
EATERY_RE = re.compile(r"\s+(?:an|com|nuoc|nhau|cafe|ca\ phe|bun|pho|lau|tra)\b")
_PAY = r"(?:luong|thu\ nhap|salary|income|lcb)"
# Giới hạn độ dài và chỉ bắt đầu ở đầu dãy số: "1,1,1,..." dài 50.000 ký tự từng làm regex chạy 15 giây
_NUM = r"(?<!\d)(?<!\d[.,])\d{1,12}(?:[.,]\d{1,12}){0,4}"
_UNIT = r"(?:trieu|tr|cu|k|nghin|ngan|vnd|dong|d|usd)"
PAY_RE = re.compile(rf"\b{_PAY}\b|\b{_NUM}\ ?{_UNIT}\b", re.VERBOSE)
# "lương 8-10 triệu", "thu nhập lên đến 50tr", "lương: 35.000.000đ": số đầu tiên đứng sau từ chỉ lương không quá 25 ký
# tự, không qua dấu phẩy và không qua các từ chỉ khoản tiền khác (thưởng, vốn, doanh số, phạt, phí)
AMOUNT_RE = re.compile(rf"""\b{_PAY}\b (?:(?!thuong|von|doanh|phat|phi\ )[^\d|\n,;]){{0,25}}
    (?P<lo>{_NUM}) (?:\ ?(?P<unit_lo>{_UNIT})\b)?
    (?:\ ?(?:-|–|den|toi)\ ?(?P<hi>{_NUM}) (?:\ ?(?P<unit_hi>{_UNIT})\b)?)?
    (?!\w) (?=(?P<after>.{{0,12}}))""", re.VERBOSE)
NOT_MONTHLY_RE = re.compile(r"^\s*(?:vnd|dong|d)?\s*(?:/|mot|moi|1)?\s*(?:nam|year|gio|h|ngay|ca|tuan|buoi|don|san\ pham)\b")

# risk.py chỉ nhận phủ định viết đủ ("không thu phí"). Tin thật hay viết tắt ("ko thu phí", "K THU PHÍ"), và trong tin môi
# giới thì người đặt cọc là khách hàng. Lọc thêm ở đây, không sửa risk.py vì số liệu trong báo cáo dùng bản đó.
_NO = r"(?<![\d.,])(?<!\d\ )\b(?:khong|ko|k|kg|kh|khg|hok|(?<!hoa\ )hong)\b"
# Phủ định chỉ nối qua dấu phẩy khi trước dấu phẩy có phí, cọc, tiền: "không thu phí, đặt cọc" là phủ định cả hai,
# còn "Ko cần, đóng phí 200k" thì không. Viết đủ "không" thì risk.py đã loại từ trước, kể cả qua dấu phẩy (giới hạn đã biết).
NOT_FEE_RE = re.compile(rf"""{_NO}[^|.!?\n,]{{0,12}}$
    |{_NO}(?=[^|.!?\n,]{{0,12}}\b(?:phi|coc|tien)\b)[^|.!?\n]{{0,12}}$
    |\bkhach(?:\ hang)?\b[^|.!?\n,]{{0,12}}$                                 # khách (hàng) đặt cọc
    |\b(?:dan\ khach|hoa\ hong[^|.!?\n,]{{0,12}}\ khi)\b[^|.!?\n]{{0,12}}$       # dẫn khách xem nhà, đặt cọc; hoa hồng ngay khi đặt cọc
    |{_NO}\s+(?:thu|yeu\ cau|phai|bat)\s+(?:(?:bat\ k[yi]|bat\ cu|them|cac|khoan|loai|chi|ung\ vien|nguoi\ lao\ dong
        |nhan\ vien)\s+)*$                                                   # không thu bất kỳ khoản phí...
    |\b(?:cong\ ty\ (?:se\ )?chi\ tra|ho\ tro|tai\ tro)\s+(?:(?:toan\ bo|100%|cac|moi|tat\ ca|mot\ phan)\s+)*(?:chi\s+)?$
    """, re.VERBOSE)
PAID_BY_TRANSFER_RE = re.compile(r"\bluong\b[^|.!?\n,]{0,20}$")     # "trả lương bằng chuyển khoản trước ngày 10"
NOT_KEPT_RE = re.compile(rf"{_NO}[^|.!?\n,]{{0,12}}$", re.VERBOSE)    # "không giữ CCCD"
COMMENT_RE = re.compile(r"\s+(?:so\ dien\ thoai|sdt|so\ dt|ben\ duoi|duoi|de\ (?:duoc|nhan|biet))\b")    # "cmt sđt": bình luận
WINDOW = 60                 # số ký tự đứng trước chỗ khớp được đem kiểm tra
# "lượng" và "lương" trùng nhau khi bỏ dấu; viết không dấu thì dựa vào từ đứng trước
QUANTITY_RE = re.compile(r"\b(?:so|chat|khoi|nang|san|dung|trong|luu)\s+$")


class Signal(NamedTuple):
    signal: str             # khóa trong app/advice.yaml
    title: str
    quotes: list            # các đoạn nguyên văn; rỗng với dấu hiệu "không thấy..."
    advice: str
    source: str
    url: str


@lru_cache
def load_advice() -> dict[str, dict]:
    return yaml.safe_load(ADVICE_FILE.read_text(encoding="utf-8"))["signals"]


def _monthly_millions(num: str, unit: str | None) -> float | None:
    """Số tiền đổi ra triệu đồng; None nếu không đọc được chắc chắn."""
    digits = re.sub(r"\D", "", num)
    if digits.startswith("0") and len(digits) >= 7:         # số điện thoại
        return None
    if len(digits) >= 7:                        # viết đủ số đồng; đơn vị đi kèm nếu có thường là gõ nhầm ("7.500.000tr")
        value = int(digits) / 1e6
    elif unit in ("k", "nghin", "ngan"):
        value = int(digits) / 1e3
    elif unit in ("trieu", "tr", "cu") and re.fullmatch(r"\d+(?:[.,]\d+)?", num):
        value = float(num.replace(",", "."))
    else:
        return None
    return value if value <= MAX_SALARY else None


def _names_employer(text: str, folded: str, pos: list[int]) -> bool:
    """Văn bản có nhắc tới công ty, cửa hàng, trường học... không (không cần là tên riêng)."""
    plain = None
    for m in ORG_RE.finditer(folded):
        right = AMBIGUOUS_ORG.get(m.group())
        if right is None:
            return True
        if m.group() == "truong" and (NOT_SCHOOL_RE.search(folded[max(0, m.start() - 8):m.start()])
                                      or NOT_SCHOOL_AFTER_RE.match(folded, m.end())):
            continue
        word = _word(text, pos[m.start()], pos[m.end() - 1] + 1)
        if word == right:
            return True
        if word == m.group():
            if plain is None:
                plain = not re.search(r"[đĐ\u0300-\u036f]", unicodedata.normalize("NFD", text))
            if plain or (word == "quan" and EATERY_RE.match(folded, m.end())):
                return True
    return False


def _word(text: str, start: int, end: int) -> str:
    """Đoạn gốc ở dạng chữ thường, còn dấu, đã đổi chữ kiểu về chữ thường."""
    return unicodedata.normalize("NFKC", text[start:_end(text, end)]).lower()


def _is_false_alarm(text: str, m) -> bool:
    """Chỗ khớp của risk.py không nên hiện cho người dùng: câu phủ định, nghĩa khác, hoặc do nơi tuyển trả."""
    before = fold(text[max(0, m.start - WINDOW):m.start])[0]
    found = fold(text[m.start:m.end])[0]
    if m.feature == "fee_request":
        return bool(NOT_FEE_RE.search(before)
                    or (found.startswith("chuyen khoan") and PAID_BY_TRANSFER_RE.search(before)))
    if m.feature == "doc_original":
        if found == "the chap" and _word(text, m.start, m.end) not in ("thế chấp", "the chap"):     # "có thể chấp nhận"
            return True
        return bool(NOT_KEPT_RE.search(before))
    return m.feature == "doc_request" and found == "cmt" and bool(COMMENT_RE.match(fold(text[m.end:m.end + 30])[0]))


def _hide_quantity(text: str, folded: str, pos: list[int]) -> str:
    """Bản gấp trong đó "lượng" (số lượng, chất lượng) bị che để không đọc nhầm thành "lương". Giữ nguyên độ dài."""
    def sub(m):
        marks = unicodedata.normalize("NFD", _word(text, pos[m.start()], pos[m.end() - 1] + 1))
        quantity = "\u0323" in marks or (marks == "luong" and QUANTITY_RE.search(folded[max(0, m.start() - 8):m.start()]))
        return "#####" if quantity else m.group()
    return re.sub(r"\bluong\b", sub, folded)


def _end(text: str, end: int) -> int:
    """Nới `end` qua các dấu ghép đứng ngay sau (văn bản NFD)."""
    while end < len(text) and unicodedata.combining(text[end]):
        end += 1
    return end


def _high_salary(folded: str) -> list[tuple[int, int]]:
    out = []
    for m in AMOUNT_RE.finditer(folded):
        value = _monthly_millions(m["hi"] or m["lo"], m["unit_hi"] or m["unit_lo"])
        if value is not None and value > HIGH_SALARY and not NOT_MONTHLY_RE.match(m["after"]):
            out.append(m.span())
    return out


def _quote(text: str, sentences: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    """Câu chứa chỗ khớp; câu quá dài thì lấy một cửa sổ quanh chỗ khớp, cắt ở khoảng trắng."""
    s, e = next(((s, e) for s, e in sentences if s <= start < e), (start, end))
    if e - s > MAX_QUOTE_CHARS:
        pad = max(0, (MAX_QUOTE_CHARS - (end - start)) // 2)
        lo, hi = max(s, start - pad), min(e, end + pad)
        if lo > s:
            lo = next((i + 1 for i in range(lo, start) if text[i].isspace()), start)
        if hi < e:
            hi = next((i for i in range(hi, min(end, e), -1) if text[i - 1].isspace()), min(end, e))
        s, e = lo, hi
    while s < e and text[e - 1].isspace():
        e -= 1
    return s, e


def explain(text: str) -> list[Signal]:
    """Các dấu hiệu nên tự kiểm tra, theo thứ tự trong app/advice.yaml. Mỗi dấu hiệu một mục."""
    folded, pos = fold(text)
    if not re.search(r"\w", folded):
        return []
    spans: dict[str, list[tuple[int, int]]] = {}
    originals = []
    for m in find_matches(text):
        if m.feature == "doc_original":
            originals.append((m.start, m.end))
        if not _is_false_alarm(text, m):
            spans.setdefault(m.feature, []).append((m.start, m.end))
    # Câu đã nói tới giữ giấy tờ gốc (kể cả "không giữ CCCD") thì không nhắc lại ở mục giấy tờ thường
    if "doc_request" in spans:
        rest = [a for a in spans["doc_request"] if not any(a[0] < b[1] and b[0] < a[1] for b in originals)]
        spans["doc_request"] = rest
    for kind, piece in detect(text, frozenset()):
        at = text.find(piece)               # detect() chuẩn hóa NFC nên có thể không tìm thấy; khi đó bỏ qua câu trích
        if kind in OBFUSCATION_TYPES and at >= 0:
            spans.setdefault("obfuscation", []).append((at, at + len(piece)))
    pay = _hide_quantity(text, folded, pos)
    spans["high_salary"] = [(pos[a], pos[b - 1] + 1) for a, b in _high_salary(pay)]

    sentences, out = sentence_spans(text), []
    absent = {"no_company": not _names_employer(text, folded, pos), "no_salary": not PAY_RE.search(pay)}
    for key, a in load_advice().items():
        quotes = []
        for start, end in sorted(spans.get(key, [])):
            s, e = _quote(text, sentences, start, end)
            if text[s:e] not in quotes:
                quotes.append(text[s:e])
        if quotes or absent.get(key):
            out.append(Signal(key, a["title"], quotes[:MAX_QUOTES], a["advice"], a["source"], a["url"]))
    return out


def advice_table() -> str:
    """Bảng khuyến nghị cho docs/, sinh từ app/advice.yaml để hai nơi không lệch nhau."""
    lines = ["# Bảng khuyến nghị của lớp giải thích", "",
             "Sinh tự động từ `app/advice.yaml` bằng `python -m app.explain`; không sửa tay. Các mục là gợi ý để người dùng tự "
             "kiểm tra, không phải kết luận về tin hay nhà tuyển dụng.", "",
             "| Khóa | Hiện trên app | Khuyến nghị | Nguồn | Căn cứ và giới hạn |", "|---|---|---|---|---|"]
    lines += [f"| `{k}` | {a['title']} | {a['advice']} | [{a['source']}]({a['url']}) | {a['basis']} |"
              for k, a in load_advice().items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    DOC_FILE.write_text(advice_table(), encoding="utf-8")
    print(f"wrote {DOC_FILE}")
