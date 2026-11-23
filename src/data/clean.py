"""Làm sạch dữ liệu theo pipeline P0 (plan-to-w6.md, mục 2.1).

Hai tầng:
- clean_value(): làm sạch nền cho từng trường — sửa lỗi mã che bị chèn giữa các ký tự,
  bỏ thẻ HTML, NFC, gộp khoảng trắng. Áp dụng cho mọi thứ.
- normalize_p0(): chuẩn hóa kiểu ViReCAX trên văn bản đã ghép — bỏ emoji, chữ thường.
  Giữ số, ký tự đặc biệt ("20h/1 tuần") và stopword.

preprocess(df) thêm 3 cột văn bản:
- text_orig: build_text() trên dữ liệu gốc, để đối chiếu.
- text_base: sau làm sạch nền; còn chữ hoa, emoji, chữ kiểu 𝐊𝐇 → cho risk.py, obfuscation.py.
- text:      P0 → cho baseline và PhoBERT.

    python -m src.data.clean     # in thống kê làm sạch
"""
import html
import re
import unicodedata

import pandas as pd

from src.data.text import DEFAULT_ORDER, build_texts

# Chỉ bỏ thẻ HTML thật. Không dùng <[^>]+> vì dữ liệu có mã che "<XXX>" và giá trị "< 1 năm".
_BLOCK_TAGS = r"br|div|p|li|tr|h[1-6]|center|table|ul|ol"
_INLINE_TAGS = r"span|a|b|i|u|strong|em|font|th|td|img"
BLOCK_TAG_RE = re.compile(rf"</?(?:{_BLOCK_TAGS})\b[^<>]*>", re.IGNORECASE)
INLINE_TAG_RE = re.compile(rf"</?(?:{_INLINE_TAGS})\b[^<>]*>", re.IGNORECASE)

SPACES_RE = re.compile(r"[^\S\n]+|​")
NEWLINES_RE = re.compile(r"\s*\n\s*")
AGE_RE = re.compile(r"(\d+)\.0")

# Emoji và ký hiệu hình (☎ ✔ ➡ 👉 ✅ ...), kèm ký tự nối ZWJ, biến thể FE0F, keycap.
# Không đụng tới chữ tiếng Việt, dấu câu, ký hiệu tiền tệ.
EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF⌀-⏿☀-➿⬀-⯿"
    "︎️‍⃣\U000E0000-\U000E007F]"
)
# Chữ kiểu toán học (𝐀 𝘢 𝙰...): NFC giữ nguyên, chỉ đếm để báo cáo.
STYLED_RE = re.compile("[\U0001D400-\U0001D7FF]")


def find_interleaved_mask(s: str) -> str | None:
    """Tìm mã che bị chèn giữa từng ký tự, ví dụ "M.N1M.N.M.N M.NT..." (lỗi khi tác giả
    ẩn danh hóa, gặp ở ~6 tin). Trả về mã che, hoặc None nếu không có lỗi.

    Dấu hiệu: phần lớn đoạn giữa hai mã che là đúng một chữ cái hoặc chữ số. Nhờ vậy
    không bắt nhầm dòng trang trí ("=====", "🌺🌺🌺", "☎️☎️☎️"), lương "6.666.666",
    hay tiêu đề toàn "<XXX> <XXX>"."""
    for k in range(1, 8):
        mask = s[:k]
        if not mask.strip() or not s[k + 1:].startswith(mask):
            continue
        pieces = s.split(mask)
        one_char = sum(len(p) == 1 and p.isalnum() for p in pieces)
        if len(pieces) > 10 and one_char > 0.5 * len(pieces):
            return mask
    return None


def clean_value(s: str) -> str:
    """Làm sạch nền cho một giá trị."""
    mask = find_interleaved_mask(s)
    if mask:
        s = s.replace(mask, "")
    s = BLOCK_TAG_RE.sub("\n", s)
    s = INLINE_TAG_RE.sub(" ", s)
    s = html.unescape(s)
    s = unicodedata.normalize("NFC", s)
    s = SPACES_RE.sub(" ", s)
    s = NEWLINES_RE.sub("\n", s)
    return s.strip()


def normalize_p0(s: str) -> str:
    """Chuẩn hóa kiểu ViReCAX: bỏ emoji, chữ thường, gộp lại khoảng trắng."""
    s = EMOJI_RE.sub(" ", s).lower()
    s = SPACES_RE.sub(" ", s)
    return NEWLINES_RE.sub("\n", s).strip()


def preprocess_free_text(s: str) -> str:
    """Văn bản tự do (người dùng dán vào app, hoặc đầu ra OCR) → văn bản P0 cho mô hình.

    Không đi qua build_text(): đặt cả tin vào trường body và ghi "(trống)" cho 18 trường còn
    lại làm mô hình B8 đoán gần hết là WARNING (Macro F1 OOF trên train 0,3126, 89% dự đoán
    WARNING), vì "(trống)" là tín hiệu thiếu trường rất mạnh (plan-to-w10 v4, mục 5).
    Mọi nơi đưa văn bản tự do vào mô hình (app, predict(), RQ3 cả hai nhánh OCR và bản chép)
    phải dùng đúng hàm này.
    """
    return normalize_p0(clean_value(s))


def format_texts(df: pd.DataFrame, input_format: str = "structured", **build_kwargs) -> pd.Series:
    """Văn bản P0 của một dạng đầu vào ("structured", "page", "post"), dựng từ các trường đã làm
    sạch nền trong file split. Với "structured" kết quả trùng cột `text` của file split."""
    return build_texts(df, input_format=input_format, **build_kwargs).map(normalize_p0)


def clean_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch nền mọi trường nội dung; tuổi "18.0" → "18"."""
    out = df.copy()
    for col in DEFAULT_ORDER:
        out[col] = out[col].map(clean_value)
    for col in ("min_age", "max_age"):
        out[col] = out[col].str.replace(AGE_RE, r"\1", regex=True)
    return out


def preprocess(df: pd.DataFrame, **build_kwargs) -> pd.DataFrame:
    """Dữ liệu từ load_all() → trường đã làm sạch + text_orig, text_base, text."""
    out = clean_fields(df)
    out["text_orig"] = build_texts(df, **build_kwargs)
    out["text_base"] = build_texts(out, **build_kwargs)
    out["text"] = out["text_base"].map(normalize_p0)
    return out


if __name__ == "__main__":
    from src.data.load import load_all

    raw = load_all()
    df = preprocess(raw)
    body = raw["body"]

    def rate(mask):
        return f"{mask.sum():>5} posts | by label: {mask.groupby(raw['label']).mean().round(3).to_dict()}"

    print("Cleaning report")
    print("  HTML tags removed     ", rate(body.str.contains(BLOCK_TAG_RE) | body.str.contains(INLINE_TAG_RE)))
    print("  interleaved mask fixed", rate(raw[list(DEFAULT_ORDER)].map(find_interleaved_mask).notna().any(axis=1)))
    print("  not NFC before        ", rate(df["text_orig"] != df["text_orig"].map(lambda s: unicodedata.normalize("NFC", s))))
    print("  has emoji (removed)   ", rate(df["text_base"].str.contains(EMOJI_RE)))
    print("  has styled letters 𝐊  ", rate(df["text_base"].str.contains(STYLED_RE)))

    print("\nWords per post (whitespace split). Paper reports mean ~111 / 130 / 136 for clean / warning / seeding.")
    words = pd.DataFrame({
        "text_orig": df["text_orig"].str.split().str.len(),
        "text (P0)": df["text"].str.split().str.len(),
        "body only (P0)": df["body"].map(normalize_p0).str.split().str.len(),
    })
    print(words.groupby(raw["label"]).mean().round(0).to_string())
