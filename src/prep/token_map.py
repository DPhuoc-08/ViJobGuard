"""Ánh xạ token PhoBERT ↔ ký tự của văn bản P0 (#29, #30).

PhoBERT đọc văn bản đã tách từ ("nhân_viên"), phân cách trường bằng `</s>`; baseline và luật rủi ro đọc văn bản P0, phân
cách bằng `|`. Ngoài khoảng trắng, dấu `_` và dấu phân cách, VnCoreNLP chỉ đổi chỗ đặt dấu ("hóa" → "hoá") và thay ký tự ngoài BMP
(chữ kiểu) bằng một ký tự khác, đều giữ nguyên số ký tự. Vì vậy đếm ký tự còn lại ("ký tự đặc") là đổi được vị trí từ bản
này sang bản kia. align() kiểm điều đó cho từng tin và báo lỗi nếu hai bản không khớp.

Vị trí token tính như B4 (#28): `<s>` ở vị trí 0, các token nội dung từ vị trí 1. Khi cắt ở MAX_LEN = 256, chỉ token ở vị
trí 0..254 được giữ rồi thêm `</s>`, tức 254 token nội dung.
"""
import re

import numpy as np

from src.features.risk import fold
from src.models.phobert_data import MAX_LEN, get_tokenizer

KEPT = MAX_LEN - 2              # số token nội dung còn lại sau khi cắt (trừ <s> và </s>)
SKIP_RE = re.compile(r"[\s_\x00-\x1f\x7f]+")
WORD_RE = re.compile(r"\S+")


def solid(text: str) -> str:
    """Văn bản P0 bỏ khoảng trắng, `_` và ký tự điều khiển (VnCoreNLP cũng bỏ)."""
    return SKIP_RE.sub("", text)


def token_ends(segmented: str, tokenize=None) -> tuple[str, np.ndarray]:
    """(ký tự đặc của văn bản đã tách từ, vị trí ký tự đặc kết thúc của từng token nội dung)."""
    tokenize = tokenize or get_tokenizer().tokenize
    out, ends, n = [], [], 0
    for word in segmented.split():
        for piece in (["|"] if word == "</s>" else tokenize(word)):
            chars = solid(piece[:-2] if piece.endswith("@@") else piece)
            out.append(chars)
            n += len(chars)
            ends.append(n)
    return "".join(out), np.array(ends, dtype=int)


def same_chars(a: str, b: str) -> bool:
    """Cùng số ký tự và cùng chữ cái khi bỏ dấu; bỏ qua ký tự ngoài BMP và "|" có sẵn đã đổi thành "/"."""
    if len(a) != len(b):
        return False
    return all(x == y or ord(x) > 0xFFFF or (x, y) == ("|", "/") or fold(x)[0] == fold(y)[0] for x, y in zip(a, b))


def align(text: str, segmented: str, tokenize=None) -> np.ndarray:
    """token_ends của `segmented`, sau khi kiểm rằng nó cùng ký tự đặc với văn bản P0 `text`."""
    chars, ends = token_ends(segmented, tokenize)
    if not same_chars(solid(text), chars):
        raise ValueError("segmented text does not match the P0 text")
    return ends


def token_position(ends: np.ndarray, n_solid: int) -> int:
    """Vị trí (tính cả <s>) của token chứa ký tự đặc thứ n_solid (đếm từ 0)."""
    return int(np.searchsorted(ends, n_solid, side="right")) + 1


def keep_words(text: str, spans: list[tuple[int, int]]) -> str:
    """Các từ (cách nhau bởi khoảng trắng) của `text` nằm trọn trong một khoảng [a, b) ký tự đặc."""
    kept, n = [], 0
    for m in WORD_RE.finditer(text):
        size = len(solid(m.group()))
        if any(a <= n and n + size <= b for a, b in spans):
            kept.append(m.group())
        n += size
    return " ".join(kept)


def cut(text: str, ends: np.ndarray, head: int = KEPT, tail: int = 0) -> str:
    """Văn bản P0 còn lại khi chỉ giữ `head` token nội dung đầu và `tail` token cuối. Đủ ngắn thì trả nguyên văn."""
    if len(ends) <= head + tail:
        return text
    spans = [(0, int(ends[head - 1]))]
    if tail:
        spans.append((int(ends[-tail - 1]), int(ends[-1])))
    return keep_words(text, spans)
