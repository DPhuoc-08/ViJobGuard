"""Đầu vào sinh tự động cho ca kiểm app (#219, A4): ảnh PNG gửi dạng byte thô tới POST /ocr.

Không dùng Pillow cho bốn ca kiểm chính: PNG được ghi tay bằng zlib để script QA không cần thêm thư viện.
Ảnh sinh ra chỉ có nền trắng hoặc chữ mẫu tự viết, không lấy từ ViReCAX.

Các loại `kind` dùng trong `qa/app_cases.yaml` (khóa `upload`):
  blank_png        ảnh 800x600 trắng, đúng định dạng nhưng không có chữ
  huge_pixels_png  ảnh 6000x6000 (36 triệu điểm ảnh, vượt giới hạn 25 triệu của src.ocr) nhưng chỉ vài KB
  oversized_bytes  PNG hợp lệ kèm chunk đệm, tổng > 20 MiB (vượt giới hạn dung lượng của src.ocr)
  not_image        chữ thường đặt tên .png (sai định dạng)
"""
from __future__ import annotations

import io
import struct
import zlib

OVERSIZED_BYTES = 21 * 1024 * 1024      # src.ocr từ chối ảnh mã hóa > 20 MiB
SAMPLE_OCR_TEXT = (
    "Tuyển nhân viên bán hàng tại cửa hàng ở Quận 3.\n"
    "Lương 8-10 triệu/tháng, làm giờ hành chính, có BHXH.\n"
    "Nộp hồ sơ trực tiếp tại cửa hàng, không thu phí."
)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def png(width: int, height: int, *, bit_depth: int = 8, pad_to: int = 0) -> bytes:
    """PNG xám, toàn màu trắng. bit_depth 1 cho ảnh rất lớn mà ít byte. pad_to > 0: thêm chunk
    phụ (bộ giải mã bỏ qua) để file đạt ít nhất pad_to byte."""
    if bit_depth not in (1, 8):
        raise ValueError("bit_depth must be 1 or 8")
    row = b"\x00" + b"\xff" * ((width * bit_depth + 7) // 8)       # filter 0 + một hàng trắng
    comp = zlib.compressobj(9)
    idat = b"".join(comp.compress(row) for _ in range(height)) + comp.flush()
    head = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, bit_depth, 0, 0, 0, 0))
    body = _chunk(b"IDAT", idat)
    tail = _chunk(b"IEND", b"")
    size = len(head) + len(body) + len(tail)
    if pad_to > size:
        body = _chunk(b"vjPd", b"\x00" * (pad_to - size - 12)) + body   # chunk phụ (chữ đầu thường)
    return head + body + tail


def make_file(kind: str) -> tuple[str, bytes, str]:
    """Trả về (tên file, nội dung byte thô, content-type) cho một loại ca kiểm ảnh."""
    if kind == "blank_png":
        return "blank.png", png(800, 600), "application/octet-stream"
    if kind == "huge_pixels_png":
        return "huge.png", png(6000, 6000, bit_depth=1), "application/octet-stream"
    if kind == "oversized_bytes":
        return "oversized.png", png(100, 100, pad_to=OVERSIZED_BYTES), "application/octet-stream"
    if kind == "not_image":
        return "not_image.png", b"this is plain text, not an image\n", "application/octet-stream"
    raise ValueError(f"unknown upload kind {kind!r}")


def sample_text_png(text: str = SAMPLE_OCR_TEXT, width: int = 900, height: int = 260) -> bytes | None:
    """Ảnh PNG có chữ mẫu tự viết (không lấy ViReCAX) để đo cả bước nhận dạng OCR; trả None nếu thiếu Pillow."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None
    font = None
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "C:/Windows/Fonts/arial.ttf"):
        try:
            font = ImageFont.truetype(name, 26)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.multiline_text((32, 32), text, fill="black", font=font, spacing=16)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
