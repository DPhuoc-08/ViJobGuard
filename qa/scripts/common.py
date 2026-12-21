"""Hàm dùng chung cho các script QA (không dùng LLM).

- Đường dẫn: REPO là thư mục repo ViJobGuard; PRIVATE là ../qa-private (kết quả chấm, bản sao có lỗi cài),
  nằm ngoài repo nên không bao giờ bị commit.
- Đọc văn bản: .md/.txt/.tex đọc thẳng; .pdf trích chữ bằng PDFKit qua osascript (macOS, không cần poppler).
- Số: đọc số kiểu Việt Nam trong báo cáo (8.437 ; 0,6548) và số kiểu Anh trong bảng .md/.csv (0.6548).
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PRIVATE = Path(os.environ.get("VIJOBGUARD_QA_PRIVATE", REPO.parent / "qa-private"))
PDF_JS = Path(__file__).with_name("pdf_text.js")


def load_text(path: str | Path) -> str:
    """Trả về chữ của tài liệu. PDF được trích bằng PDFKit; định dạng khác đọc UTF-8."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        out = subprocess.run(["osascript", "-l", "JavaScript", str(PDF_JS), str(p.resolve())],
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(f"PDF text extraction failed for {p}: {out.stderr.strip()}")
        return out.stdout
    return p.read_text(encoding="utf-8")


def norm(s: str) -> str:
    """Chuẩn hóa để so trích dẫn: NFC, nháy/gạch thống nhất, gộp khoảng trắng, chữ thường."""
    import unicodedata
    s = unicodedata.normalize("NFC", s)
    s = s.replace(" ", " ").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[–—‑−]", "-", s)
    s = s.replace("|", " ").replace("\t", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


# ---------------------------------------------------------------- số
@dataclass(frozen=True)
class Num:
    value: Decimal      # giá trị đã đọc
    decimals: int       # số chữ số thập phân như được viết (để so sau làm tròn)
    raw: str            # chuỗi gốc
    pos: int            # vị trí ký tự trong văn bản


_TOKEN = re.compile(r"(?<![\w/:])[-−]?\d+(?:[.,]\d+)*(?![\w/])")


def parse_vn_number(tok: str) -> tuple[Decimal, int] | None:
    """Đọc một số kiểu Việt Nam. Trả None nếu không phải số (số mục '3.5.1', phiên bản…).

    Quy ước: có dấu phẩy → phẩy là thập phân, chấm là hàng nghìn. Chỉ có dấu chấm → là hàng nghìn khi mọi nhóm sau
    dấu chấm đúng 3 chữ số; nếu không thì không phải số Việt (số mục hoặc số kiểu Anh, để wording_check xử lý).
    """
    t = tok.replace("−", "-")
    neg = t.startswith("-")
    t = t.lstrip("-")
    if "," in t:
        if t.count(",") > 1:
            return None
        intpart, frac = t.split(",")
        groups = intpart.split(".")
        if len(groups) > 1 and not all(len(g) == 3 for g in groups[1:]):
            return None
        s, d = "".join(groups) + "." + frac, len(frac)
    elif "." in t:
        groups = t.split(".")
        if not all(len(g) == 3 for g in groups[1:]):
            return None
        s, d = "".join(groups), 0
    else:
        s, d = t, 0
    try:
        v = Decimal(s)
    except InvalidOperation:
        return None
    return (-v if neg else v), d


def parse_en_number(tok: str) -> tuple[Decimal, int] | None:
    """Đọc số trong bảng .md/.csv: kiểu Anh '0.6548', '8,437', '24.81' và số thập phân kiểu Việt '30,4', '0,338'.

    Dấu phẩy chỉ được đọc là dấu thập phân khi không thể là dấu nghìn: phần sau không đủ đúng 3 chữ số, hoặc phần
    nguyên là 0. '8,437' vẫn là 8437.
    """
    t = tok.strip().replace("−", "-").rstrip("%")
    if re.fullmatch(r"-?(\d+,(\d{1,2}|\d{4,})|0,\d+)", t):
        t = t.replace(",", ".")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", t):
        t = t.replace(",", "")
    if not re.fullmatch(r"-?\d+(\.\d+)?", t):
        return None
    d = len(t.split(".")[1]) if "." in t else 0
    return Decimal(t), d


def numbers_in_vn_text(text: str) -> list[Num]:
    out = []
    for m in _TOKEN.finditer(text):
        r = parse_vn_number(m.group(0))
        if r is not None:
            out.append(Num(r[0], r[1], m.group(0), m.start()))
    return out


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def git_state() -> dict:
    return {"sha": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
