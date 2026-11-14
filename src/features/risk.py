"""Đặc trưng rủi ro v1 (#35, #37): cờ thiếu trường và nhóm từ khóa, theo đúng `docs/feature_spec.md` v1 (#34, #37).

Đầu vào là văn bản đã ghép, cột `text_base` (quyết định 1 của spec): lúc huấn luyện đọc từ train.csv, lúc chạy app
thì tin của người dùng đi qua clean.py → build_text() → hàm ở đây. Không học gì từ dữ liệu hay từ nhãn, nên không có
bước fit và dùng được nguyên trong mọi fold CV.

Đầu ra của `extract_risk` (một dòng mỗi tin, giữ index):
- 19 cột `missing_<field>` (0/1) và `n_missing` (0–19): trường được ghi `<Tên trường>: (trống)` (spec mục 3).
  Với tin từ ảnh (`structured=False`) các cột này là NaN, vì mọi trường ngoài `body` trống do cách nhập (spec mục 1).
- 6 cột số đếm (số lần khớp): fee_request, doc_request, doc_original, offplatform_contact, urgency, promise
  (spec mục 4–9). fee_request không tính lần khớp bị phủ định ("không thu phí", "miễn phí hồ sơ").

So khớp trên bản gấp của văn bản (spec mục 2): đ → d, chữ thường, NFKD rồi bỏ mọi dấu ghép, nên một mẫu bắt được
dạng có dấu, không dấu, chữ hoa và chữ kiểu (𝐓𝐮𝐲𝐞̂̉𝐧 → tuyen). Bảng `pos` đổi vị trí trên bản gấp về `text_base`
gốc, để `risk_sentences` trả đúng vị trí ký tự (cho #29).

Chữ bị che giấu cố ý (z.a.l.o, 0 9 1 2…) không thuộc module này mà thuộc obfuscation.py (#48).

    python -m src.features.risk                      # chạy trên toàn bộ train, in số tin khớp (không tách nhãn)
    python -m src.features.risk --out data/features/risk_train.csv
"""
import argparse
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.data.text import DEFAULT_ORDER, MARKERS

SPEC_VERSION = "v1"
EMPTY = "(trống)"
SEP = " | "

# --- Cờ thiếu trường (spec mục 3), so trên text_base gốc, không gấp ------------------------------------------
MISSING_COLS = tuple(f"missing_{f}" for f in DEFAULT_ORDER)
MISSING_RES = {
    f: re.compile(rf"(?:^|{re.escape(SEP)}){re.escape(MARKERS[f])}: {re.escape(EMPTY)}(?={re.escape(SEP)}|$)")
    for f in DEFAULT_ORDER
}

# --- Nhóm từ khóa (spec mục 4–9), viết ở dạng gấp: không dấu, chữ thường -------------------------------------
# Thứ tự trong mỗi nhóm có ý nghĩa: cụm dài đứng trước cụm ngắn cùng gốc (di lam ngay trước lam ngay).
# v1 (#37, B6): thêm "<giấy tờ> goc" vào doc_original; "di/vao lam luon", "nhan viec luon", "nhan gap" vào urgency;
# bỏ "viec nhe" khỏi promise ("việc nhé" và "việc nhẹ nhàng" cùng gấp thành "viec nhe").
_DOC = r"""(?:cccd|cmnd|cmt|can\ cuoc(?:\ cong\ dan)?|chung\ minh\ (?:nhan\ dan|thu)|ho\ chieu
        |so\ ho\ khau|giay\ khai\ sinh|bang\ lai(?:\ xe)?|gplx)"""
KEYWORD_PATTERNS = {
    "fee_request": r"""
        (?:dong|nop|thu|mat|tra)\s+(?:tien\s+)?phi
        |phi\s+(?:ho\ so|dong\ phuc|dao\ tao|giu\ cho|tham\ gia|xu\ ly|moi\ gioi|gioi\ thieu)
        |le\ phi
        |(?:dat|tien|nop|dong)\s+coc|coc\s+truoc|ky\ quy
        |(?:chuyen\ khoan|nop\ tien|dong\ tien)\s+truoc""",
    "doc_request": _DOC,
    "doc_original": rf"""
        ban\ goc|giu\ (?:lai\ )?(?:giay\ to|cccd|cmnd|bang)|the\ chap
        |(?:{_DOC}|giay\ to)\ goc""",
    "offplatform_contact": r"""
        zalo|zl|telegram|tele|viber|whatsapp|messenger|inbox|ib|nhan\ tin\ (?:rieng|qua)|ket\ ban""",
    "urgency": r"""
        tuyen\ gap|can\ gap|gap\ gap|tuyen\ nhanh|di\ lam\ ngay|vao\ lam\ ngay|nhan\ viec\ ngay|lam\ ngay
        |hom\ nay|chi\ con|nhanh\ tay|so\ luong\ co\ han
        |di\ lam\ luon|vao\ lam\ luon|nhan\ viec\ luon|nhan\ gap(?!\ doi)""",
    "promise": r"""
        thu\ nhap\ thu\ dong|khong\ (?:can|mat)\ (?:bo\ )?von|viec\ nhe\ luong\ cao|luong\ khung
        |thu\ nhap\ khung|kiem\ tien\ online|lam\ giau|thu\ nhap\ (?:khong\ gioi\ han|vo\ han)""",
}
KEYWORD_FEATURES = tuple(KEYWORD_PATTERNS)
KEYWORD_RES = {name: re.compile(rf"\b(?:{p})\b", re.VERBOSE) for name, p in KEYWORD_PATTERNS.items()}

# Phủ định cho fee_request (spec mục 4): từ phủ định cách lần khớp không quá 12 ký tự, cùng câu, cùng trường.
NEGATION_RE = re.compile(r"\b(?:khong|mien|free|chua|0 ?d|0 dong)\b[^|.!?\n]{0,12}$")
NEGATION_WINDOW = 40            # số ký tự bản gấp đứng trước lần khớp được đem kiểm tra phủ định
NEGATED_FEATURES = ("fee_request",)

RISK_COLS = MISSING_COLS + ("n_missing",) + KEYWORD_FEATURES

# Ranh giới câu (spec mục 10): dấu phân cách trường " | ", xuống dòng, và . ! ? đứng trước khoảng trắng hoặc cuối
# văn bản (để "15.000.000", "TP.HCM", "zalo.me" không bị cắt giữa chừng).
SENTENCE_BREAK_RE = re.compile(rf"{re.escape(SEP)}|\n|[.!?]+(?=\s|$)")

# "_" là ký tự từ trong regex nên "_Nhận việc ngay" không có ranh giới \b; v1 gấp "_" thành dấu cách (#37).
_D = {"đ": "d", "Đ": "d", "Ð": "d", "_": " "}


class Match(NamedTuple):
    feature: str
    start: int          # vị trí trên text_base gốc
    end: int


class RiskSentence(NamedTuple):
    start: int          # vị trí ký tự trên text_base gốc, text[start:end] == sentence
    end: int
    sentence: str
    features: tuple     # tên các đặc trưng khớp trong câu, theo thứ tự KEYWORD_FEATURES, không lặp


def _check_text(text) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return text


def fold(text: str) -> tuple[str, list[int]]:
    """Bản gấp của `text` và bảng pos: pos[i] = vị trí ký tự gốc sinh ra ký tự thứ i của bản gấp."""
    out, pos = [], []
    for i, ch in enumerate(_check_text(text)):
        if ch in _D:
            out.append(_D[ch])
            pos.append(i)
            continue
        for c in unicodedata.normalize("NFKD", ch):
            if unicodedata.combining(c):
                continue
            for low in c.lower():
                if unicodedata.combining(low):
                    continue
                out.append(_D.get(low, low))
                pos.append(i)
    return "".join(out), pos


def _to_original(text: str, pos: list[int], fstart: int, fend: int) -> tuple[int, int]:
    """Đổi khoảng [fstart, fend) trên bản gấp về văn bản gốc, nới end qua các dấu ghép đứng ngay sau."""
    start, end = pos[fstart], pos[fend - 1] + 1
    while end < len(text) and unicodedata.combining(text[end]):
        end += 1
    return start, end


def _negated(folded: str, fstart: int) -> bool:
    return NEGATION_RE.search(folded[max(0, fstart - NEGATION_WINDOW):fstart]) is not None


def find_matches(text: str) -> list[Match]:
    """Mọi lần khớp từ khóa (spec mục 4–9) trong một văn bản, đã bỏ lần khớp bị phủ định, sắp theo vị trí."""
    folded, pos = fold(text)
    found = []
    for name, pattern in KEYWORD_RES.items():
        for m in pattern.finditer(folded):
            if name in NEGATED_FEATURES and _negated(folded, m.start()):
                continue
            found.append(Match(name, *_to_original(text, pos, m.start(), m.end())))
    return sorted(found, key=lambda m: (m.start, m.end, KEYWORD_FEATURES.index(m.feature)))


def missing_flags(text: str) -> dict[str, int]:
    """19 cờ thiếu trường của một văn bản (spec mục 3)."""
    _check_text(text)
    return {f"missing_{f}": int(MISSING_RES[f].search(text) is not None) for f in DEFAULT_ORDER}


def risk_features(text: str, structured: bool = True) -> dict[str, float]:
    """Mọi đặc trưng rủi ro của một tin, theo thứ tự RISK_COLS."""
    if structured:
        row = missing_flags(text)
        row["n_missing"] = sum(row.values())
    else:
        _check_text(text)
        row = dict.fromkeys(MISSING_COLS + ("n_missing",), np.nan)
    counts = dict.fromkeys(KEYWORD_FEATURES, 0)
    for m in find_matches(text):
        counts[m.feature] += 1
    row.update(counts)
    return row


def extract_risk(texts: pd.Series | Iterable[str], structured: bool = True) -> pd.DataFrame:
    """Đặc trưng rủi ro cho nhiều tin (cột `text_base`). Một dòng mỗi tin, cùng index nếu đầu vào là Series.

    structured=False: tin từ ảnh (OCR), các cột thiếu trường là NaN (spec mục 1)."""
    index = texts.index if isinstance(texts, pd.Series) else None
    rows = [risk_features(t, structured) for t in texts]
    out = pd.DataFrame(rows, columns=list(RISK_COLS), index=index)
    if structured:
        return out.astype("int64")
    out[list(KEYWORD_FEATURES)] = out[list(KEYWORD_FEATURES)].astype("int64")
    return out


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Các câu của văn bản dưới dạng (start, end) trên văn bản gốc, đã bỏ khoảng trắng hai đầu và câu rỗng.
    Dấu kết câu (. ! ?) thuộc về câu đứng trước nó."""
    _check_text(text)
    spans, start = [], 0
    for m in SENTENCE_BREAK_RE.finditer(text):
        end = m.end() if m.group()[0] in ".!?" else m.start()
        spans.append((start, end))
        start = m.end()
    spans.append((start, len(text)))
    out = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s < e:
            out.append((s, e))
    return out


def risk_sentences(text: str) -> list[RiskSentence]:
    """Các câu có ít nhất một tín hiệu từ khóa (spec mục 10), theo thứ tự trong văn bản.

    Mỗi câu kèm (start, end) trên `text_base` gốc, nội dung câu và tên các đặc trưng khớp. Một câu không vượt qua
    ranh giới trường " | ". Lần khớp thuộc câu chứa ký tự đầu của nó. Cờ thiếu trường không tạo câu."""
    matches = find_matches(text)
    if not matches:
        return []
    out = []
    for s, e in sentence_spans(text):
        names = {m.feature for m in matches if s <= m.start < e}
        if names:
            feats = tuple(f for f in KEYWORD_FEATURES if f in names)
            out.append(RiskSentence(s, e, text[s:e], feats))
    return out


def summary(features: pd.DataFrame) -> pd.DataFrame:
    """Số tin có ít nhất một lần khớp và tổng số lần khớp của mỗi đặc trưng từ khóa (không tách nhãn)."""
    n = len(features)
    rows = []
    for f in KEYWORD_FEATURES:
        posts = int((features[f] > 0).sum())
        rows.append({"feature": f, "posts": posts, "pct": round(100 * posts / n, 1) if n else np.nan,
                     "matches": int(features[f].sum())})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    from src.data.split import load_data

    ap = argparse.ArgumentParser(description=f"Extract risk features (risk.py {SPEC_VERSION}, spec {SPEC_VERSION}) on train.")
    ap.add_argument("--split", default="train", choices=["train"],
                    help="only train: risk features are checked on train, never on val/test")
    ap.add_argument("--out", type=Path, default=None,
                    help="optional CSV of features (keep it under data/, which is gitignored)")
    args = ap.parse_args(argv)

    df = load_data(args.split)
    feats = extract_risk(df["text_base"])
    n_sent = sum(len(risk_sentences(t)) for t in df["text_base"])

    # Cờ thiếu trường phải khớp đúng với cột rỗng (spec mục 3).
    mismatch = {c: int((feats[f"missing_{c}"] != (df[c].str.strip() == "").astype(int)).sum())
                for c in DEFAULT_ORDER}
    bad = {c: k for c, k in mismatch.items() if k}

    print(f"risk.py {SPEC_VERSION} (spec {SPEC_VERSION}) on {args.split}: {len(df)} posts, {feats.shape[1]} columns")
    print(f"missing flags vs empty columns: {'all match' if not bad else f'MISMATCH {bad}'}")
    print(f"n_missing: mean {feats['n_missing'].mean():.2f}, max {feats['n_missing'].max()}")
    print(f"risk sentences: {n_sent} in total, "
          f"{int((feats[list(KEYWORD_FEATURES)].sum(axis=1) > 0).sum())} posts with at least one")
    print("\nPosts with at least one match (labels not used, denominator = all posts in the split):")
    print(summary(feats).to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        feats.insert(0, "recruitment_id", df["recruitment_id"])
        feats.to_csv(args.out, index=False)
        print(f"\nWrote {args.out}")
    if bad:
        raise SystemExit("missing flags do not match empty columns")


if __name__ == "__main__":
    main()
