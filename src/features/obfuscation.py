"""B10 (a) (#48): phát hiện chữ bị che giấu trong `text_base`. Số liệu cho B10 (#50).

Sáu loại, mỗi loại là một luật đọc được (không học trọng số):
- contact_spelling: tên ứng dụng liên hệ viết lách để tránh bộ lọc: "z.a.l.o", "Z@lo", "za lo", "ZaL0".
  Viết bình thường ("zalo", "Zalo", "ZALO") không tính.
- inserted_chars: từng chữ cái bị chèn ký tự giữa: "T.U.Y.Ể.N", "L.ư.ơ.n.g", "N-H-Â-N". Chỉ tính khi ghép
  các chữ cái lại được một từ có nguyên âm và có trong từ vựng của **train** (ít nhất MIN_LETTERS chữ cái),
  nên tên viết tắt do tác giả che ("N.T.T", "V.T.T.N") và chữ viết tắt ("C.T.Y", "Q.L.N.S") không bị tính.
- split_digits: số tách từng chữ số "0 9 1 2 3 4 5 6 7 8", hoặc viết bằng emoji keycap "0️⃣8️⃣7️⃣…".
- number_words: số viết bằng chữ, ít nhất MIN_NUMBER_WORDS chữ số liền nhau: "không chín một…".
- homoglyph: chữ Cyrillic, Hy Lạp hoặc ký hiệu giống chữ (ɡ, Ⅼ, ℂ, chữ toàn khổ) chen trong một từ có chữ Latin
  hay chữ kiểu: "gấр" (р Cyrillic), "v𝗂ệс". Một từ toàn chữ Cyrillic không tính.
- styled: chữ kiểu toán học "𝐊 𝘢 𝙰" (khối Mathematical Alphanumeric Symbols), kể cả các chữ kiểu nằm ở
  khối Letterlike như ℎ (h nghiêng), ℂ (double-struck).

Không tính, vì đều do tác giả dữ liệu tạo ra: số điện thoại đã che sẵn ("09XXXXXX08", "0332******" không phải
chuỗi chữ số), và mã che bị chèn giữa ký tự mà `clean.py` đã bỏ khỏi `text_base` (`find_interleaved_mask`).

Từ vựng học trên train (`fit_vocabulary`), áp cho tập bất kỳ (`detect`); trong CV phải fit lại theo fold.

    python -m src.features.obfuscation                          # train → reports/progress1/figures/B10a_obfuscation.md
    python -m src.features.obfuscation --write-review data/features/obfuscation_review.csv   # 20 tin để đọc tay
    python -m src.features.obfuscation --review data/features/obfuscation_review.csv          # thêm precision
"""
import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

from src.data.load import LABELS

CATEGORIES = ("contact_spelling", "inserted_chars", "split_digits", "number_words", "homoglyph", "styled")
CATEGORY_NAMES = {
    "contact_spelling": "contact app name spelled to dodge filters (z.a.l.o, Z@lo, ZaL0)",
    "inserted_chars": "letters split by inserted characters (T.U.Y.Ể.N)",
    "split_digits": "phone digits split one by one or as keycap emoji (0 9 1 2…)",
    "number_words": "number written as words (không chín một…)",
    "homoglyph": "Cyrillic/Greek lookalike letters inside a Latin word (gấр)",
    "styled": "mathematical styled letters (𝐊, 𝘢)",
}
NOTES = (
    "- Che giấu hiếm nhưng tách nhãn: tính mọi mẫu, WARNING 4,12% và SEEDING 3,82% so với CLEAN 2,30%; "
    "không tính chữ kiểu, WARNING 1,37% so với CLEAN 0,41% (KTC Wilson không chồng nhau). Chữ kiểu chiếm "
    "217/275 tin bị gắn cờ và thường chỉ để làm nổi tiêu đề, nên báo cáo riêng dòng không tính chữ kiểu; không "
    "suy ra ý định lách bộ lọc từ các cờ này.\n"
    "- Số điện thoại viết bằng emoji keycap là mẫu phổ biến nhất ngoài chữ kiểu (37 tin; cả loại số tách chữ số "
    "là 38 tin, WARNING 0,90%); các số "
    "này không bị tác giả che như `09XXXXXX08`, nên ví dụ công bố phải che lại.\n"
    "- Precision 20/20 trên mẫu ngẫu nhiên chủ yếu đo loại chữ kiểu (17/20 tin); các loại hiếm có quá ít tin để "
    "đo riêng. Số tách từng chữ số bằng dấu cách hay dấu chấm (`0 9 1 2…`) chỉ có 1 tin trên train; 37 tin còn "
    "lại của loại này là keycap.\n"
    "- Pipeline P0 làm theo cách tiền xử lý của ViReCAX (chữ thường, bỏ emoji) giữ nguyên chữ kiểu "
    "(`𝐓𝐔𝐘𝐄̂̉𝐍` khác `tuyển`) và chữ Cyrillic (`gấр`), nên mô hình văn bản coi các từ này là token lạ; vì vậy "
    "Tuần 7 sẽ thử chuẩn hóa chữ kiểu và chữ giả về chữ Latin trước TF-IDF, thêm cờ `any_except_styled` làm "
    "đặc trưng, rồi đo ΔMacro F1 so với P0 bằng 5-fold CV (giả thuyết ghi vào registry trước khi chạy).\n"
)
MIN_COUNT = 20          # từ cần xuất hiện ít nhất chừng này lần trong train để vào từ vựng
MIN_LETTERS = 4         # inserted_chars: số chữ cái tối thiểu sau khi ghép
MIN_DIGITS = 8          # split_digits: số chữ số tối thiểu
MIN_NUMBER_WORDS = 7    # number_words: số chữ số viết bằng chữ tối thiểu

LETTER = r"[^\W\d_]"
SEPARATOR = r"[.\-_*·•/ ]"
WORD_RE = re.compile(rf"{LETTER}+")
INSERTED_RE = re.compile(rf"(?<![\w.])(?:{LETTER}{SEPARATOR}){{{MIN_LETTERS - 1},}}{LETTER}(?![\w])")
SPLIT_DIGITS_RE = re.compile(rf"(?<![\w.,])\d(?:[ .\-_·*]\d){{{MIN_DIGITS - 1},}}(?![\w])")
KEYCAP_RE = re.compile(rf"(?:\d️?⃣){{{MIN_DIGITS},}}")
_DIGIT_WORDS = ("không|khong|một|mot|hai|ba|bốn|bon|tư|năm|nam|lăm|sáu|sau|bảy|bay|tám|tam|chín|chin|linh")
NUMBER_WORDS_RE = re.compile(
    rf"(?<!\w)(?:{_DIGIT_WORDS})(?:[\s.,\-]+(?:{_DIGIT_WORDS})){{{MIN_NUMBER_WORDS - 1},}}(?!\w)", re.IGNORECASE)

CONTACT_WORDS = ("zalo", "facebook", "telegram", "viber", "messenger", "inbox")
# Chữ số hoặc ký hiệu hay được dùng thay chữ cái.
SUBSTITUTES = {"a": "a@4", "o": "o0", "i": "i1l!", "l": "l1i", "e": "e3", "b": "b8", "s": "s5$", "g": "g9"}
_CONTACT_SEP = r"[\s.\-_*·]{0,2}"


def _contact_pattern(word: str) -> re.Pattern:
    parts = [f"[{re.escape(SUBSTITUTES.get(c, c))}]" for c in word]
    return re.compile(r"(?<![\w@])" + _CONTACT_SEP.join(parts) + r"(?![\w@])", re.IGNORECASE)


CONTACT_RES = {word: _contact_pattern(word) for word in CONTACT_WORDS}


# Chữ kiểu nằm ngoài khối toán học: ℎ (h nghiêng toán học), ℂ ℝ (double-struck), ℋ (script), ℌ (black-letter).
_STYLED_LETTERLIKE = ("SCRIPT", "DOUBLE-STRUCK", "BLACK-LETTER", "PLANCK", "ITALIC")
VOWELS = set("aeiouyăâêôơư")


def _is_styled(char: str) -> bool:
    code = ord(char)
    if 0x1D400 <= code <= 0x1D7FF:
        return True
    return 0x2100 <= code <= 0x214F and any(word in unicodedata.name(char, "") for word in _STYLED_LETTERLIKE)


def _is_lookalike(char: str) -> bool:
    """Chữ thuộc hệ chữ khác Latin nhưng trông giống chữ Latin."""
    code, name = ord(char), unicodedata.name(char, "")
    if _is_styled(char):
        return False
    return ("CYRILLIC" in name or "GREEK" in name
            or 0x0250 <= code <= 0x02AF or 0x1D00 <= code <= 0x1D7F               # IPA (ɡ, ʏ), chữ hoa nhỏ (ᴜ)
            or 0x2100 <= code <= 0x218F or 0xFF21 <= code <= 0xFF5A)               # Ⅼ, chữ toàn khổ


def _has_vowel(word: str) -> bool:
    bare = unicodedata.normalize("NFD", word)
    return any(c in VOWELS for c in unicodedata.normalize("NFC", "".join(
        ch for ch in bare if not unicodedata.combining(ch) or ch in "\u0306\u0302\u031b")))


def _is_latin_letter(char: str) -> bool:
    return char.isalpha() and "LATIN" in unicodedata.name(char, "")


def fit_vocabulary(texts, min_count: int = MIN_COUNT) -> frozenset:
    """Từ (chữ thường, NFC) xuất hiện ít nhất min_count lần trong các văn bản train."""
    counts = Counter(word.lower() for text in texts
                     for word in WORD_RE.findall(unicodedata.normalize("NFC", text)))
    return frozenset(word for word, n in counts.items() if n >= min_count)


def detect(text: str, vocab) -> list:
    """Các đoạn che giấu tìm thấy trong một văn bản: [(loại, đoạn khớp)]."""
    text = unicodedata.normalize("NFC", text)
    found = []
    for word, pattern in CONTACT_RES.items():
        for match in pattern.finditer(text):
            if match.group(0).lower() != word:          # viết bình thường thì không tính
                found.append(("contact_spelling", match.group(0)))
    contact_words = set(CONTACT_WORDS)
    for match in INSERTED_RE.finditer(text):
        run = match.group(0)
        # Có ký tự chèn khác dấu cách ("N-H-Â-N V-I-Ê-N") thì dấu cách là ranh giới giữa các từ.
        pieces = run.split(" ") if re.search(r"[^\w ]", run) else [run]
        for piece in pieces:
            joined = re.sub(SEPARATOR, "", piece).lower()
            if (len(joined) >= MIN_LETTERS and joined in vocab and joined not in contact_words
                    and _has_vowel(joined)):                     # "qlns", "nvkd": viết tắt, không phải từ
                found.append(("inserted_chars", piece))
    for pattern in (SPLIT_DIGITS_RE, KEYCAP_RE):
        found += [("split_digits", match.group(0)) for match in pattern.finditer(text)]
    found += [("number_words", match.group(0)) for match in NUMBER_WORDS_RE.finditer(text)]
    for token in text.split():
        letters = [c for c in token if c.isalpha()]
        if any(_is_lookalike(c) for c in letters) and any(_is_latin_letter(c) or _is_styled(c) for c in letters):
            found.append(("homoglyph", token))
        if any(_is_styled(c) for c in token):
            found.append(("styled", token))
    return found


def flag_frame(texts, vocab) -> pd.DataFrame:
    """Mỗi tin một dòng: có loại che giấu nào (bool), và `any`."""
    rows = []
    for text in texts:
        kinds = {kind for kind, _ in detect(text, vocab)}
        rows.append({kind: kind in kinds for kind in CATEGORIES})
    flags = pd.DataFrame(rows, columns=list(CATEGORIES), index=getattr(texts, "index", None))
    flags["any"] = flags.any(axis=1)
    # Chữ kiểu thường chỉ để làm nổi tiêu đề; tách riêng để không lấn các mẫu cố ý lách bộ lọc.
    flags["any_except_styled"] = flags[[c for c in CATEGORIES if c != "styled"]].any(axis=1)
    return flags


def rate_table(flags: pd.DataFrame, labels) -> pd.DataFrame:
    """% tin có từng loại che giấu theo nhãn, kèm số tin mỗi nhãn."""
    labels = pd.Series(list(labels), index=flags.index)
    order = [label for label in LABELS if (labels == label).any()]
    table = pd.DataFrame({label: (flags[labels == label].mean() * 100).round(2) for label in order})
    table["all"] = (flags.mean() * 100).round(2)
    for label in order:
        table[f"n ({label})"] = int((labels == label).sum())
    table.index.name = "category"
    return table


def review_sample(df: pd.DataFrame, flags: pd.DataFrame, vocab, size: int = 20, seed: int = 42) -> pd.DataFrame:
    """Mẫu ngẫu nhiên các tin bị gắn cờ để đọc tay; không kèm nhãn để người đọc không bị ảnh hưởng."""
    flagged = df[flags["any"].to_numpy()]
    sample = flagged.sample(n=min(size, len(flagged)), random_state=seed)
    rows = []
    for _, row in sample.iterrows():
        text = unicodedata.normalize("NFC", row["text_base"])
        found = detect(text, vocab)
        first = text.find(found[0][1])
        rows.append({"recruitment_id": row["recruitment_id"],
                     "categories": ",".join(dict.fromkeys(kind for kind, _ in found)),
                     "matches": " | ".join(dict.fromkeys(match for _, match in found)),
                     "context": text[max(0, first - 80):first + len(found[0][1]) + 80].replace("\n", " / "),
                     "is_obfuscation": "", "note": ""})
    return pd.DataFrame(rows)


def precision_line(review: pd.DataFrame) -> str:
    answers = review["is_obfuscation"].astype(str).str.strip().str.lower()
    judged = answers.isin(["yes", "no"])
    if not judged.any():
        return "Precision: the review file has no yes/no judgements yet."
    correct = int((answers == "yes").sum())
    readers = ", ".join(sorted(set(review.get("reader", pd.Series(dtype=str)).astype(str)) - {""})) or "not recorded"
    kinds = review.loc[judged, "categories"].value_counts().to_dict()
    return (f"Precision on {int(judged.sum())} randomly sampled flagged train posts (seed 42) read by hand: "
            f"{correct}/{int(judged.sum())} = {correct / judged.sum():.0%}. Reader: {readers}. "
            f"Categories in the sample: {kinds}. A yes means the flagged span really has a pattern listed in #48; "
            "it does not judge whether the poster meant to evade a filter.")


PRECISION_HEADING = "## Precision"
NOTES_HEADING = "## Nhận xét"


def existing_precision(path: Path) -> str | None:
    """Giữ dòng Precision đã đọc tay trong B10a_obfuscation.md khi chạy lại script không có --review."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if PRECISION_HEADING not in text:
        return None
    body = text.split(PRECISION_HEADING, 1)[1]
    if NOTES_HEADING in body:
        body = body.split(NOTES_HEADING, 1)[0]
    body = body.strip()
    return body or None


def report(train: pd.DataFrame, vocab, version: str, review: pd.DataFrame | None = None,
           existing_prec: str | None = None) -> str:
    from src.eda.missing import md_table
    from src.features.salary_deviation import wilson_ci

    flags = flag_frame(train["text_base"], vocab)
    labels = train["label"]
    table = rate_table(flags, labels)
    names = {**CATEGORY_NAMES, "any": "any of the above", "any_except_styled": "any except styled letters"}
    table.index = [names[name] for name in table.index]
    table.index.name = f"% of {version} train posts"
    cell = {}
    for column, name in (("any", "any pattern"), ("any_except_styled", "any pattern except styled letters")):
        for label in LABELS:
            part = flags.loc[(labels == label).to_numpy(), column]
            low, high = wilson_ci(int(part.sum()), len(part))
            cell.setdefault(label, {})[f"{name}: % of posts"] = f"{part.mean() * 100:.2f}".replace(".", ",")
            cell[label][f"{name}: 95% CI (Wilson)"] = f"{low:.2f}–{high:.2f}".replace(".", ",")   # wilson_ci trả về %
            cell[label][f"{name}: posts"] = f"{int(part.sum())} / {len(part)}"
    cell = pd.DataFrame(cell)
    cell.index.name = "(a) obfuscated text"
    counts = flags.sum().astype(int).to_frame("train posts flagged")
    counts.index.name = "category"
    prec_text = (precision_line(review) if review is not None
                 else (existing_prec or "Precision: not measured yet."))
    parts = [f"# B10 (a): obfuscated text by label ({version}, train)\n\n",
             f"Rules in `src/features/obfuscation.py`. Vocabulary for inserted characters: {len(vocab)} words seen "
             f"at least {MIN_COUNT} times in train. Author masks (`09XXXXXX08`, `N.T.T`) and the interleaved mask "
             "removed by `clean.py` are not counted.\n\n",
             "## Cell for the B10 table\n\n", md_table(cell), "\n## By category\n\n", md_table(table), "\n",
             md_table(counts), f"\n{PRECISION_HEADING}\n\n", prec_text + "\n",
             f"\n{NOTES_HEADING}\n\n", NOTES]
    return "".join(parts)


def main(argv=None) -> int:
    from src.data.split import VERSION, load_data
    from src.viz.style import FIGURES_DIR

    parser = argparse.ArgumentParser(description="Obfuscated-text rates by label on train (B10 a).")
    parser.add_argument("--write-review", type=Path, help="Write a random sample of flagged posts to read by hand")
    parser.add_argument("--review", type=Path, help="Filled review file (is_obfuscation = yes/no) for precision")
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    train = load_data("train")
    vocab = fit_vocabulary(train["text_base"])
    if args.write_review:
        if args.write_review.exists():
            parser.error("Review file already exists; choose a new path")
        flags = flag_frame(train["text_base"], vocab)
        args.write_review.parent.mkdir(parents=True, exist_ok=True)
        review_sample(train, flags, vocab, args.size).to_csv(args.write_review, index=False, encoding="utf-8")
        print(f"Saved {args.size} flagged train posts to {args.write_review}")
        return 0
    out = args.figures_dir / "B10a_obfuscation.md"
    review = pd.read_csv(args.review, dtype=str, keep_default_na=False) if args.review else None
    text = report(train, vocab, VERSION, review, existing_prec=None if review is not None else existing_precision(out))
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
