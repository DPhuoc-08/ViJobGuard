"""B6 (#37): precision và recall của bộ trích xuất `risk.py` trên 50 tin train gán tay.

Quy trình (theo #37), làm theo đúng thứ tự để tránh thiên lệch:
1. `--write-sheet`: lấy ngẫu nhiên SAMPLE_SIZE tin train, seed SEED, ghi bảng gán nhãn ra data/interim/ (không lên repo).
   Bảng chỉ có văn bản `text_base` và các cột trống, **không** có đầu ra của `risk.py` và **không** có nhãn tin.
2. Người gán đọc từng tin, điền 0/1 cho 6 đặc trưng từ khóa theo định nghĩa ở docs/feature_spec.md (mục 4–9), theo
   **nghĩa** của tin chứ không theo từ khóa: 1 nếu tin có tín hiệu đó, dù viết bằng từ nào.
3. `--sheet <file đã gán>`: so với `extract_risk`, tính cho từng đặc trưng TP, FP, FN, precision = TP/(TP+FP),
   recall = TP/(TP+FN), kèm KTC Wilson 95%. Đặc trưng nhị phân hóa: có ít nhất 1 lần khớp → 1.
   Thêm precision theo từng cụm từ khớp (#34 yêu cầu cho `urgency`, `doc_request`): trong các tin mẫu có cụm đó,
   bao nhiêu tin được gán 1.

Cờ thiếu trường: giá trị đúng là "cột của trường đó rỗng", nên so trên mẫu chỉ là kiểm tra cơ học. Phần có ý nghĩa
là so với nhãn khía cạnh trên **toàn bộ train** (#37): `company_aspect = not_mentioned` và `other_aspect =
not_mentioned` (title_aspect, desc_aspect không có giá trị này). Hai định nghĩa cho mỗi khía cạnh, chọn trước khi
chạy: trường trực tiếp nhất (`company_name`; cả `min_salary` và `max_salary`) và cả nhóm trường của khía cạnh đó
(ASPECT_FIELDS trong src/data/text.py) đều trống.

File .md chỉ có số đếm, không có mã tin hay nội dung tin (thỏa thuận ViReCAX).

    python -m src.eda.extractor_accuracy --write-sheet            # bước 1
    python -m src.eda.extractor_accuracy --sheet data/interim/b6_annotation.csv   # bước 3 → B6_extractor_accuracy.md
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from src.data.dedup import INTERIM_DIR
from src.data.review import wilson
from src.data.text import ASPECT_FIELDS
from src.features.risk import KEYWORD_FEATURES, KEYWORD_RES, NEGATED_FEATURES, _negated, extract_risk, fold
from src.viz.style import FIGURES_DIR

SAMPLE_SIZE = 50
SEED = 42
SHEET_PATH = INTERIM_DIR / "b6_annotation.csv"
REPORT_PATH = FIGURES_DIR / "B6_extractor_accuracy.md"
SHEET_COLS = ("row", "recruitment_id", "text_base") + KEYWORD_FEATURES + ("note",)

# Nhãn khía cạnh ↔ cờ thiếu trường: (tên dòng, cột khía cạnh, các trường phải cùng trống)
ASPECT_CHECKS = (
    ("company_name empty", "company_aspect", ("company_name",)),
    ("all COMPANY fields empty", "company_aspect", ASPECT_FIELDS["COMPANY"]),
    ("min_salary and max_salary empty", "other_aspect", ("min_salary", "max_salary")),
    ("all OTHER fields empty", "other_aspect", ASPECT_FIELDS["OTHER"]),
)
NOT_MENTIONED = "not_mentioned"
NOTES_HEADING = "## Nhận xét"


def draw_sample(train: pd.DataFrame, n: int = SAMPLE_SIZE, seed: int = SEED) -> pd.DataFrame:
    """n tin ngẫu nhiên của train (pandas sample, random_state=seed), giữ thứ tự lấy mẫu."""
    if len(train) < n:
        raise ValueError(f"train has {len(train)} rows, fewer than the sample size {n}")
    return train.sample(n=n, random_state=seed)


def write_sheet(sample: pd.DataFrame, path: Path = SHEET_PATH) -> Path:
    """Bảng gán nhãn: văn bản + cột trống. Không ghi đè bảng đã có (có thể đã gán)."""
    if path.exists():
        raise FileExistsError(f"{path} exists; it may already be annotated, delete it by hand to start over")
    sheet = pd.DataFrame({"row": range(1, len(sample) + 1),
                          "recruitment_id": sample["recruitment_id"].to_numpy(),
                          "text_base": sample["text_base"].to_numpy()})
    for c in KEYWORD_FEATURES + ("note",):
        sheet[c] = ""
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(path, index=False, encoding="utf-8")
    return path


def read_sheet(path: Path, sample: pd.DataFrame) -> pd.DataFrame:
    """Đọc bảng đã gán, kiểm tra đủ tin, đúng thứ tự mẫu, mọi ô là 0 hoặc 1."""
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing_cols = [c for c in ("recruitment_id",) + KEYWORD_FEATURES if c not in sheet.columns]
    if missing_cols:
        raise ValueError(f"annotation sheet lacks columns: {missing_cols}")
    if list(sheet["recruitment_id"]) != list(sample["recruitment_id"]):
        raise ValueError("annotation sheet rows do not match the seed-42 sample (ids or order differ)")
    for c in KEYWORD_FEATURES:
        bad = sheet.loc[~sheet[c].str.strip().isin(["0", "1"]), "row"].tolist()
        if bad:
            raise ValueError(f"column {c}: rows {bad} are not 0/1")
    out = sheet[["recruitment_id"]].copy()
    for c in KEYWORD_FEATURES:
        out[c] = sheet[c].str.strip().astype(int)
    out.index = sample.index
    return out


def confusion(truth: pd.Series, pred: pd.Series) -> dict:
    """TP, FP, FN, TN, precision, recall (kèm KTC Wilson 95%) cho hai dãy 0/1."""
    truth, pred = truth.astype(bool), pred.astype(bool)
    tp, fp = int((truth & pred).sum()), int((~truth & pred).sum())
    fn, tn = int((truth & ~pred).sum()), int((~truth & ~pred).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "precision_ci": wilson(tp, tp + fp),
            "recall": rec, "recall_ci": wilson(tp, tp + fn)}


def sample_accuracy(sample: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Một dòng mỗi đặc trưng từ khóa: số tin gán 1, số tin risk.py bắt, TP/FP/FN, precision, recall."""
    pred = extract_risk(sample["text_base"])
    rows = []
    for f in KEYWORD_FEATURES:
        c = confusion(truth[f], pred[f] > 0)
        rows.append({"feature": f, "annotated": int(truth[f].sum()), "extracted": int((pred[f] > 0).sum()), **c})
    return pd.DataFrame(rows)


def matched_phrases(text: str) -> dict[str, set[str]]:
    """Các cụm (dạng gấp) mà risk.py khớp trong một tin, theo đặc trưng (đã bỏ lần khớp bị phủ định)."""
    folded, _ = fold(text)
    out: dict[str, set[str]] = {}
    for name, pattern in KEYWORD_RES.items():
        for m in pattern.finditer(folded):
            if name in NEGATED_FEATURES and _negated(folded, m.start()):
                continue
            out.setdefault(name, set()).add(re.sub(r"\s+", " ", m.group()))
    return out


def phrase_precision(sample: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Với mỗi cụm khớp trong mẫu: số tin có cụm đó và số tin trong đó được gán 1 cho đặc trưng của cụm."""
    counts: dict[tuple[str, str], list[int]] = {}
    for idx, text in sample["text_base"].items():
        for f, phrases in matched_phrases(text).items():
            for p in phrases:
                c = counts.setdefault((f, p), [0, 0])
                c[0] += 1
                c[1] += int(truth.at[idx, f])
    rows = [{"feature": f, "phrase": p, "posts": n, "annotated_1": k} for (f, p), (n, k) in counts.items()]
    df = pd.DataFrame(rows, columns=["feature", "phrase", "posts", "annotated_1"])
    order = {f: i for i, f in enumerate(KEYWORD_FEATURES)}
    return (df.assign(_o=df["feature"].map(order))
              .sort_values(["_o", "posts", "phrase"], ascending=[True, False, True])
              .drop(columns="_o").reset_index(drop=True))


def aspect_agreement(train: pd.DataFrame) -> pd.DataFrame:
    """Trên toàn bộ train: cờ "các trường cùng trống" (từ risk.py) so với nhãn khía cạnh = not_mentioned."""
    feats = extract_risk(train["text_base"])
    rows = []
    for name, aspect, fields in ASPECT_CHECKS:
        pred = feats[[f"missing_{f}" for f in fields]].all(axis=1)
        truth = train[aspect] == NOT_MENTIONED
        clusters_fp = train.loc[pred & ~truth, "cluster_id"].nunique()
        clusters_fn = train.loc[~pred & truth, "cluster_id"].nunique()
        rows.append({"flag": name, "aspect": aspect, "not_mentioned": int(truth.sum()),
                     "flagged": int(pred.sum()), **confusion(truth, pred),
                     "fp_clusters": int(clusters_fp), "fn_clusters": int(clusters_fn)})
    return pd.DataFrame(rows)


def missing_flags_match(sample: pd.DataFrame) -> tuple[int, int]:
    """Số ô (tin × trường) mà cờ thiếu trường khớp với cột rỗng, trên tổng số ô của mẫu."""
    feats = extract_risk(sample["text_base"])
    fields = [f for group in ASPECT_FIELDS.values() for f in group]
    ok = sum(int((feats[f"missing_{f}"] == (sample[f].str.strip() == "").astype(int)).sum()) for f in fields)
    return ok, len(sample) * len(fields)


def _pct(x: float) -> str:
    return "–" if x != x else f"{100 * x:.1f}".replace(".", ",")


def _ci(ci: tuple[float, float]) -> str:
    lo, hi = ci
    return "–" if lo != lo else f"[{_pct(lo)}; {_pct(hi)}]"


def _int(n: int) -> str:
    """Số nguyên kiểu Việt Nam: dấu chấm ngăn hàng nghìn."""
    return f"{n:,}".replace(",", ".")


def _rate(k: int, n: int, x: float, ci: tuple[float, float]) -> str:
    """"k/n = x% [lo; hi]", hoặc "–" khi mẫu số bằng 0."""
    return "–" if n == 0 else f"{k}/{n} = {_pct(x)} {_ci(ci)}"


def render(acc: pd.DataFrame, phrases: pd.DataFrame, aspects: pd.DataFrame, flags_ok: tuple[int, int],
           n: int, notes: str = "") -> str:
    lines = [
        "# B6: Precision và recall của bộ trích xuất `risk.py` (#37)",
        "",
        f"Mẫu: {n} tin train v2, `train.sample(n={n}, random_state={SEED})`. Giá trị đúng được gán tay theo định nghĩa ở "
        "`docs/feature_spec.md` (mục 4–9), theo nghĩa của tin, **trước khi** chạy `risk.py` trên mẫu; bảng gán nhãn "
        "không có đầu ra của `risk.py` và không có nhãn tin. Một người gán. Bảng gán nằm ở "
        "`data/interim/b6_annotation.csv` (không lên repo).",
        "",
        "Đặc trưng được nhị phân hóa: `risk.py` có ít nhất 1 lần khớp thì tính là 1. Precision = TP/(TP+FP), "
        "recall = TP/(TP+FN), trong ngoặc là KTC Wilson 95% (%). Mẫu số của precision là số tin `risk.py` bắt, "
        "của recall là số tin được gán 1.",
        "",
        "## B6a. Đặc trưng từ khóa trên 50 tin",
        "",
        "| Đặc trưng | Gán 1 | `risk.py` bắt | TP | FP | FN | Precision (%) | Recall (%) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in acc.itertuples():
        lines.append(
            f"| `{r.feature}` | {r.annotated} | {r.extracted} | {r.tp} | {r.fp} | {r.fn} | "
            f"{_rate(r.tp, r.tp + r.fp, r.precision, r.precision_ci)} | "
            f"{_rate(r.tp, r.tp + r.fn, r.recall, r.recall_ci)} |")
    ok, total = flags_ok
    lines += [
        "",
        f"Cờ thiếu trường trên mẫu: {ok}/{total} ô (50 tin × 19 trường) khớp với cột rỗng. Giá trị đúng của cờ này "
        "là \"trường rỗng\", nên đây chỉ là kiểm tra cơ học; so sánh có ý nghĩa ở B6c.",
        "",
        "## B6b. Precision theo từng cụm từ khớp (trên mẫu)",
        "",
        "Mỗi dòng: số tin mẫu có cụm đó (dạng gấp, không dấu) và trong số đó bao nhiêu tin được gán 1 cho đặc trưng "
        "của cụm. Một tin có thể có nhiều cụm.",
        "",
        "| Đặc trưng | Cụm | Số tin có cụm | Gán 1 |",
        "|---|---|---|---|",
    ]
    for r in phrases.itertuples():
        lines.append(f"| `{r.feature}` | `{r.phrase}` | {r.posts} | {r.annotated_1} |")
    lines += [
        "",
        "## B6c. Cờ thiếu trường so với nhãn khía cạnh, toàn bộ train",
        "",
        f"Giá trị đúng: nhãn khía cạnh của ViReCAX bằng `{NOT_MENTIONED}`. Cờ: mọi trường trong cột \"Cờ\" đều "
        "trống (`missing_<field>` = 1). Hai định nghĩa cho mỗi khía cạnh được chọn trước khi chạy. Cột cụm: số cụm "
        "tin gần trùng (`cluster_id`) của các tin FP / FN.",
        "",
        "| Cờ | Khía cạnh | Số tin `not_mentioned` | Số tin có cờ | TP | FP (cụm) | FN (cụm) | Precision (%) | "
        "Recall (%) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in aspects.itertuples():
        lines.append(
            f"| {r.flag} | `{r.aspect}` | {_int(r.not_mentioned)} | {_int(r.flagged)} | {_int(r.tp)} | "
            f"{_int(r.fp)} ({_int(r.fp_clusters)}) | {_int(r.fn)} ({_int(r.fn_clusters)}) | "
            f"{_rate(r.tp, r.tp + r.fp, r.precision, r.precision_ci)} | "
            f"{_rate(r.tp, r.tp + r.fn, r.recall, r.recall_ci)} |")
    lines += ["", NOTES_HEADING, "", notes.strip() or "(chưa viết)", ""]
    return "\n".join(lines)


def existing_notes(path: Path = REPORT_PATH) -> str:
    """Giữ phần Nhận xét viết tay khi chạy lại."""
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    return text.split(NOTES_HEADING, 1)[1] if NOTES_HEADING in text else ""


def main(argv=None) -> None:
    from src.data.split import load_data

    ap = argparse.ArgumentParser(description="B6: precision and recall of risk.py on a hand-annotated sample.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write-sheet", action="store_true", help=f"write the blank annotation sheet to {SHEET_PATH}")
    g.add_argument("--sheet", type=Path, help="filled annotation sheet; writes B6_extractor_accuracy.md")
    args = ap.parse_args(argv)

    train = load_data("train")
    sample = draw_sample(train)
    if args.write_sheet:
        path = write_sheet(sample)
        print(f"Wrote {len(sample)} posts to {path}. Fill 0/1 per feature before running --sheet.")
        return

    truth = read_sheet(args.sheet, sample)
    acc = sample_accuracy(sample, truth)
    phrases = phrase_precision(sample, truth)
    aspects = aspect_agreement(train)
    flags_ok = missing_flags_match(sample)
    REPORT_PATH.write_text(render(acc, phrases, aspects, flags_ok, len(sample), existing_notes()), encoding="utf-8")
    cols = ["feature", "annotated", "extracted", "tp", "fp", "fn", "precision", "recall"]
    print(acc[cols].round(3).to_string(index=False))
    print()
    print(aspects[["flag", "aspect", "not_mentioned", "flagged", "tp", "fp", "fn", "precision", "recall"]]
          .round(3).to_string(index=False))
    print(f"\nmissing flags vs empty columns on the sample: {flags_ok[0]}/{flags_ok[1]}")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
