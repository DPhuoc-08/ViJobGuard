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

Ô 6 và 7 của #37 (số chính thức của v1): sau khi chốt từ khóa, `--write-fresh` lấy 50 tin train mới (seed FRESH_SEED,
bỏ mọi cụm gần trùng của mẫu đầu) và `--write-rare` lấy tối đa 30 tin mà risk.py bắt cho mỗi đặc trưng hiếm; hai bảng
được gán/đọc tay trước khi chạy `--report`. Mẫu đầu (seed 42) giữ lại là "lần đo dùng để sửa từ khóa".

    python -m src.eda.extractor_accuracy --write-sheet   # mẫu đầu (đã làm)
    python -m src.eda.extractor_accuracy --write-fresh   # mẫu mới, ô 6
    python -m src.eda.extractor_accuracy --write-rare    # đọc tay precision, ô 7
    python -m src.eda.extractor_accuracy --report        # → B6_extractor_accuracy.md
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from src.data.dedup import INTERIM_DIR
from src.data.review import wilson
from src.data.text import ASPECT_FIELDS
from src.features.risk import (KEYWORD_FEATURES, KEYWORD_RES, NEGATED_FEATURES, _negated, extract_risk, find_matches,
                               fold)
from src.viz.style import FIGURES_DIR

SAMPLE_SIZE = 50
SEED = 42
FRESH_SEED = 7  # mẫu mới của ô 6 (#37): seed khác 42, bỏ mọi cụm gần trùng của mẫu đầu
RARE_FEATURES = ("fee_request", "doc_original", "promise")  # ô 7 (#37): đo precision trên các tin risk.py bắt
RARE_SIZE = 30
CONTEXT_CHARS = 200
SHEET_PATH = INTERIM_DIR / "b6_annotation.csv"
FRESH_SHEET_PATH = INTERIM_DIR / "b6_annotation_fresh.csv"
RARE_SHEET_PATH = INTERIM_DIR / "b6_rare_precision.csv"
HUMAN_FRESH_PATH = INTERIM_DIR / "b6_human_fresh.csv"  # bảng trống cho người gán (không có nhãn của Claude)
HUMAN_RARE_PATH = INTERIM_DIR / "b6_human_rare.csv"
REVIEWED_RARE_PATH = INTERIM_DIR / "b6_reviewed_rare.csv"  # bảng B6d sau khi Hiệp kiểm lại nhãn Claude lượt 2 (--reviewed)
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


def draw_fresh_sample(train: pd.DataFrame, first: pd.DataFrame, n: int = SAMPLE_SIZE, seed: int = FRESH_SEED) -> pd.DataFrame:
    """Mẫu mới (ô 6): n tin train, seed khác SEED, bỏ mọi tin cùng `cluster_id` với mẫu đầu `first`.
    Các tin của mẫu đầu cũng bị bỏ (chúng nằm trong cụm của chính chúng)."""
    if seed == SEED:
        raise ValueError(f"the fresh sample must use a seed other than {SEED}")
    pool = train[~train["cluster_id"].isin(set(first["cluster_id"]))]
    return draw_sample(pool, n=n, seed=seed)


def draw_rare_sample(train: pd.DataFrame, n: int = RARE_SIZE, seed: int = SEED) -> pd.DataFrame:
    """Ô 7: với mỗi đặc trưng hiếm, n tin train ngẫu nhiên trong số các tin risk.py v1 bắt (lấy hết nếu ít hơn n).
    Cột: recruitment_id, feature, text_base, context (câu quanh lần khớp đầu tiên, CONTEXT_CHARS mỗi bên)."""
    rows = []
    for f in RARE_FEATURES:
        hits = train[[any(m.feature == f for m in find_matches(t)) for t in train["text_base"]]]
        pick = hits.sample(n=min(n, len(hits)), random_state=seed)
        for rid, text in zip(pick["recruitment_id"], pick["text_base"]):
            m = next(m for m in find_matches(text) if m.feature == f)
            lo, hi = max(0, m.start - CONTEXT_CHARS), min(len(text), m.end + CONTEXT_CHARS)
            rows.append({"recruitment_id": rid, "feature": f, "matched": text[m.start:m.end],
                         "context": text[lo:hi], "total_hits": len(hits)})
    return pd.DataFrame(rows)


def write_rare_sheet(rare: pd.DataFrame, path: Path = RARE_SHEET_PATH) -> Path:
    """Bảng đọc tay precision (ô 7): cột `correct` để trống, người đọc điền 0/1 (1 = đúng là tín hiệu của đặc trưng)."""
    if path.exists():
        raise FileExistsError(f"{path} exists; it may already be annotated, delete it by hand to start over")
    out = rare.copy()
    out["correct"] = ""
    out["note"] = ""
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8")
    return path


def rare_precision(path: Path) -> pd.DataFrame:
    """Precision của từng đặc trưng hiếm từ bảng đã đọc tay: TP / số tin đã đọc, kèm KTC Wilson 95%. Recall: chưa đo được."""
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    bad = sheet.loc[~sheet["correct"].str.strip().isin(["0", "1"]), "recruitment_id"].tolist()
    if bad:
        raise ValueError(f"{len(bad)} rows of the rare sheet have a `correct` that is not 0/1")
    rows = []
    for f in RARE_FEATURES:
        part = sheet[sheet["feature"] == f]
        if part.empty:
            raise ValueError(f"rare sheet has no rows for {f}")
        k, n = int((part["correct"].str.strip() == "1").sum()), len(part)
        rows.append({"feature": f, "read": n, "total_hits": int(part["total_hits"].iloc[0]), "correct": k,
                     "precision": k / n, "precision_ci": wilson(k, n)})
    return pd.DataFrame(rows)


def kappa(a, b) -> float:
    """Cohen's kappa cho hai dãy 0/1; nan khi cả hai gán toàn một giá trị (kappa không xác định)."""
    a, b = pd.Series(list(a)).astype(int), pd.Series(list(b)).astype(int)
    p_a, p_b = a.mean(), b.mean()
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    return float("nan") if expected == 1 else float(((a == b).mean() - expected) / (1 - expected))


def pass_agreement(fresh_a: pd.DataFrame, fresh_b: pd.DataFrame, rare_a: Path, rare_b: Path) -> dict:
    """So hai lượt gán: mẫu mới (từng đặc trưng) và bảng B6d (từng đặc trưng hiếm). a = lượt đầu, b = lượt hai."""
    fresh = []
    for f in KEYWORD_FEATURES:
        diff = [int(i) + 1 for i in range(len(fresh_a)) if fresh_a[f].iloc[i] != fresh_b[f].iloc[i]]
        fresh.append({"feature": f, "agree": len(fresh_a) - len(diff), "n": len(fresh_a),
                      "kappa": kappa(fresh_a[f], fresh_b[f]), "rows": diff})
    sa = pd.read_csv(rare_a, dtype=str, keep_default_na=False, encoding="utf-8")
    sb = pd.read_csv(rare_b, dtype=str, keep_default_na=False, encoding="utf-8")
    if list(sa["recruitment_id"]) != list(sb["recruitment_id"]) or list(sa["feature"]) != list(sb["feature"]):
        raise ValueError("the two rare sheets do not list the same posts in the same order")
    rare = []
    for f in RARE_FEATURES:
        m = sa["feature"] == f
        x, y = sa.loc[m, "correct"].str.strip().astype(int), sb.loc[m, "correct"].str.strip().astype(int)
        rare.append({"feature": f, "n": int(m.sum()), "first": int(x.sum()), "second": int(y.sum()),
                     "agree": int((x == y).sum()), "rows": [int(i) for i in x.index[x != y]]})
    return {"fresh": fresh, "rare": rare}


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


def _acc_table(acc: pd.DataFrame) -> list[str]:
    lines = [
        "| Đặc trưng | Gán 1 | `risk.py` bắt | TP | FP | FN | Precision (%) | Recall (%) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in acc.itertuples():
        lines.append(
            f"| `{r.feature}` | {r.annotated} | {r.extracted} | {r.tp} | {r.fp} | {r.fn} | "
            f"{_rate(r.tp, r.tp + r.fp, r.precision, r.precision_ci)} | "
            f"{_rate(r.tp, r.tp + r.fn, r.recall, r.recall_ci)} |")
    return lines


def _phrase_table(phrases: pd.DataFrame) -> list[str]:
    lines = ["| Đặc trưng | Cụm | Số tin có cụm | Gán 1 |", "|---|---|---|---|"]
    for r in phrases.itertuples():
        lines.append(f"| `{r.feature}` | `{r.phrase}` | {r.posts} | {r.annotated_1} |")
    return lines


def _agreement_lines(agreement: dict | None) -> list[str]:
    """Mục B6f: độ đồng thuận giữa lượt gán đầu và lượt hai của Claude (rỗng khi chưa có lượt hai)."""
    if agreement is None:
        return []
    lines = [
        "## B6f. Độ đồng thuận giữa hai lượt gán của Claude",
        "",
        "Lượt 1 và lượt 2 do cùng một mô hình gán, lượt 2 không xem lượt 1, nên đây chỉ cho biết cách gán có ổn "
        "định không, không thay được độ đồng thuận giữa hai người. Kappa là Cohen's kappa (\"–\" khi cả hai lượt gán "
        "toàn một giá trị). Cột \"Tin lệch\" là số thứ tự trong bảng.",
        "",
        "| Mẫu mới | Giống nhau | Kappa | Tin lệch |",
        "|---|---|---|---|",
    ]
    for r in agreement["fresh"]:
        k = "–" if r["kappa"] != r["kappa"] else f"{r['kappa']:.2f}".replace(".", ",")
        lines.append(f"| `{r['feature']}` | {r['agree']}/{r['n']} | {k} | {', '.join(map(str, r['rows'])) or '–'} |")
    lines += ["", "| B6d | Lượt 1 đúng | Lượt 2 đúng | Giống nhau | Dòng lệch (số thứ tự từ 0) |", "|---|---|---|---|---|"]
    for r in agreement["rare"]:
        lines.append(f"| `{r['feature']}` | {r['first']}/{r['n']} | {r['second']}/{r['n']} | {r['agree']}/{r['n']} | "
                     f"{', '.join(map(str, r['rows'])) or '–'} |")
    return lines + [""]


def _review_lines(review: dict | None) -> list[str]:
    """Mục B6g: số nhãn Hiệp sửa khi kiểm lại nhãn Claude lượt 2 (rỗng khi không có --reviewed)."""
    if review is None:
        return []
    n_fresh = sum(len(r["rows"]) for r in review["fresh"])
    lines = [
        "## B6g. Hiệp kiểm lại nhãn của Claude lượt 2 (22/11)",
        "",
        "Hiệp đọc lại nhãn Claude lượt 2 của mẫu mới (50 tin × 6 đặc trưng) và của B6d (90 tin), có nhãn Claude trước "
        "mắt, không gán mù. Bảng dưới là số nhãn bị sửa; B6a và B6d ở trên đã tính sau khi sửa.",
        "",
        f"- Mẫu mới: sửa {n_fresh}/300 nhãn.",
    ]
    for r in review["rare"]:
        rows = ", ".join(map(str, r["rows"])) or "–"
        lines.append(f"- B6d `{r['feature']}`: sửa {len(r['rows'])}/{r['n']} (dòng số thứ tự từ 0: {rows}).")
    return lines + [""]


def render(fresh: dict, first: dict, rare: pd.DataFrame, aspects: pd.DataFrame, notes: str = "",
           agreement: dict | None = None, review: dict | None = None) -> str:
    """fresh / first: {"acc", "phrases", "n", "flags_ok"}; fresh = mẫu mới (số chính thức), first = mẫu đầu.

    agreement (từ pass_agreement): khi có, B6a và B6d là số của lượt gán thứ hai và thêm mục B6f (độ đồng thuận).
    """
    second = agreement is not None
    who = ("Claude gán lần 2, Hiệp kiểm lại 22/11; không phải gán mù" if review
           else "Claude gán lần 2, không xem lần 1; chưa phải nhãn của người" if second
           else "tạm thời: Claude gán, chờ nhãn của người")
    ok, total = first["flags_ok"]
    lines = [
        "# B6: Precision và recall của bộ trích xuất `risk.py` v1 (#37)",
        "",
        "**Người gán (cập nhật theo review ngày 14/11):** hiện cả ba bảng gán (B6a, B6d, B6e) do trợ lý AI Claude gán, "
        "chưa có nhãn của người; B6a và B6d sẽ được tính lại từ nhãn của người (Claude là người gán thứ hai). Mẫu đầu "
        "(B6e) do Claude gán, chỉ dùng để chọn từ khóa và không gán lại. Chỉ phần do người làm mới được gọi là \"gán tay\" "
        "hoặc \"đọc tay\".",
        "",
        *(["**Kiểm lại bởi người (cập nhật 22/11):** B6a và B6d dưới đây là nhãn của Claude lượt 2 đã được Hiệp đọc lại toàn bộ "
           "(mục B6g). Hiệp có nhãn Claude trước mắt nên đây không phải gán mù và không phải độ đồng thuận độc lập giữa "
           "hai người; chờ Phước quyết định có dùng làm số chính thức không.", ""] if review else []),
        *(["**Lượt gán thứ hai (cập nhật 20/11):** B6a và B6d dưới đây là số của lượt gán thứ hai, do Claude làm theo yêu cầu "
           "của Hiệp (Hiệp cho biết đã hỏi chủ issue), không xem lượt đầu và không xem đầu ra của `risk.py` trên mẫu. "
           "Đây vẫn chưa phải nhãn của người; B6f so hai lượt. Nếu người gán lại sau này thì thay các số này.", ""]
          if second else []),
        "Giá trị đúng được gán theo định nghĩa ở `docs/feature_spec.md` (mục 4–9), theo nghĩa của tin, **trước "
        "khi** chạy `risk.py` trên mẫu; bảng gán nhãn không có đầu ra của `risk.py` và không có nhãn tin. Bảng gán nằm "
        "ở `data/interim/` (không lên repo). Đặc trưng được nhị phân hóa: `risk.py` có ít nhất 1 lần khớp thì tính là "
        "1. Precision = TP/(TP+FP), recall = TP/(TP+FN), trong ngoặc là KTC Wilson 95% (%). Mẫu số của precision là "
        "số tin `risk.py` bắt, của recall là số tin được gán 1.",
        "",
        f"## B6a. `risk.py` v1 trên mẫu mới {fresh['n']} tin ({who})",
        "",
        f"Từ khóa v1 đã chốt trước khi lấy mẫu này. Mẫu: `train.sample(n={fresh['n']}, random_state={FRESH_SEED})` "
        f"trên các tin train **không** cùng `cluster_id` với {first['n']} tin của mẫu đầu, nên mẫu không chứa lại một "
        "tin đăng lại của mẫu đầu. Mẫu này chưa được dùng để chọn từ khóa. Người gán: " + ("Claude lần 2, Hiệp kiểm lại" if review else "Claude lần 2" if second else "Claude") + " (không gán mù, xem Nhận xét).",
        "",
        *_acc_table(fresh["acc"]),
        "",
        "## B6b. Precision theo từng cụm từ khớp (mẫu mới)",
        "",
        "Mỗi dòng: số tin mẫu có cụm đó (dạng gấp, không dấu) và trong số đó bao nhiêu tin được gán 1 cho đặc trưng "
        "của cụm. Một tin có thể có nhiều cụm.",
        "",
        *_phrase_table(fresh["phrases"]),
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
    lines += [
        "",
        f"## B6d. Precision của đặc trưng hiếm (đọc các tin `risk.py` v1 bắt; {who})",
        "",
        f"Với mỗi đặc trưng: {RARE_SIZE} tin train ngẫu nhiên (seed {SEED}) trong số các tin `risk.py` v1 bắt (lấy hết "
        "nếu ít hơn), đọc câu quanh lần khớp đầu tiên và quyết định đó có đúng là tín hiệu của đặc trưng hay không. "
        "Recall của ba đặc trưng này **chưa đo được**: tin thật sự có đặc trưng là rất ít (tỉ lệ khớp trên train từ "
        "1,2% đến 2,7%), nên một mẫu 50 tin ngẫu nhiên chỉ chứa vài tin và đo recall cần đọc cả tập train.",
        "",
        "| Đặc trưng | Số tin train bị bắt | Số tin đã đọc | Đúng | Precision (%) |",
        "|---|---|---|---|---|",
    ]
    for r in rare.itertuples():
        lines.append(f"| `{r.feature}` | {_int(r.total_hits)} | {r.read} | {r.correct} | "
                     f"{_rate(r.correct, r.read, r.precision, r.precision_ci)} |")
    lines += [
        "",
        *_agreement_lines(agreement),
        *_review_lines(review),
        f"## B6e. Lần đo dùng để sửa từ khóa: mẫu đầu {first['n']} tin (v1 chạy lại, lạc quan)",
        "",
        f"Mẫu `train.sample(n={first['n']}, random_state={SEED})`. Từ khóa v1 được chọn từ chính các lỗi của mẫu này, "
        "nên bảng dưới **không phải ước lượng độc lập**; chỉ giữ lại để so với số v0 ở phần Nhận xét.",
        "",
        *_acc_table(first["acc"]),
        "",
        f"Cờ thiếu trường trên mẫu: {ok}/{total} ô ({first['n']} tin × 19 trường) khớp với cột rỗng. Giá trị đúng của "
        "cờ này là \"trường rỗng\", nên đây chỉ là kiểm tra cơ học; so sánh có ý nghĩa ở B6c.",
        "",
        *_phrase_table(first["phrases"]),
        "",
        NOTES_HEADING, "", notes.strip() or "(chưa viết)", "",
    ]
    return "\n".join(lines)


def existing_notes(path: Path = REPORT_PATH) -> str:
    """Giữ phần Nhận xét viết tay khi chạy lại."""
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    return text.split(NOTES_HEADING, 1)[1] if NOTES_HEADING in text else ""


def main(argv=None) -> None:
    from src.data.split import load_data

    ap = argparse.ArgumentParser(description="B6: precision and recall of risk.py on hand-annotated samples.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write-sheet", action="store_true", help=f"write the blank first-sample sheet to {SHEET_PATH}")
    g.add_argument("--write-fresh", action="store_true", help=f"write the blank fresh-sample sheet to {FRESH_SHEET_PATH}")
    g.add_argument("--write-rare", action="store_true", help=f"write the rare-feature reading sheet to {RARE_SHEET_PATH}")
    g.add_argument("--write-human", action="store_true",
                   help=f"write blank sheets for the human annotator: {HUMAN_FRESH_PATH} and {HUMAN_RARE_PATH}")
    g.add_argument("--report", action="store_true", help="read the three filled sheets; write B6_extractor_accuracy.md")
    ap.add_argument("--reviewed", action="store_true",
                    help=f"with --report: as --second-pass, but B6d comes from {REVIEWED_RARE_PATH} (Hiệp's review of Claude's pass 2), plus B6g")
    ap.add_argument("--second-pass", action="store_true",
                    help="with --report: B6a and B6d come from the second-pass sheets (HUMAN_* paths), plus B6f agreement")
    args = ap.parse_args(argv)
    if (args.second_pass or args.reviewed) and not args.report:
        ap.error("--second-pass and --reviewed are only valid with --report")
    args.second_pass = args.second_pass or args.reviewed

    train = load_data("train")
    first = draw_sample(train)
    fresh = draw_fresh_sample(train, first)
    if args.write_sheet:
        print(f"Wrote {len(first)} posts to {write_sheet(first)}. Fill 0/1 per feature before --report.")
        return
    if args.write_fresh:
        print(f"Wrote {len(fresh)} posts to {write_sheet(fresh, FRESH_SHEET_PATH)}. Fill 0/1 per feature before --report.")
        return
    if args.write_human:
        rare = draw_rare_sample(train)
        print(f"Wrote {write_sheet(fresh, HUMAN_FRESH_PATH)} ({len(fresh)} posts) and "
              f"{write_rare_sheet(rare, HUMAN_RARE_PATH)} ({len(rare)} rows). Do not look at the Claude sheets before filling.")
        return
    if args.write_rare:
        rare = draw_rare_sample(train)
        print(f"Wrote {len(rare)} rows to {write_rare_sheet(rare)}. Fill `correct` (0/1) before --report.")
        return

    parts = {}
    fresh_path = HUMAN_FRESH_PATH if args.second_pass else FRESH_SHEET_PATH
    rare_path = REVIEWED_RARE_PATH if args.reviewed else HUMAN_RARE_PATH if args.second_pass else RARE_SHEET_PATH
    for name, sample, path in (("fresh", fresh, fresh_path), ("first", first, SHEET_PATH)):
        truth = read_sheet(path, sample)
        parts[name] = {"acc": sample_accuracy(sample, truth), "phrases": phrase_precision(sample, truth),
                       "n": len(sample), "flags_ok": missing_flags_match(sample)}
    rare = rare_precision(rare_path)
    aspects = aspect_agreement(train)
    agreement = (pass_agreement(read_sheet(FRESH_SHEET_PATH, fresh), read_sheet(HUMAN_FRESH_PATH, fresh),
                                RARE_SHEET_PATH, HUMAN_RARE_PATH) if args.second_pass else None)
    review = (pass_agreement(read_sheet(HUMAN_FRESH_PATH, fresh), read_sheet(HUMAN_FRESH_PATH, fresh),
                             HUMAN_RARE_PATH, REVIEWED_RARE_PATH) if args.reviewed else None)
    REPORT_PATH.write_text(render(parts["fresh"], parts["first"], rare, aspects, existing_notes(), agreement, review),
                           encoding="utf-8")
    if agreement:
        for r in agreement["fresh"]:
            print(f"[agree fresh] {r['feature']}: {r['agree']}/{r['n']} kappa {r['kappa']:.3f} rows {r['rows']}")
        for r in agreement["rare"]:
            print(f"[agree rare] {r['feature']}: {r['agree']}/{r['n']} (first {r['first']}, second {r['second']})")
    cols = ["feature", "annotated", "extracted", "tp", "fp", "fn", "precision", "recall"]
    for name in ("fresh", "first"):
        print(f"[{name}]")
        print(parts[name]["acc"][cols].round(3).to_string(index=False))
    print("\n[rare]")
    print(rare[["feature", "total_hits", "read", "correct", "precision"]].round(3).to_string(index=False))
    print(f"\nWrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
