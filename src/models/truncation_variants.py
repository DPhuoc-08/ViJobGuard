"""#30 (cộng điểm): cắt văn bản và đổi thứ tự trường ảnh hưởng thế nào đến baseline P0. Chỉ 5-fold CV trên train.

Chỉ báo, KHÔNG phải kết luận về PhoBERT: mô hình ở đây là TF-IDF âm tiết + LR (C=1) của P0. Văn bản bị cắt đúng chỗ
PhoBERT cắt (254 token nội dung, src/prep/token_map.py), để biết phần bị mất chứa bao nhiêu tín hiệu cho một mô hình khác.

- tail_cut:          giữ 254 token đầu, như PhoBERT hiện tại.
- head_tail:         giữ 127 token đầu và 127 token cuối.
- reorder:           COMPANY và OTHER đứng trước DESC, không cắt. TF-IDF gần như không thấy thứ tự nên chỉ để đối chứng.
- reorder_tail_cut:  như reorder rồi giữ 254 token đầu (bổ sung so với #30, so với tail_cut).

    python -m src.models.truncation_variants     # ghi P0_truncation.md và một dòng results.csv cho mỗi biến thể
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean import normalize_p0
from src.data.load import LABELS
from src.data.text import ASPECT_FIELDS, build_texts
from src.eda.missing import md_table
from src.models.run_baseline import log_result, run_cv
from src.prep.segment import SEP, segmented_fields
from src.prep.token_map import KEPT, align, cut

MA = "P0_truncation"
REORDER = tuple(f for g in ("TITLE", "COMPANY", "OTHER", "DESC") for f in ASPECT_FIELDS[g])
VARIANTS = {
    "tail_cut": "keep the first 254 PhoBERT tokens",
    "head_tail": "keep the first 127 and last 127 PhoBERT tokens",
    "reorder": "COMPANY and OTHER before DESC, no cut",
    "reorder_tail_cut": "COMPANY and OTHER before DESC, keep the first 254 PhoBERT tokens",
}
OUT = Path(__file__).resolve().parents[2] / "reports/progress2/figures/P0_truncation.md"


def variant_texts(train: pd.DataFrame, tokenize=None) -> pd.DataFrame:
    """Văn bản P0 của bốn biến thể, cùng index với train."""
    out = pd.DataFrame(index=train.index)
    seg = build_texts(train, sep=SEP).map(normalize_p0).map(segmented_fields)
    ends = [align(t, s, tokenize) for t, s in zip(train["text"], seg)]
    out["tail_cut"] = [cut(t, e) for t, e in zip(train["text"], ends)]
    out["head_tail"] = [cut(t, e, KEPT // 2, KEPT // 2) for t, e in zip(train["text"], ends)]
    out["reorder"] = build_texts(train, order=REORDER).map(normalize_p0)
    seg = build_texts(train, order=REORDER, sep=SEP).map(normalize_p0).map(segmented_fields)
    out["reorder_tail_cut"] = [cut(t, align(t, s, tokenize)) for t, s in zip(out["reorder"], seg)]
    return out


def delta_cell(a: dict, b: dict) -> str:
    """Hiệu số a − b theo từng fold: trung bình ± sd, và số fold a cao hơn."""
    d = np.array(a["fold_scores"]) - np.array(b["fold_scores"])
    return f"{d.mean():+.4f} ± {d.std(ddof=1):.4f} ({int((d > 0).sum())}/5)"


NOTES = (
    "- Cắt như PhoBERT (`tail_cut`) làm baseline giảm 0,0096 Macro F1, thấp hơn P0 ở cả 5 fold: phần bị cắt có chứa tín hiệu, "
    "nhưng ít.\n"
    "- Giữ đầu và cuối (`head_tail`) kém hơn cả `tail_cut` ở 5/5 fold (−0,0145), chủ yếu ở SEEDING (F1 0,5157 → 0,4769), trái "
    "với dự đoán. Với baseline này, 127 token ở giữa tin có ích hơn 127 token cuối.\n"
    "- Đưa COMPANY và OTHER lên trước rồi cắt (`reorder_tail_cut`) không cho thấy khác biệt với `tail_cut` (cao hơn ở 2/5 fold), "
    "cũng trái với dự đoán: WARNING tăng nhẹ nhưng SEEDING giảm vì mô tả bị cắt nhiều hơn.\n"
    "- Chỉ đổi thứ tự, không cắt (`reorder`) gần như không đổi kết quả, đúng như mong đợi với TF-IDF.\n"
    "- Đây là chỉ báo trên TF-IDF, không kết luận được về PhoBERT. Kết quả không cho lý do để đổi cách cắt hiện tại.\n"
)


def main() -> None:
    from src.data.split import VERSION, load_data

    train = load_data("train")
    texts = variant_texts(train)
    res = {"P0": run_cv(train)}
    for name, what in VARIANTS.items():
        res[name] = run_cv(train.assign(text=texts[name]))
        res[name]["desc"] = f"P0 TF-IDF + LR, {name}: {what}"
    rows = {}
    for name, r in res.items():
        changed = 0.0 if name == "P0" else 100 * float((texts[name] != train["text"]).mean())
        rows[name] = {"posts changed (%)": f"{changed:.1f}", "Macro F1": f"{r['macro_f1']:.4f}",
                      **{f"F1 {lab}": f"{r[f'f1_{lab}']:.4f}" for lab in LABELS},
                      "minus P0 (folds higher)": "–" if name == "P0" else delta_cell(r, res["P0"]),
                      "minus tail_cut (folds higher)": "–" if name in ("P0", "tail_cut") else delta_cell(r, res["tail_cut"])}
    table = pd.DataFrame(rows).T
    table.index.name = "variant"
    text = (f"# P0_truncation: cutting and field order on the P0 baseline (5-fold CV on train, {VERSION})\n\n"
            "TF-IDF + LR, C=1; each variant differs from P0 only in the input text. Differences are per fold: mean ± sd.\n\n"
            + md_table(table) + "\n" + "\n".join(f"- `{k}`: {v}" for k, v in VARIANTS.items()) + "\n"
            + (f"\n## Nhận xét\n\n{NOTES}" if NOTES else ""))
    OUT.write_text(text, encoding="utf-8")
    for name in VARIANTS:
        d = res[name]["macro_f1"] - res["P0"]["macro_f1"]
        log_result(res[name], nguoi="Phước", ma=MA, gia_thuyet="Xem registry.csv, mã P0_truncation", delta_f1_p0=f"{d:+.4f}")
    print(text)


if __name__ == "__main__":
    main()
