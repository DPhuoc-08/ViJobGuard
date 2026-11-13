import math

import pandas as pd
import pytest

from src.data.text import DEFAULT_ORDER, build_text
from src.eda.extractor_accuracy import (
    SHEET_COLS,
    aspect_agreement,
    confusion,
    draw_sample,
    phrase_precision,
    read_sheet,
    render,
    sample_accuracy,
    write_sheet,
)
from src.features.risk import KEYWORD_FEATURES

FILLED = {f: "x" for f in DEFAULT_ORDER}


def make_train(bodies, **extra):
    rows = []
    for i, body in enumerate(bodies):
        row = {**FILLED, "body": body}
        row.update({k: v[i] for k, v in extra.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    df["recruitment_id"] = [f"id{i}" for i in range(len(df))]
    df["text_base"] = [build_text(r) for r in df.to_dict("records")]
    df["cluster_id"] = range(len(df))
    for col in ("company_aspect", "other_aspect"):
        if col not in df:
            df[col] = "positive"
    return df


def test_confusion_counts_and_nan():
    c = confusion(pd.Series([1, 1, 0, 0, 1]), pd.Series([1, 0, 1, 0, 1]))
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 1, 1, 1)
    assert c["precision"] == pytest.approx(2 / 3) and c["recall"] == pytest.approx(2 / 3)
    lo, hi = c["precision_ci"]
    assert 0 < lo < 2 / 3 < hi < 1
    empty = confusion(pd.Series([0, 0]), pd.Series([0, 0]))
    assert math.isnan(empty["precision"]) and math.isnan(empty["recall"])


def test_draw_sample_is_reproducible():
    train = make_train([f"tin {i}" for i in range(80)])
    a, b = draw_sample(train, n=50), draw_sample(train, n=50)
    assert list(a["recruitment_id"]) == list(b["recruitment_id"])
    assert len(a) == 50 and a["recruitment_id"].is_unique
    with pytest.raises(ValueError):
        draw_sample(train.head(10), n=50)


def test_sheet_has_no_extractor_output_or_label(tmp_path):
    train = make_train(["Tuyển gấp, liên hệ Zalo", "Bán hàng"], label=["warning", "clean"])
    path = write_sheet(train, tmp_path / "sheet.csv")
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert tuple(sheet.columns) == SHEET_COLS
    assert "label" not in sheet.columns
    assert (sheet[list(KEYWORD_FEATURES)] == "").to_numpy().all()
    with pytest.raises(FileExistsError):                  # không ghi đè bảng đã gán
        write_sheet(train, path)


def test_read_sheet_validates(tmp_path):
    train = make_train(["a", "b"])
    path = write_sheet(train, tmp_path / "sheet.csv")
    with pytest.raises(ValueError, match="not 0/1"):      # còn ô trống
        read_sheet(path, train)
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
    sheet[list(KEYWORD_FEATURES)] = "0"
    sheet.to_csv(path, index=False)
    assert read_sheet(path, train)[list(KEYWORD_FEATURES)].sum().sum() == 0
    with pytest.raises(ValueError, match="do not match"):
        read_sheet(path, train.iloc[::-1])


def annotated(train, ones):
    truth = pd.DataFrame(0, index=train.index, columns=list(KEYWORD_FEATURES))
    for i, feats in ones.items():
        for f in feats:
            truth.loc[train.index[i], f] = 1
    return truth


def test_sample_accuracy_and_phrase_precision():
    train = make_train([
        "TUYỂN GẤP, liên hệ Zalo",          # urgency TP, offplatform TP
        "Có gì cứ hỏi, làm ngay hôm nay",   # urgency FP (gán 0)
        "Đi làm luôn trong tuần",           # v1 bắt được
        "Cần người gấp lắm",                # urgency FN (không có từ khóa)
    ])
    truth = annotated(train, {0: ["urgency", "offplatform_contact"], 2: ["urgency"], 3: ["urgency"]})
    acc = sample_accuracy(train, truth).set_index("feature")
    u = acc.loc["urgency"]
    assert (u["tp"], u["fp"], u["fn"]) == (2, 1, 1)
    assert acc.loc["offplatform_contact", "precision"] == 1.0
    ph = phrase_precision(train, truth)
    row = ph[(ph["feature"] == "urgency") & (ph["phrase"] == "hom nay")].iloc[0]
    assert (row["posts"], row["annotated_1"]) == (1, 0)
    assert ph["feature"].tolist() == sorted(ph["feature"], key=KEYWORD_FEATURES.index)


def test_aspect_agreement():
    train = make_train(["a", "b", "c"],
                       company_name=["", "", "Cty A"],
                       company_aspect=["not_mentioned", "negative", "not_mentioned"])
    out = aspect_agreement(train).set_index("flag")
    r = out.loc["company_name empty"]
    assert (r["tp"], r["fp"], r["fn"], r["not_mentioned"], r["flagged"]) == (1, 1, 1, 2, 2)


def test_render_has_no_ids_and_keeps_notes():
    train = make_train(["Tuyển gấp", "Bán hàng"])
    truth = annotated(train, {0: ["urgency"]})
    md = render(sample_accuracy(train, truth), phrase_precision(train, truth), aspect_agreement(train),
                (38, 38), len(train), notes="Ghi chú tay.")
    assert "id0" not in md and "id1" not in md
    assert "## Nhận xét" in md and "Ghi chú tay." in md
    assert "| `urgency` | 1 | 1 | 1 | 0 | 0 |" in md
