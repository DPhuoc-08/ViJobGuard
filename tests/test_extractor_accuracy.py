import math

import pandas as pd
import pytest

from src.data.text import DEFAULT_ORDER, build_text
from src.eda.extractor_accuracy import (
    SHEET_COLS,
    aspect_agreement,
    confusion,
    draw_fresh_sample,
    draw_rare_sample,
    draw_sample,
    kappa,
    pass_agreement,
    phrase_precision,
    rare_precision,
    read_sheet,
    render,
    sample_accuracy,
    write_rare_sheet,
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
    if "cluster_id" not in df:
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


def test_render_has_no_ids_and_keeps_notes(tmp_path):
    train = make_train(["Tuyển gấp", "Bán hàng"])
    truth = annotated(train, {0: ["urgency"]})
    part = {"acc": sample_accuracy(train, truth), "phrases": phrase_precision(train, truth), "n": len(train),
            "flags_ok": (38, 38)}
    rare_sheet = write_rare_sheet(draw_rare_sample(make_train(["Nộp CMND bản gốc. Thu phí hồ sơ. Thu nhập không giới hạn"] * 2)),
                                  tmp_path / "rare.csv")
    sheet = pd.read_csv(rare_sheet, dtype=str, keep_default_na=False)
    sheet["correct"] = "1"
    sheet.to_csv(rare_sheet, index=False)
    md = render(part, part, rare_precision(rare_sheet), aspect_agreement(train), notes="Ghi chú tay.")
    assert "id0" not in md and "id1" not in md
    assert "## Nhận xét" in md and "Ghi chú tay." in md
    assert "| `urgency` | 1 | 1 | 1 | 0 | 0 |" in md
    assert "## B6d" in md and "| `doc_original` | 2 | 2 | 2 |" in md and "| `fee_request` | 2 | 2 | 2 |" in md


def test_fresh_sample_excludes_first_clusters_and_seed():
    train = make_train([f"Bán hàng số {i}" for i in range(60)], cluster_id=[i // 2 for i in range(60)])
    first = draw_sample(train, n=10)
    fresh = draw_fresh_sample(train, first, n=10)
    assert not set(fresh["cluster_id"]) & set(first["cluster_id"])
    assert not set(fresh["recruitment_id"]) & set(first["recruitment_id"])
    with pytest.raises(ValueError, match="seed"):
        draw_fresh_sample(train, first, n=10, seed=42)


def test_rare_sample_takes_only_matched_posts_and_caps_size():
    train = make_train(["Nộp CMND bản gốc để nhận việc"] * 40 + ["Bán hàng"] * 10)
    rare = draw_rare_sample(train, n=30)
    docs = rare[rare["feature"] == "doc_original"]
    assert len(docs) == 30 and (docs["total_hits"] == 40).all()
    assert docs["context"].str.contains("gốc").all()
    assert set(rare["feature"]) == {"doc_original"}  # nothing is matched for the other two features


def test_rare_precision_validates(tmp_path):
    rare = draw_rare_sample(make_train(["Nộp CMND bản gốc", "Thu phí hồ sơ", "Thu nhập không giới hạn"]))
    path = write_rare_sheet(rare, tmp_path / "rare.csv")
    with pytest.raises(ValueError, match="0/1"):
        rare_precision(path)
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False)
    sheet["correct"] = ["1", "0", "1"]
    sheet.to_csv(path, index=False)
    out = rare_precision(path).set_index("feature")
    assert out["read"].tolist() == [1, 1, 1] and out["correct"].sum() == 2


def test_kappa_perfect_chance_and_degenerate():
    assert kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)    # hai bên đồng ý đúng bằng ngẫu nhiên
    assert math.isnan(kappa([0, 0, 0], [0, 0, 0]))                    # cả hai gán toàn 0: không xác định
    assert kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)    # tính tay: po = 0,75, pe = 0,5


def test_pass_agreement_counts_rows_and_renders_section(tmp_path):
    train = make_train(["Tuyển gấp", "Bán hàng", "Kho"])
    a, b = annotated(train, {0: ["urgency"]}), annotated(train, {0: ["urgency"], 1: ["urgency"]})
    rare = write_rare_sheet(draw_rare_sample(make_train(["Nộp CMND bản gốc. Thu phí hồ sơ. Thu nhập không giới hạn"] * 2)),
                            tmp_path / "rare_a.csv")
    sheet = pd.read_csv(rare, dtype=str, keep_default_na=False)
    sheet["correct"] = "1"
    sheet.to_csv(tmp_path / "rare_a.csv", index=False)
    sheet.loc[sheet.index[0], "correct"] = "0"
    sheet.to_csv(tmp_path / "rare_b.csv", index=False)
    ag = pass_agreement(a, b, tmp_path / "rare_a.csv", tmp_path / "rare_b.csv")
    u = next(r for r in ag["fresh"] if r["feature"] == "urgency")
    assert (u["agree"], u["n"], u["rows"]) == (2, 3, [2])
    assert sum(r["n"] - r["agree"] for r in ag["rare"]) == 1
    part = {"acc": sample_accuracy(train, b), "phrases": phrase_precision(train, b), "n": 3, "flags_ok": (1, 1)}
    md = render(part, part, rare_precision(tmp_path / "rare_b.csv"), aspect_agreement(make_train(["a", "b"])),
                agreement=ag)
    assert "## B6f" in md and "Claude gán lần 2" in md and "| `urgency` | 2/3 |" in md
    assert "## B6f" not in render(part, part, rare_precision(tmp_path / "rare_b.csv"),
                                  aspect_agreement(make_train(["a", "b"])))


def test_review_lines_counts_changed_labels():
    from src.eda.extractor_accuracy import _review_lines

    assert _review_lines(None) == []
    review = {"fresh": [{"feature": "urgency", "rows": []}],
              "rare": [{"feature": "fee_request", "n": 30, "rows": [1]}]}
    text = "\n".join(_review_lines(review))
    assert "Mẫu mới: sửa 0/300" in text and "`fee_request`: sửa 1/30" in text
