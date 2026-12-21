"""B22b (#132): WARNING/SEEDING bi doan CLEAN theo so truong trong cua tin (PhoBERT seed 42, OOF cua train).

Phan tich them, KHONG dang ky truoc (khong co trong registry.csv). Chi doc train va preds/phobert/oof.csv;
khong doc val va test. Muc dich: dem xem nguyen nhan "tin thieu truong" co di kem ty le bi doan CLEAN hay khong.

    python -m src.eval.error_missing
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import LABELS
from src.data.review import wilson
from src.data.split import load_data
from src.data.text import DEFAULT_ORDER
from src.eval.error_analysis import HIDDEN, load_oof, near_pair_mask, predicted
from src.eval.label_quality import cluster_bootstrap_diff
from src.eval.preds import PREDS_DIR

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "progress2" / "figures" / "B22b_missing_fields.md"
MODEL = "phobert"
BINS = (-1, 0, 2, 5, 100)
BIN_NAMES = ("0", "1-2", "3-5", "6+")


def count_empty(df: pd.DataFrame, fields=DEFAULT_ORDER) -> np.ndarray:
    """So truong trong (NaN hoac chi co khoang trang) trong 19 truong dau vao cua moi tin."""
    cols = [f for f in fields if f in df.columns]
    if len(cols) != len(fields):
        raise ValueError(f"missing input columns: {sorted(set(fields) - set(cols))}")
    empty = np.zeros(len(df), dtype=int)
    for f in cols:
        s = df[f]
        empty += (s.isna() | (s.astype(str).str.strip() == "")).to_numpy().astype(int)
    return empty


def table(df: pd.DataFrame, n_empty: np.ndarray, pred: np.ndarray, label: str) -> list[dict]:
    """Voi tin mang nhan `label`: theo nhom so truong trong, so tin va so tin bi doan CLEAN (Wilson 95%)."""
    bucket = pd.cut(pd.Series(n_empty, index=df.index), list(BINS), labels=list(BIN_NAMES))
    rows = []
    for name in BIN_NAMES:
        m = ((df["label"] == label) & (bucket == name)).to_numpy()
        n, k = int(m.sum()), int((m & (pred == "clean")).sum())
        lo, hi = wilson(k, n) if n else (float("nan"), float("nan"))
        rows.append({"bucket": name, "n": n, "to_clean": k, "rate": k / n if n else float("nan"), "lo": lo, "hi": hi})
    return rows


def confusion_counts(df: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """Ma tran nham lan OOF: hang = nhan that, cot = nhan du doan (thu tu LABELS)."""
    return pd.crosstab(df["label"], pd.Series(pred, index=df.index)).reindex(index=LABELS, columns=LABELS, fill_value=0)


def error_rows(cm: pd.DataFrame) -> list[dict]:
    """Moi cap (nhan that, nhan du doan) sai, va gop WARNING+SEEDING -> CLEAN; ty le + Wilson 95%."""
    rows = []
    for t in LABELS:
        for q in LABELS:
            if t != q:
                rows.append((f"{t.upper()} -> {q.upper()}", int(cm.loc[t, q]), int(cm.loc[t].sum())))
    k = int(cm.loc["warning", "clean"] + cm.loc["seeding", "clean"])
    n = int(cm.loc["warning"].sum() + cm.loc["seeding"].sum())
    rows.append(("WARNING hoặc SEEDING -> CLEAN", k, n))
    nan = float("nan")
    return [{"name": nm, "k": k_, "n": n_, "rate": k_ / n_ if n_ else nan,
             "lo": wilson(k_, n_)[0] if n_ else nan, "hi": wilson(k_, n_)[1] if n_ else nan} for nm, k_, n_ in rows]


def _p(x: float) -> str:
    return f"{100 * x:.1f}"


def group_row(df: pd.DataFrame, pred: np.ndarray, group: np.ndarray) -> dict:
    """Trong tin WARNING/SEEDING: ty le bi doan CLEAN o nhom A (cap gan trung khac nhan) va nhom B; bootstrap theo cum."""
    hid = df["label"].isin(HIDDEN).to_numpy()
    f, g = pred[hid] == "clean", group[hid]
    diff, lo, hi = cluster_bootstrap_diff(f, g, df["cluster_id"].to_numpy()[hid])
    return {"n_a": int(g.sum()), "rate_a": float(f[g].mean()), "n_b": int((~g).sum()), "rate_b": float(f[~g].mean()),
            "diff": diff, "lo": lo, "hi": hi}


def render(df: pd.DataFrame, n_empty: np.ndarray, pred: np.ndarray, group: np.ndarray | None = None) -> str:
    cm = confusion_counts(df, pred)
    out = ["# B22b: lỗi của PhoBERT seed 42 trên OOF của train, theo loại lỗi và số trường trống", "",
           "Phân tích thêm, không đăng ký trước. Nhãn dự đoán là argmax của xác suất OOF (`preds/phobert/oof.csv`). "
           "Số trường trống = số trong 19 trường đầu vào bị trống (NaN hoặc chỉ có khoảng trắng). "
           "Mẫu số của mỗi tỉ lệ ghi trong bảng. Nguồn: `src/eval/error_missing.py`.", "",
           "## Ma trận nhầm lẫn OOF (số tin)", "", "| Nhãn thật | Đoán CLEAN | Đoán WARNING | Đoán SEEDING | Tổng |", "|---|---|---|---|---|"]
    for t in LABELS:
        out.append(f"| {t.upper()} | {cm.loc[t, 'clean']} | {cm.loc[t, 'warning']} | {cm.loc[t, 'seeding']} | {int(cm.loc[t].sum())} |")
    out += ["", "## Tỉ lệ từng loại lỗi", "",
            "| Loại lỗi | Số tin | Mẫu số | Tỉ lệ (%) | KTC Wilson dưới (%) | KTC Wilson trên (%) |", "|---|---|---|---|---|---|"]
    for r in error_rows(cm):
        out.append(f"| {r['name']} | {r['k']} | {r['n']} | {_p(r['rate'])} | {_p(r['lo'])} | {_p(r['hi'])} |")
    for lab in ("warning", "seeding"):
        out += ["", f"## Nhãn gốc {lab.upper()}: bị đoán CLEAN theo số trường trống", "",
                "| Số trường trống | Số tin | Bị đoán CLEAN | Tỉ lệ (%) | KTC Wilson dưới (%) | KTC Wilson trên (%) |", "|---|---|---|---|---|---|"]
        for r in table(df, n_empty, pred, lab):
            out.append(f"| {r['bucket']} | {r['n']} | {r['to_clean']} | {_p(r['rate'])} | {_p(r['lo'])} | {_p(r['hi'])} |")
    out += ["", "## Số trường trống trung bình", "", "| Nhóm | Số tin | Trung bình |", "|---|---|---|"]
    groups = [("CLEAN (nhãn gốc)", df["label"] == "clean"),
              ("WARNING đoán đúng", (df["label"] == "warning") & (pred == "warning")),
              ("WARNING bị đoán CLEAN", (df["label"] == "warning") & (pred == "clean"))]
    for name, m in groups:
        m = m.to_numpy()
        out.append(f"| {name} | {int(m.sum())} | {round(float(n_empty[m].mean()), 2)} |")
    if group is not None:
        g = group_row(df, pred, group)
        out += ["", "## Nhóm tin thuộc cặp gần trùng khác nhãn (A) so với phần còn lại (B)", "",
                "Chỉ tin WARNING/SEEDING; KTC 95% bootstrap theo cụm (`cluster_id`) cho hiệu số A - B.", "",
                "| Số tin A | Tỉ lệ A bị đoán CLEAN (%) | Số tin B | Tỉ lệ B bị đoán CLEAN (%) | Hiệu số A - B | KTC dưới | KTC trên |",
                "|---|---|---|---|---|---|---|",
                f"| {g['n_a']} | {_p(g['rate_a'])} | {g['n_b']} | {_p(g['rate_b'])} | {g['diff']:.4f} | {g['lo']:.4f} | {g['hi']:.4f} |"]
    return "\n".join(out) + "\n"


def run(preds_dir: Path = PREDS_DIR, fig: Path = FIG) -> str:
    train = load_data("train")
    pred = np.asarray(LABELS, dtype=object)[predicted(load_oof(train, models=(MODEL,), preds_dir=preds_dir)[MODEL])]
    text = render(train, count_empty(train), pred, near_pair_mask(train))
    fig.parent.mkdir(parents=True, exist_ok=True)
    fig.write_text(text, encoding="utf-8", newline="\n")
    return text


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(
        description="B22b: WARNING/SEEDING predicted as CLEAN by missing-field count and near-duplicate label conflict."
    ).parse_args(argv)
    run()
    print(f"Saved {FIG}")


if __name__ == "__main__":
    main()
