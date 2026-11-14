"""#51: độ đồng thuận giữa hai người gán nhãn độc lập cho ảnh tin tuyển dụng thật (Cohen's kappa).

Mỗi người điền một CSV riêng (mẫu: `labels_independent_blank.csv`), không trao đổi trước:

    image_id,label,reason
    real_001,clean,...

`label` là một trong `clean`, `warning`, `seeding` (định nghĩa ở docs/data_card.md). Công cụ kiểm tra hai
file có cùng tập ảnh và nhãn hợp lệ, tính tỷ lệ đồng ý, Cohen's kappa (KTC 95% bootstrap theo ảnh),
ma trận nhầm lẫn và liệt kê mọi ca bất đồng kèm lý do của từng người.

    python -m src.eval.rater_agreement A.csv B.csv --names Dat Phuoc --out reports/progress1/figures/B17_label_kappa.md

File nhãn chứa nhận xét về tin thật nên giữ ngoài Git; bảng xuất ra chỉ có ID, nhãn và lý do.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

LABELS = ("clean", "warning", "seeding")


def read_labels(path: Path) -> dict[str, tuple[str, str]]:
    """{image_id: (label, reason)}; báo lỗi nếu thiếu cột, trùng ID, nhãn trống hoặc sai."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"image_id", "label"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        out: dict[str, tuple[str, str]] = {}
        for row in reader:
            ident = (row["image_id"] or "").strip()
            label = (row["label"] or "").strip().lower()
            if not ident:
                continue
            if ident in out:
                raise ValueError(f"{path}: duplicate image_id {ident}")
            if label not in LABELS:
                raise ValueError(f"{path}: {ident} has label {label!r}; expected one of {LABELS}")
            out[ident] = (label, (row.get("reason") or "").strip())
    if not out:
        raise ValueError(f"{path}: no labelled rows")
    return out


def agreement(a: dict, b: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """Tỷ lệ đồng ý, kappa, KTC 95% bootstrap, ma trận nhầm lẫn và danh sách bất đồng."""
    if set(a) != set(b):
        only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        raise ValueError(f"Different image sets: only in first {only_a}, only in second {only_b}")
    ids = sorted(a)
    ya = np.array([a[i][0] for i in ids])
    yb = np.array([b[i][0] for i in ids])
    kappa = float(cohen_kappa_score(ya, yb, labels=list(LABELS)))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(ids), len(ids))
        if len(set(ya[idx]) | set(yb[idx])) < 2:
            continue                      # kappa không xác định khi cả mẫu chỉ có một nhãn
        boots.append(cohen_kappa_score(ya[idx], yb[idx], labels=list(LABELS)))
    low, high = (np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan")))
    return dict(n=len(ids), agree=int((ya == yb).sum()), kappa=kappa, ci=(float(low), float(high)),
                matrix=confusion_matrix(ya, yb, labels=list(LABELS)),
                disagreements=[(i, a[i][0], a[i][1], b[i][0], b[i][1]) for i in ids if a[i][0] != b[i][0]])


def _num(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def report(res: dict, names: tuple[str, str], rater_kind: str = "unspecified") -> str:
    """Bảng Markdown: tóm tắt, ma trận nhầm lẫn, các ca bất đồng."""
    a, b = names
    provenance = {
        "ai": "AI-generated label drafts. Exploratory only: this is not agreement between Dat and Phuoc and does not complete the independent-human requirement of #51.",
        "human": "Human-rater inputs as declared by the caller. Independent collection must be verified separately; the calculation cannot establish it.",
        "unspecified": "Rater provenance is unspecified. This calculation does not establish human authorship or independent collection.",
    }[rater_kind]
    title = "Exploratory AI label agreement" if rater_kind == "ai" else "Inter-rater agreement on real recruitment images (#51)"
    lines = [f"# {title}\n\n",
             f"Label sets: {a}, {b}; labels {', '.join(LABELS)} as defined in docs/data_card.md.\n\n",
             provenance + "\n\n",
             "| metric | value |\n|---|---|\n",
             f"| images | {res['n']} |\n",
             f"| agreement | {res['agree']}/{res['n']} ({_num(100 * res['agree'] / res['n'], 1)}%) |\n",
             f"| Cohen's kappa [95% bootstrap CI, 1000 resamples] | {_num(res['kappa'])} "
             f"[{_num(res['ci'][0])}; {_num(res['ci'][1])}] |\n\n",
             f"Rows: {a}; columns: {b}.\n\n",
             "| | " + " | ".join(LABELS) + " |\n|---|" + "---|" * len(LABELS) + "\n"]
    for lab, row in zip(LABELS, res["matrix"]):
        lines.append(f"| {lab} | " + " | ".join(str(int(v)) for v in row) + " |\n")
    lines.append(f"\n## Disagreements ({len(res['disagreements'])})\n\n")
    if res["disagreements"]:
        lines.append(f"| image | {a} | reason ({a}) | {b} | reason ({b}) |\n|---|---|---|---|---|\n")
        for ident, la, ra, lb, rb in res["disagreements"]:
            clean = lambda s: s.replace("|", "/").replace("\n", " ")
            lines.append(f"| {ident} | {la} | {clean(ra)} | {lb} | {clean(rb)} |\n")
    else:
        lines.append("None.\n")
    return "".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Cohen's kappa between two independent label files (#51).")
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--names", nargs=2, default=("rater_1", "rater_2"))
    parser.add_argument("--rater-kind", choices=("human", "ai", "unspecified"), default="unspecified")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    text = report(agreement(read_labels(args.first), read_labels(args.second)), tuple(args.names), args.rater_kind)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
