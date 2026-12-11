"""B18-test / H12-test: so sánh các mô hình đã đóng băng trên test SAU G4 (#136, #205).

Chỉ chạy được khi `reports/progress2/test_lock.yaml` đã có (đọc nhãn và xác suất test qua `src.eval.lock`).
Không mở test, không ghi results.csv (lock.py đã ghi các dòng che_do=test). Test chỉ để báo cáo: không chọn lại gì.

    python -m src.eval.test_report                       # mọi mô hình trong manifest, gốc so sánh b8_lr
    python -m src.eval.test_report --base b8_lr --no-fig

Kết quả: reports/progress2/figures/B18_compare_test.md (dạng có cấu trúc + bảng dạng page/post)
và H12_confusion_test.png (dạng có cấu trúc).
"""
import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from src.data.load import LABELS
from src.eval.compare import OUT_DIR, compare_table, paired_table, plot_confusion_grid, to_markdown
from src.eval.evaluate import N_BOOT, SEED, confusion
from src.eval.preds import predicted_labels

TABLE_NAME = "B18_compare_test.md"
FIG_NAME = "H12_confusion_test.png"
FORMATS = ("structured", "page", "post")


def aligned(truth: pd.DataFrame, preds: pd.DataFrame, name: str) -> np.ndarray:
    """Nhãn dự đoán theo đúng thứ tự dòng của `truth`; thiếu hay thừa tin là lỗi."""
    p = preds.set_index(preds["recruitment_id"].astype(str))
    ids = truth["recruitment_id"].astype(str)
    if set(p.index) != set(ids) or len(p) != len(ids):
        raise ValueError(f"{name}: test predictions do not cover exactly the {len(ids)} test ids")
    return predicted_labels(p.loc[ids])


def collect(models: list[str], read_labels: Callable[[], pd.DataFrame],
            read_preds: Callable[[str, str], pd.DataFrame]) -> tuple[np.ndarray, dict]:
    truth = read_labels()
    y = truth["label"].to_numpy()
    by_fmt = {fmt: {m: aligned(truth, read_preds(m, fmt), f"{m}/{fmt}") for m in models} for fmt in FORMATS}
    return y, by_fmt


def confusion_md(y, preds: dict[str, np.ndarray]) -> list[str]:
    lines = ["", "## Ma trận nhầm lẫn (số tin; hàng = nhãn thật, cột = nhãn dự đoán)", ""]
    for name, pred in preds.items():
        cm = confusion(y, pred).reindex(index=list(LABELS), columns=list(LABELS))
        lines += [f"**`{name}`**", "", "| Thật \\ Dự đoán | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
        lines += [f"| {lab} | " + " | ".join(str(int(v)) for v in cm.loc[lab]) + " |" for lab in LABELS]
        lines.append("")
    return lines


def build_markdown(y, by_fmt: dict, base: str, n: int, seed: int, fig_name: str | None) -> tuple[str, dict]:
    main = by_fmt["structured"]
    table = compare_table(y, main, n, seed)
    paired = paired_table(y, main, base, n, seed) if len(main) > 1 else None
    md = to_markdown(table, paired, "val", len(y), n, seed, fig_name)
    md = md.replace("# B18: So sánh các mô hình trên val", "# B18-test: So sánh các mô hình đã đóng băng trên test (G4)", 1)
    md = md.replace("trên cùng " + f"{len(y):,}" + " tin val, từ file `preds/<model_id>/val.csv`",
                    "trên cùng " + f"{len(y):,}" + " tin test, từ file `preds/<model_id>/test.csv` (ghi một lần bởi `src.eval.lock`)", 1)
    extra = confusion_md(y, main)
    extra += ["## Dạng đầu vào page và post (cùng tin test)", "",
              "| Mô hình | Dạng | Macro F1 [KTC 95%] | Accuracy |", "|---|---|---|---|"]
    tables = {"structured": table}
    for fmt in FORMATS[1:]:
        t = compare_table(y, by_fmt[fmt], n, seed)
        tables[fmt] = t
        extra += [f"| `{r.model}` | {fmt} | {r.macro_f1:.4f} [{r.ci_low:.4f}, {r.ci_high:.4f}] | {r.accuracy:.4f} |"
                  for r in t.itertuples()]
    extra += ["", "Test chỉ để báo cáo; mô hình được chọn vẫn là mô hình đã chọn trên CV và val (mục chọn mô hình).", ""]
    return md + "\n".join(extra), {"tables": tables, "paired": paired}


def main(argv: list[str] | None = None) -> dict:
    from src.eval.lock import MANIFEST_PATH, read_test_labels, read_test_preds

    ap = argparse.ArgumentParser(description="B18-test / H12-test: compare frozen models on the test set after G4.")
    ap.add_argument("--models", nargs="+", default=None, help="model ids (default: all models in the manifest)")
    ap.add_argument("--base", default="b8_lr", help="base model for the paired bootstrap")
    ap.add_argument("--n", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args(argv)

    models = args.models or [m["model_id"] for m in yaml.safe_load(Path(MANIFEST_PATH).read_text(encoding="utf-8"))["models"]]
    y, by_fmt = collect(models, read_test_labels, read_test_preds)
    fig_name = None if args.no_fig else FIG_NAME
    md, res = build_markdown(y, by_fmt, args.base, args.n, args.seed, fig_name)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if fig_name:
        from src.viz.style import save_fig
        save_fig(plot_confusion_grid(y, by_fmt["structured"]), fig_name, figures_dir=args.out_dir)
    (args.out_dir / TABLE_NAME).write_text(md, encoding="utf-8")
    print(f"Saved {args.out_dir / TABLE_NAME}" + (f" and {fig_name}" if fig_name else ""))
    print(res["tables"]["structured"][["model", "macro_f1", "ci_low", "ci_high", "accuracy"]].round(4).to_string(index=False))
    if res["paired"] is not None:
        print(res["paired"].round(4).to_string(index=False))
    return res


if __name__ == "__main__":
    main()
