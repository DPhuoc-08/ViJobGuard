"""A2 (#217): chọn mô hình cho app bằng CV trên dạng đầu vào gần với app (page, post).

App nhận văn bản tự do (dán từ trang tuyển dụng, bài đăng, đầu ra OCR), không phải dạng có cấu trúc mà mô hình
đóng băng đã học. Ở đây so hai bản của cùng cấu hình B8 (TF-IDF n-gram (1,2), C=1, class_weight=balanced),
không chạy lưới:

- `frozen`: B8 đóng băng, học dạng có cấu trúc. OOF ba dạng lấy từ preds/b8_lr/{oof,oof_page,oof_post}.csv đã commit.
- `mixed`: học trên train trộn ba dạng (mỗi tin xuất hiện ba lần: structured, page, post), cùng cột `fold`;
  ba bản của một tin luôn cùng fold nên không rò rỉ. Mô hình của từng fold dự đoán fold giữ lại ở ba dạng.

Luật chọn đăng ký trước ở reports/progress2/registry.csv, dòng ma=A2 (phải commit trước khi chạy). Không đọc val
hay test. Hiệu số tính trong từng fold rồi lấy trung bình qua 5 fold, như B24 (train có cụm tin gần trùng nên
không dùng KTC bootstrap theo tin).

    python -m src.models.app_select          # bước 1: chọn bằng CV (ma=A2)

Bước 2, chỉ khi bước 1 chọn b8_lr_mix (#217): fit trên toàn bộ train trộn ba dạng, dự đoán val ở dạng có cấu trúc
đúng một lần (dạng phụ không đo trên val), so ghép cặp với b8_lr trên val, ghi một dòng vào results.csv, ghi
preds/b8_lr_mix/val.csv, A2_val.md và trọng số checkpoints/b8_lr_mix.joblib (không commit) cho app. Cần dòng
ma=A2-val đã commit trong registry.csv.

    python -m src.models.app_select val
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit

from src.eval.calibration import file_is_committed
from src.eval.evaluate import RESULTS_CSV, SEED, append_result, evaluate, macro_f1
from src.data.load import LABELS
from src.data.split import VERSION
from src.eval.preds import PREDS_DIR, predicted_labels, proba_in_label_order, read_preds, write_preds
from src.models.b8_baseline import split_params
from src.models.b8_preds import CONFIG, MODEL_ID as FROZEN_ID
from src.models.run_baseline import TEXT_COL, _inputs, build_pipeline

MIXED_ID = "b8_lr_mix"
FORMATS = ("structured", "page", "post")
APP_FORMATS = ("page", "post")
REGISTRY_MA = "A2"
MAX_STRUCTURED_DROP = 0.01        # luật chọn: dạng có cấu trúc không được kém hơn quá mức này
MAX_WORSE_FOLDS = 1               # luật chọn: mỗi dạng của app kém hơn ở tối đa 1/5 fold
ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "reports" / "progress2" / "figures"
REGISTRY = ROOT / "reports" / "progress2" / "registry.csv"
OUT_NAME = "A2_app_model_cv.md"
VAL_NAME = "A2_val.md"
VAL_MA = "A2-val"
CHECKPOINT = ROOT / "checkpoints" / f"{MIXED_ID}.joblib"
KIND = {"structured": "oof", "page": "oof_page", "post": "oof_post"}


def registry_has(ma: str, registry: Path = REGISTRY, require_commit: bool = True) -> bool:
    """True nếu registry.csv có dòng `ma` và (khi require_commit) file đã commit, không sửa sau commit."""
    if not registry.exists() or (require_commit and not file_is_committed(registry)):
        return False
    return bool((pd.read_csv(registry, dtype=str)["ma"] == ma).any())


def format_frame(train: pd.DataFrame) -> dict[str, pd.Series]:
    """Văn bản P0 của ba dạng (src.data.clean.format_texts); tách riêng để test truyền văn bản giả."""
    from src.data.clean import format_texts
    return {f: format_texts(train, f) for f in FORMATS}


def mixed_oof(train: pd.DataFrame, texts: dict[str, pd.Series], seed: int = SEED, cfg: dict = CONFIG,
              text_col: str = TEXT_COL) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """OOF ba dạng của bản học trộn. Trả về ({dạng: proba theo classes}, classes)."""
    y, fold = train["label"].to_numpy(), train["fold"].to_numpy()
    X = {f: _inputs(train.assign(**{text_col: texts[f].to_numpy()})) for f in FORMATS}
    out = {f: np.zeros((len(train), 3)) for f in FORMATS}
    classes = None
    for tr, te in PredefinedSplit(fold).split():
        pipe = build_pipeline("lr", text_col, seed=seed, **split_params(cfg))
        pipe.fit(pd.concat([X[f].iloc[tr] for f in FORMATS], ignore_index=True), np.concatenate([y[tr]] * len(FORMATS)))
        for f in FORMATS:
            out[f][te] = pipe.predict_proba(X[f].iloc[te])
        classes = pipe.classes_
    return out, classes


def fold_scores(y: np.ndarray, fold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.array([macro_f1(y[fold == k], pred[fold == k]) for k in np.unique(fold)])


def compare(y: np.ndarray, fold: np.ndarray, frozen: dict[str, np.ndarray], mixed: dict[str, np.ndarray]) -> pd.DataFrame:
    """Mỗi dạng một dòng: Macro F1 CV (trung bình ± sd 5 fold) của hai bản, hiệu số mixed − frozen theo fold."""
    rows = []
    for f in FORMATS:
        a, b = fold_scores(y, fold, frozen[f]), fold_scores(y, fold, mixed[f])
        d = b - a
        rows.append({"format": f, "frozen_mean": a.mean(), "frozen_sd": a.std(ddof=1), "mixed_mean": b.mean(),
                     "mixed_sd": b.std(ddof=1), "delta_mean": d.mean(), "delta_sd": d.std(ddof=1),
                     "worse_folds": int((d < 0).sum()), "n_folds": len(d)})
    return pd.DataFrame(rows)


def decide(table: pd.DataFrame) -> tuple[str, list[str]]:
    """Luật chọn đã đăng ký. Trả về (mô hình được chọn, lý do theo từng điều kiện)."""
    t = table.set_index("format")
    checks = []
    for f in APP_FORMATS:
        checks.append((t.loc[f, "delta_mean"] > 0, f"{f}: mean delta {t.loc[f, 'delta_mean']:+.4f} > 0"))
        checks.append((t.loc[f, "worse_folds"] <= MAX_WORSE_FOLDS,
                       f"{f}: worse in {t.loc[f, 'worse_folds']}/{t.loc[f, 'n_folds']} folds <= {MAX_WORSE_FOLDS}"))
    s = t.loc["structured", "delta_mean"]
    checks.append((s >= -MAX_STRUCTURED_DROP, f"structured: mean delta {s:+.4f} >= -{MAX_STRUCTURED_DROP}"))
    ok = all(c for c, _ in checks)
    return (MIXED_ID if ok else FROZEN_ID), [f"{'pass' if c else 'fail'}: {msg}" for c, msg in checks]


def to_markdown(table: pd.DataFrame, chosen: str, reasons: list[str], n: int) -> str:
    lines = ["# A2: chọn mô hình cho app bằng CV theo dạng đầu vào", "",
             f"OOF 5 fold trên {n:,} tin train (cột `fold`). `{FROZEN_ID}`: B8 đóng băng, học dạng có cấu trúc. "
             f"`{MIXED_ID}`: cùng cấu hình B8, học trên train trộn ba dạng. Hiệu số = `{MIXED_ID}` − `{FROZEN_ID}`, "
             "tính trong từng fold rồi lấy trung bình ± độ lệch chuẩn qua 5 fold. Không đọc val hay test. "
             f"Luật chọn đăng ký trước ở `registry.csv`, dòng `{REGISTRY_MA}`.", "",
             f"| Dạng đầu vào | `{FROZEN_ID}` | `{MIXED_ID}` | Hiệu số | Số fold kém hơn |",
             "|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.format} | {r.frozen_mean:.4f} ± {r.frozen_sd:.4f} | {r.mixed_mean:.4f} ± {r.mixed_sd:.4f} | "
                     f"{r.delta_mean:+.4f} ± {r.delta_sd:.4f} | {r.worse_folds}/{r.n_folds} |")
    lines += ["", f"**Mô hình chọn cho app: `{chosen}`.**", ""] + [f"- {x}" for x in reasons] + [""]
    return "\n".join(lines)


def run(train: pd.DataFrame, texts: dict[str, pd.Series] | None = None, preds_dir: Path = PREDS_DIR,
        fig_dir: Path = FIG_DIR, registry: Path = REGISTRY, require_commit: bool = True, seed: int = SEED) -> dict:
    if not registry_has(REGISTRY_MA, registry, require_commit):
        raise RuntimeError(f"registry has no committed row ma={REGISTRY_MA}; register the selection rule before running")
    out = fig_dir / OUT_NAME
    if out.exists():
        raise RuntimeError(f"{OUT_NAME} already exists; the selection is run once, do not rerun")
    ids, y, fold = train["recruitment_id"].astype(str), train["label"].to_numpy(), train["fold"].to_numpy()
    frozen = {}
    for f in FORMATS:
        p = read_preds(FROZEN_ID, KIND[f], ids, train.set_index("recruitment_id")["fold"], preds_dir).set_index("recruitment_id")
        frozen[f] = predicted_labels(p.loc[ids])
    probs, classes = mixed_oof(train, texts if texts is not None else format_frame(train), seed=seed)
    # cùng quy tắc với predicted_labels: argmax theo thứ tự LABELS, hòa thì lấy nhãn đứng trước
    mixed = {f: np.asarray(LABELS, dtype=object)[proba_in_label_order(probs[f], classes).argmax(axis=1)] for f in FORMATS}
    table = compare(y, fold, frozen, mixed)
    chosen, reasons = decide(table)
    for f in FORMATS:
        write_preds(MIXED_ID, KIND[f], train["recruitment_id"], probs[f], fold=fold, classes=classes, preds_dir=preds_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(table, chosen, reasons, len(train)), encoding="utf-8")
    return {"table": table, "chosen": chosen, "reasons": reasons, "path": out}


def fit_mixed(train: pd.DataFrame, texts: dict[str, pd.Series], seed: int = SEED, cfg: dict = CONFIG,
              text_col: str = TEXT_COL):
    """Pipeline B8 fit trên toàn bộ train trộn ba dạng."""
    y = train["label"].to_numpy()
    X = pd.concat([_inputs(train.assign(**{text_col: texts[f].to_numpy()})) for f in FORMATS], ignore_index=True)
    pipe = build_pipeline("lr", text_col, seed=seed, **split_params(cfg))
    return pipe.fit(X, np.concatenate([y] * len(FORMATS)))


def val_once(train: pd.DataFrame, val: pd.DataFrame, texts: dict[str, pd.Series] | None = None,
             val_text: pd.Series | None = None, preds_dir: Path = PREDS_DIR, fig_dir: Path = FIG_DIR,
             registry: Path = REGISTRY, results: Path = RESULTS_CSV, checkpoint: Path | None = CHECKPOINT,
             require_commit: bool = True, nguoi: str = "Phước", seed: int = SEED) -> dict:
    """Bước 2: val một lần cho b8_lr_mix (dạng có cấu trúc), chỉ khi bước 1 đã chọn b8_lr_mix."""
    step1 = fig_dir / OUT_NAME
    if not step1.exists() or f"**Mô hình chọn cho app: `{MIXED_ID}`.**" not in step1.read_text(encoding="utf-8"):
        raise RuntimeError(f"{OUT_NAME} does not choose {MIXED_ID}; val is only run for the chosen mixed model")
    if not registry_has(VAL_MA, registry, require_commit):
        raise RuntimeError(f"registry has no committed row ma={VAL_MA}; register the val prediction before reading val")
    from src.eval.preds import path_of
    if path_of(MIXED_ID, "val", preds_dir).exists() or (fig_dir / VAL_NAME).exists():
        raise RuntimeError(f"{MIXED_ID} already has val predictions; val is run once, do not rerun")
    if val_text is None:
        from src.data.clean import format_texts
        val_text = format_texts(val, "structured")
    pipe = fit_mixed(train, texts if texts is not None else format_frame(train), seed=seed)
    proba = pipe.predict_proba(_inputs(val.assign(**{TEXT_COL: np.asarray(val_text)})))
    p = proba_in_label_order(proba, pipe.classes_)
    pred = np.asarray(LABELS, dtype=object)[p.argmax(axis=1)]
    ids = val["recruitment_id"].astype(str)
    base = read_preds(FROZEN_ID, "val", ids, preds_dir=preds_dir).set_index("recruitment_id")
    report = evaluate(val["label"].to_numpy(), pred, y_pred_base=predicted_labels(base.loc[ids]), seed=seed)
    write_preds(MIXED_ID, "val", val["recruitment_id"], proba, classes=pipe.classes_, preds_dir=preds_dir)
    row = append_result(report, path=results, nguoi=nguoi, ma=VAL_MA, phien_ban_du_lieu=VERSION, che_do="val",
                        mo_ta="TF-IDF 1-2gram + LR (C=1, balanced) học trên train trộn ba dạng (A2, #217); val dạng có cấu trúc",
                        gia_thuyet="Xem registry.csv dòng A2-val", ghi_chu=f"base = {FROZEN_ID}")
    sha = None
    if checkpoint is not None:
        import hashlib

        import joblib
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, checkpoint)
        sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    lines = ["# A2 bước 2: val một lần cho mô hình của app", "",
             f"`{MIXED_ID}` (chọn ở `{OUT_NAME}`) fit trên toàn bộ train trộn ba dạng, dự đoán val ở dạng có cấu trúc một lần. "
             f"Đăng ký trước ở `registry.csv`, dòng `{VAL_MA}`. KTC 95% bootstrap 1.000 lần theo tin; hiệu số ghép cặp so với "
             f"`{FROZEN_ID}` trên cùng val. Mô hình này không có số test (test đã mở một lần ở G4 cho mô hình đóng băng).", "",
             "| Mô hình | Macro F1 [KTC 95%] | F1 clean | F1 warning | F1 seeding | Hiệu số so với `b8_lr` [KTC 95%] |",
             "|---|---|---|---|---|---|",
             f"| `{MIXED_ID}` | {report['macro_f1']:.4f} [{report['ci_low']:.4f}, {report['ci_high']:.4f}] | {report['f1_clean']:.4f} | "
             f"{report['f1_warning']:.4f} | {report['f1_seeding']:.4f} | {report['delta']:+.4f} "
             f"[{report['delta_ci_low']:+.4f}, {report['delta_ci_high']:+.4f}] |", ""]
    if sha:
        lines += [f"Trọng số cho app: `checkpoints/{MIXED_ID}.joblib` (không commit), SHA-256 `{sha}`.", ""]
    (fig_dir / VAL_NAME).write_text("\n".join(lines), encoding="utf-8")
    return {"report": report, "row": row, "sha256": sha, "path": fig_dir / VAL_NAME}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="A2: choose the app model by CV on the page/post input formats.")
    ap.add_argument("step", nargs="?", choices=("cv", "val"), default="cv",
                    help="cv: step 1, select by CV (default); val: step 2, one val run for the chosen mixed model")
    a = ap.parse_args(argv)
    from src.data.split import load_data
    if a.step == "val":
        res = val_once(load_data("train"), load_data("val"))
        r = res["report"]
        print(f"{MIXED_ID} val Macro F1 {r['macro_f1']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]; "
              f"delta vs {FROZEN_ID} {r['delta']:+.4f} [{r['delta_ci_low']:+.4f}, {r['delta_ci_high']:+.4f}]")
        print(f"Checkpoint sha256 {res['sha256']}\nWrote {res['path']} and one results.csv row")
        return
    res = run(load_data("train"))
    print(res["table"].round(4).to_string(index=False))
    print(f"\nChosen for the app: {res['chosen']}")
    for r in res["reasons"]:
        print(f"  {r}")
    print(f"Wrote {res['path']}")


if __name__ == "__main__":
    main()
