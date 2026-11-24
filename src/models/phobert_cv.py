"""Gộp kết quả CV 5 fold của PhoBERT, chọn cấu hình (lr, epoch) và ghi B19 (#124, M3). Phần thuần, không cần torch hay GPU.

Mỗi fold k của cấu hình `<id>` do `train_phobert.py` chạy riêng (Kaggle, `scripts/run_phobert_cv_kaggle.py`) và để lại
    preds/<id>_f<k>/{oof,oof_page,oof_post}.csv     chỉ có tin của fold k
    checkpoints/<id>_f<k>/{metrics.json,train_log.json}
Module này gộp 5 fold thành preds/<id>/{oof,oof_page,oof_post}.csv (định dạng #112, kiểm lại bằng `read_preds`),
tính Macro F1 từng fold TỪ file OOF đã gộp, đường Macro F1 theo epoch từ log, rồi chọn cấu hình theo luật đã đăng ký
trong reports/progress2/registry.csv (M3):

    (lr, epoch) có Macro F1 trung bình 5 fold cao nhất; hòa trong 0,002 thì chọn lr thấp hơn, rồi epoch ít hơn.

Chỉ đọc train: KHÔNG đọc val và test.

    python -m src.models.phobert_cv --models phobert_lr2e5 phobert_lr3e5            # gộp, chọn, ghi B19 (chưa ghi results)
    python -m src.models.phobert_cv --models phobert_lr2e5 phobert_lr3e5 --log      # thêm mỗi cấu hình một dòng che_do=cv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from src.data.load import LABELS
from src.eval.evaluate import append_result, f1_per_class, macro_f1
from src.eval.preds import N_FOLDS, OOF_KINDS, PREDS_DIR, PROB_COLS, predicted_labels, read_preds, write_preds

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS_DIR = ROOT / "checkpoints"
FIGURES_DIR = ROOT / "reports" / "progress2" / "figures"
RESULTS_CSV = ROOT / "reports" / "progress1" / "results.csv"
B19_NAME = "B19_phobert_cv.md"
TIE_TOL = 0.002                      # luật chọn (registry M3): hòa trong 0,002 thì lr thấp, rồi epoch ít
EPOCH_TOL = 0.05                     # Trainer ghi epoch tròn (1.0, 2.0, ...) lúc đánh giá; lệch hơn thế là log lạ
CONFIG_KEYS_THAT_MAY_DIFFER = {"fold", "model_id", "out_dir", "preds_dir", "figures_dir"}


def fmt_lr(lr: float) -> str:
    """2e-05 → "2e-5" (cùng cách viết với registry và tên cấu hình)."""
    return f"{lr:g}".replace("e-0", "e-")


def fold_id(model_id: str, fold: int) -> str:
    """model_id của riêng fold: `phobert_lr2e5` → `phobert_lr2e5_f3` (cùng quy ước chữ thường, số, gạch dưới)."""
    return f"{model_id}_f{fold}"


# ---------------------------------------------------------------- gộp 5 fold thành OOF

def merge_folds(model_id: str, train: pd.DataFrame, kinds=OOF_KINDS, preds_dir: Path = PREDS_DIR) -> dict[str, pd.DataFrame]:
    """Ghép preds/<id>_f<k>/<kind>.csv (k = 0-4) thành preds/<id>/<kind>.csv rồi kiểm lại với train.

    Mỗi file fold phải có đúng các tin của fold đó (id và cột `fold` khớp train); fold thiếu hoặc sai thì báo lỗi, không ghi gì.
    Trả về {kind: DataFrame đã đọc lại}.
    """
    ids = train["recruitment_id"].astype(str)
    folds = pd.Series(train["fold"].to_numpy(), index=ids)
    out = {}
    for kind in kinds:
        parts = []
        for k in range(N_FOLDS):
            held = folds[folds == k]
            if held.empty:
                raise ValueError(f"train has no rows in fold {k}")
            parts.append(read_preds(fold_id(model_id, k), kind, held.index, held, preds_dir))
        merged = pd.concat(parts, ignore_index=True)
        write_preds(model_id, kind, merged["recruitment_id"], merged[list(PROB_COLS)].to_numpy(),
                    fold=merged["fold"], preds_dir=preds_dir)
        out[kind] = read_preds(model_id, kind, ids, folds, preds_dir)      # kiểm lại file đã ghi, không tin bộ nhớ
    return out


def fold_scores(oof: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Macro F1 và F1 từng lớp của mỗi fold, tính từ bảng OOF đã gộp; nhãn thật lấy từ train. Index = fold."""
    truth = train.set_index(train["recruitment_id"].astype(str))["label"]
    rows = {}
    for k, part in oof.groupby("fold"):
        y, pred = truth.loc[part["recruitment_id"]].to_numpy(), predicted_labels(part)
        rows[int(k)] = {"macro_f1": macro_f1(y, pred), **{f"f1_{c}": v for c, v in f1_per_class(y, pred).items()},
                        "n": len(part)}
    df = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    df.index.name = "fold"
    if list(df.index) != list(range(N_FOLDS)):
        raise ValueError(f"expected folds 0-{N_FOLDS - 1}, got {list(df.index)}")
    return df


def summarize(scores: pd.DataFrame) -> dict:
    """Trung bình và độ lệch chuẩn (ddof=1, như các dòng B8) giữa các fold."""
    return {"mean": float(scores["macro_f1"].mean()), "std": float(scores["macro_f1"].std(ddof=1)),
            **{f"f1_{c}": float(scores[f"f1_{c}"].mean()) for c in LABELS}}


# ---------------------------------------------------------------- đường epoch và chọn cấu hình

def epoch_curve(log_history: list[dict]) -> dict[int, float]:
    """{epoch nguyên: Macro F1 fold giữ lại} từ log_history của Trainer (khóa `eval_macro_f1`)."""
    curve = {}
    for h in log_history:
        if "eval_macro_f1" not in h:
            continue
        epoch = round(h["epoch"])
        if abs(h["epoch"] - epoch) > EPOCH_TOL:
            raise ValueError(f"evaluation logged at non-integer epoch {h['epoch']}")
        curve[epoch] = float(h["eval_macro_f1"])
    if not curve:
        raise ValueError("log_history has no eval_macro_f1 entries")
    return curve


def mean_curve(curves: dict[int, dict[int, float]]) -> pd.DataFrame:
    """Gộp đường epoch của các fold: cột `mean` và `std` (ddof=1), kèm `f<k>` từng fold. Index = epoch.

    Báo lỗi nếu thiếu fold hoặc các fold không có cùng tập epoch (lịch giảm lr khác nhau thì không gộp được).
    """
    if sorted(curves) != list(range(N_FOLDS)):
        raise ValueError(f"need curves for folds 0-{N_FOLDS - 1}, got {sorted(curves)}")
    epochs = {k: tuple(sorted(c)) for k, c in curves.items()}
    if len(set(epochs.values())) != 1:
        raise ValueError(f"folds have different epochs: {epochs}")
    df = pd.DataFrame({f"f{k}": pd.Series(curves[k]) for k in sorted(curves)}).sort_index()
    out = pd.DataFrame({"mean": df.mean(axis=1), "std": df.std(axis=1, ddof=1)}).join(df)
    out.index.name = "epoch"
    return out


def choose_config(candidates: dict[str, dict], tol: float = TIE_TOL) -> dict:
    """Chọn (mô hình, epoch). candidates = {model_id: {"lr": float, "curve": mean_curve(...)}}.

    Lấy mọi cặp (lr, epoch) có trung bình trong `tol` so với cặp cao nhất; trong số đó chọn lr thấp nhất, rồi epoch ít nhất.
    Trả về dict: model_id, lr, epoch, mean, std, best_mean (cao nhất thật), tied (số cặp trong ngưỡng).
    """
    pairs = [(c["lr"], int(e), mid, float(r["mean"]), float(r["std"]))
             for mid, c in candidates.items() for e, r in c["curve"].iterrows()]
    if not pairs:
        raise ValueError("no candidates")
    best = max(p[3] for p in pairs)
    near = [p for p in pairs if p[3] >= best - tol - 1e-12]       # 1e-12: sai số làm tròn số thực ở đúng biên 0,002
    lr, epoch, mid, mean, std = min(near, key=lambda p: (p[0], p[1]))
    return {"model_id": mid, "lr": lr, "epoch": epoch, "mean": mean, "std": std, "best_mean": best, "tied": len(near)}


def needs_rerun(choice: dict, total_epochs: int) -> bool:
    """Lịch giảm lr phụ thuộc tổng số epoch, nên epoch chọn khác tổng epoch đã chạy thì phải chạy lại 5 fold với epochs = epoch chọn."""
    return choice["epoch"] != total_epochs


# ---------------------------------------------------------------- đọc log, B19, results

def load_fold_logs(model_id: str, checkpoints_dir: Path = CHECKPOINTS_DIR) -> dict[int, dict]:
    """{fold: train_log.json} của 5 fold; báo lỗi nếu thiếu hoặc cấu hình giữa các fold khác nhau ngoài fold/đường dẫn."""
    logs = {}
    for k in range(N_FOLDS):
        path = Path(checkpoints_dir) / fold_id(model_id, k) / "train_log.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found (fold {k} of {model_id} has not been run or copied back)")
        logs[k] = json.loads(path.read_text(encoding="utf-8"))
        if logs[k]["config"]["fold"] != k:
            raise ValueError(f"{path}: log is for fold {logs[k]['config']['fold']}, not {k}")
    ref = {a: b for a, b in logs[0]["config"].items() if a not in CONFIG_KEYS_THAT_MAY_DIFFER}
    for k in range(1, N_FOLDS):
        cur = {a: b for a, b in logs[k]["config"].items() if a not in CONFIG_KEYS_THAT_MAY_DIFFER}
        if cur != ref:
            diff = sorted(a for a in ref if ref[a] != cur.get(a))
            raise ValueError(f"{model_id}: fold {k} was run with a different config than fold 0 ({diff})")
    return logs


def train_seconds(log_history: list[dict]) -> float:
    """Thời gian huấn luyện của một fold = `train_runtime` ở dòng tổng kết của Trainer."""
    runtimes = [h["train_runtime"] for h in log_history if "train_runtime" in h]
    if len(runtimes) != 1:
        raise ValueError(f"expected one train_runtime in log_history, found {len(runtimes)}")
    return float(runtimes[0])


def check_last_epoch(curve: dict[int, float], score: float, tol: float = 2e-3) -> bool:
    """F1 epoch cuối trong log phải khớp F1 tính lại từ OOF (cùng mô hình, cùng fold); lệch nhỏ do fp16/padding."""
    return abs(curve[max(curve)] - score) <= tol


def baseline_cv(results_csv: Path = RESULTS_CSV) -> tuple[float, str] | None:
    """(Macro F1 CV, ghi chú) của dòng baseline B8 được chọn ("selected") trong results.csv; None nếu không thấy."""
    with open(results_csv, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["ma"] == "B8" and r["che_do"] == "cv" and "selected" in r["ghi_chu"]]
    return (float(rows[0]["macro_f1"]), rows[0]["ghi_chu"]) if rows else None


def b19_markdown(models: dict[str, dict], choice: dict, baseline: tuple[float, str] | None, gpu: str) -> str:
    """Nội dung B19. models = {model_id: {"cfg", "scores", "curve", "seconds", "summary"}} theo thứ tự lr tăng.
    Số trong bảng và nhận xét đều tính từ dữ liệu truyền vào, không gõ tay."""
    first = next(iter(models.values()))["cfg"]
    lines = ["# B19: PhoBERT theo CV 5 fold, chọn cấu hình (#124)", "",
             "Chỉ dùng train (5 fold theo cột `fold`, tách theo cụm tin gần trùng); không đọc val và test. "
             "Dự đoán OOF ở `preds/<model_id>/{oof,oof_page,oof_post}.csv`; Macro F1 từng fold tính lại từ file `oof.csv` đã gộp. "
             "Độ lệch chuẩn là giữa 5 fold (ddof = 1).", "",
             "## Tham số", "",
             "| Mô hình | lr | Epoch | Batch | `max_len` | Seed | fp16 | Weight decay | Warmup | Dạng đầu vào |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for mid, m in models.items():
        c = m["cfg"]
        lines.append(f"| `{mid}` | {fmt_lr(c['lr'])} | {c['epochs']} | {c['batch_size']} | {c['max_len']} | {c['seed']} | "
                     f"{c['fp16']} | {c['weight_decay']:g} | {c['warmup_ratio']:g} | {', '.join(c['formats'])} |")
    lines += ["", f"Mô hình: `vinai/phobert-base`, tách từ VnCoreNLP, GPU: {gpu}. Mỗi fold huấn luyện trên 4 fold còn lại.", "",
              "## Thời gian huấn luyện (phút, mỗi fold)", "",
              "| Mô hình | " + " | ".join(f"Fold {k}" for k in range(N_FOLDS)) + " | Tổng |",
              "|---|" + "---|" * (N_FOLDS + 1)]
    for mid, m in models.items():
        s = [m["seconds"][k] / 60 for k in range(N_FOLDS)]
        lines.append(f"| `{mid}` | " + " | ".join(f"{v:.1f}" for v in s) + f" | {sum(s):.1f} |")
    lines += ["", "## Macro F1 theo epoch (trung bình ± độ lệch chuẩn giữa 5 fold)", "",
              "| Mô hình | " + " | ".join(f"Epoch {e}" for e in first_curve(models).index) + " |",
              "|---|" + "---|" * len(first_curve(models))]
    for mid, m in models.items():
        lines.append(f"| `{mid}` | " + " | ".join(f"{r['mean']:.4f} ± {r['std']:.4f}" for _, r in m["curve"].iterrows()) + " |")
    lines += ["", "## Macro F1 từng fold (epoch cuối, từ `oof.csv`)", "",
              "| Mô hình | " + " | ".join(f"Fold {k}" for k in range(N_FOLDS)) + " | Trung bình ± std | F1 clean | F1 warning | F1 seeding |",
              "|---|" + "---|" * (N_FOLDS + 4)]
    for mid, m in models.items():
        sc, sm = m["scores"], m["summary"]
        lines.append(f"| `{mid}` | " + " | ".join(f"{v:.4f}" for v in sc["macro_f1"]) +
                     f" | {sm['mean']:.4f} ± {sm['std']:.4f} | " + " | ".join(f"{sm[f'f1_{c}']:.4f}" for c in LABELS) + " |")
    lines += ["", "## Cấu hình chọn", "",
              f"`{choice['model_id']}` (lr {fmt_lr(choice['lr'])}), epoch {choice['epoch']}: Macro F1 CV {choice['mean']:.4f} ± {choice['std']:.4f}. "
              f"Luật (registry M3): cặp (lr, epoch) có trung bình cao nhất ({choice['best_mean']:.4f}); "
              f"hòa trong {TIE_TOL:g} thì chọn lr thấp, rồi epoch ít ({choice['tied']} cặp trong ngưỡng)."]
    total = models[choice["model_id"]]["cfg"]["epochs"]
    if needs_rerun(choice, total):
        lines.append(f"Epoch chọn ({choice['epoch']}) khác số epoch đã chạy ({total}); lịch giảm lr phụ thuộc tổng số epoch, "
                     f"nên phải chạy lại 5 fold với `epochs = {choice['epoch']}` trước khi dùng cấu hình này.")
    lines += ["", "## Nhận xét", ""]
    lines += notes(models, choice, baseline)
    last_epoch = int(first_curve(models).index[-1])
    if choice["epoch"] == last_epoch or any(int(m["curve"]["mean"].idxmax()) == last_epoch for m in models.values()):
        lines += ["", "## Hạn chế", "",
                  f"- Epoch {choice['epoch']} là biên của lưới epoch (lưới chỉ chạy tới epoch {last_epoch}) và đường Macro F1 trung bình "
                  "chưa giảm, nên chưa biết số epoch tốt nhất có lớn hơn không. Không huấn luyện thêm (ngoài kế hoạch #124); "
                  "báo cáo ghi đây là hạn chế.",
                  f"- Lưới chỉ có {len(models)} giá trị lr; chênh giữa các lr nhỏ hơn độ lệch chuẩn giữa fold nên lựa chọn lr "
                  "không chắc chắn."]
    return "\n".join(lines) + "\n"


def first_curve(models: dict[str, dict]) -> pd.DataFrame:
    return next(iter(models.values()))["curve"]


def notes(models: dict[str, dict], choice: dict, baseline: tuple[float, str] | None) -> list[str]:
    """2-3 câu nhận xét, mọi con số lấy từ dữ liệu."""
    out = []
    ends = {mid: m["curve"].iloc[-1] for mid, m in models.items()}
    last = int(first_curve(models).index[-1])
    out.append("- Macro F1 ở epoch " + str(last) + ": " + "; ".join(
        f"lr {fmt_lr(models[mid]['cfg']['lr'])} đạt {r['mean']:.4f}" for mid, r in ends.items()) + ".")
    for mid, m in models.items():
        cur = m["curve"]["mean"]
        peak = int(cur.idxmax())
        rel = "còn tăng ở epoch cuối" if peak == int(cur.index[-1]) else f"đạt đỉnh ở epoch {peak} rồi giảm hoặc phẳng"
        out.append(f"- lr {fmt_lr(m['cfg']['lr'])}: đường trung bình {rel} (đỉnh {cur.max():.4f}).")
    if baseline:
        gap = choice["mean"] - baseline[0]
        out.append(f"- So với baseline TF-IDF + LR (B8, CV {baseline[0]:.4f}), cấu hình chọn {'cao hơn' if gap >= 0 else 'thấp hơn'} "
                   f"{abs(gap):.4f}; chênh lệch này chưa so với độ lệch chuẩn giữa fold ({choice['std']:.4f}) bằng kiểm định có cặp.")
    return out


def result_fields(cfg: dict, scores: pd.DataFrame, data_version: str, nguoi: str, ma: str) -> dict:
    """Cột của dòng results.csv (che_do=cv) cho một cấu hình đã chạy đủ 5 fold: Macro F1 trung bình các fold,
    kiểu dòng B8 (`std ...; folds ...` trong ghi_chu, KTC để trống vì không dùng KTC cho CV)."""
    s = summarize(scores)
    note = (f"OOF 5 fold theo cột fold của {data_version}, epoch cuối; lr {fmt_lr(cfg['lr'])}, {cfg['epochs']} epoch, batch {cfg['batch_size']}, "
            f"max_len {cfg['max_len']}, seed {cfg['seed']}; std {s['std']:.4f}; folds " +
            " ".join(f"{v:.4f}" for v in scores["macro_f1"]))
    return dict(nguoi=nguoi, ma=ma, mo_ta=f"PhoBERT-base fine-tune lr {fmt_lr(cfg['lr'])}, {cfg['epochs']} epoch, CV 5 fold",
                gia_thuyet=cfg.get("gia_thuyet", ""), phien_ban_du_lieu=data_version, che_do="cv",
                macro_f1=f"{s['mean']:.4f}", **{f"f1_{c}": f"{s[f'f1_{c}']:.4f}" for c in LABELS}, ghi_chu=note)


# ---------------------------------------------------------------- dòng lệnh

def main(argv: list[str] | None = None) -> None:
    from src.data.split import VERSION, load_data

    ap = argparse.ArgumentParser(description="Merge the 5 PhoBERT folds, choose (lr, epoch) and write B19 (reads train only).")
    ap.add_argument("--models", nargs="+", required=True, help="config ids, e.g. phobert_lr2e5 phobert_lr3e5")
    ap.add_argument("--nguoi", default=None, help="results.csv `nguoi` (default: from the fold config)")
    ap.add_argument("--ma", default=None, help="results.csv `ma` (default: from the fold config)")
    ap.add_argument("--log", action="store_true", help="append one che_do=cv row per model to results.csv")
    ap.add_argument("--gpu", default="Kaggle T4, 1 GPU")
    ap.add_argument("--splits-dir", default=None)
    ap.add_argument("--preds-dir", type=Path, default=PREDS_DIR)
    ap.add_argument("--checkpoints-dir", type=Path, default=CHECKPOINTS_DIR)
    ap.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    ap.add_argument("--results", type=Path, default=RESULTS_CSV)
    args = ap.parse_args(argv)

    train = load_data("train", splits_dir=args.splits_dir)             # chỉ train
    models = {}
    for mid in args.models:
        logs = load_fold_logs(mid, args.checkpoints_dir)
        oof = merge_folds(mid, train, preds_dir=args.preds_dir)
        scores = fold_scores(oof["oof"], train)
        curves = {k: epoch_curve(logs[k]["log_history"]) for k in range(N_FOLDS)}
        for k in range(N_FOLDS):
            if not check_last_epoch(curves[k], scores.loc[k, "macro_f1"]):
                raise ValueError(f"{mid} fold {k}: log says {curves[k][max(curves[k])]:.4f} at the last epoch "
                                 f"but oof.csv gives {scores.loc[k, 'macro_f1']:.4f}")
        models[mid] = {"cfg": logs[0]["config"], "scores": scores, "summary": summarize(scores), "curve": mean_curve(curves),
                       "seconds": {k: train_seconds(logs[k]["log_history"]) for k in range(N_FOLDS)}}
        print(f"{mid}: Macro F1 CV {models[mid]['summary']['mean']:.4f} ± {models[mid]['summary']['std']:.4f}", flush=True)

    models = dict(sorted(models.items(), key=lambda kv: kv[1]["cfg"]["lr"]))
    choice = choose_config({mid: {"lr": m["cfg"]["lr"], "curve": m["curve"]} for mid, m in models.items()})
    print(f"chosen: {choice['model_id']} epoch {choice['epoch']} (mean {choice['mean']:.4f})", flush=True)
    if needs_rerun(choice, models[choice["model_id"]]["cfg"]["epochs"]):
        print(f"NOTE: chosen epoch differs from the {models[choice['model_id']]['cfg']['epochs']} epochs run; "
              "rerun 5 folds with that epochs value", flush=True)

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    path = args.figures_dir / B19_NAME
    path.write_text(b19_markdown(models, choice, baseline_cv(args.results) if args.results.exists() else None, args.gpu),
                    encoding="utf-8")
    print(f"wrote {path}", flush=True)

    if args.log:
        for mid, m in models.items():
            cfg = m["cfg"]
            fields = result_fields(cfg, m["scores"], VERSION, args.nguoi or cfg["nguoi"], args.ma or cfg["ma"])
            print("results.csv:", append_result(None, path=args.results, **fields), flush=True)


if __name__ == "__main__":
    main()
