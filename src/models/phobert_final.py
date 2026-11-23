"""PhoBERT huấn luyện lại trên TOÀN train với nhiều seed, dự đoán val đúng một lần (#124, M3v).

Cấu hình đã chọn bằng CV (M3: lr 3e-5, 4 epoch) không đổi. Mỗi seed:
    1. huấn luyện trên cả 8.437 tin train, KHÔNG đánh giá giữa chừng (không dùng val để theo dõi hay chọn epoch);
    2. sau khi huấn luyện xong mới đọc val, dự đoán một lần, ghi preds/phobert_s<seed>/val.csv;
    3. lưu trọng số ra checkpoints/phobert_s<seed>/model (ngoài repo, .gitignore) và tính SHA-256.
Không đọc test. Tập val chỉ đi vào `predict`, nhãn val chỉ dùng để tính chỉ số sau khi đã có dự đoán.

    # trên GPU (Kaggle): scripts/run_phobert_final_kaggle.py gọi lần lượt từng seed
    python -m src.models.phobert_final train --config configs/phobert_final.json --seed 42 [--splits-dir ... --segmented-dir ...]
    # trên máy: gộp ba seed, ghi preds/phobert/val.csv (seed đại diện), bảng B19 phần val, và dòng results.csv
    python -m src.models.phobert_final summarize --seeds 42 43 44 [--log --nguoi Khang --ma M3v]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import LABELS
from src.eval.evaluate import append_result, evaluate, f1_per_class, macro_f1, paired_bootstrap
from src.eval.preds import OOF_KINDS, PREDS_DIR, PROB_COLS, predicted_labels, read_preds, write_preds
from src.models.train_phobert import Config, load_config, restrict_to_one_gpu, training_kwargs

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS_DIR = ROOT / "checkpoints"
FIGURES_DIR = ROOT / "reports" / "progress2" / "figures"
RESULTS_CSV = ROOT / "reports" / "progress1" / "results.csv"
B19_FINAL_NAME = "B19_phobert_final.md"
WEIGHTS_FILE = "model.safetensors"
DEFAULT_SEEDS = (42, 43, 44)
REPRESENTATIVE_SEED = 42                # seed đại diện: preds/phobert/val.csv cùng mô hình với oof*.csv (Phước chốt, #124)
FINAL_ID = "phobert"
ENSEMBLE_ID = "phobert_ens"            # ensemble ba seed trên val (số chính cho RQ1)
BASELINE_ID = "b8_lr"                   # hệ gốc cho kiểm định có cặp trên val
CV_CONFIG_ID = "phobert_lr3e5"         # cấu hình chọn bằng CV (M3), nguồn của preds/phobert/oof*.csv


def seed_id(seed: int) -> str:
    return f"{FINAL_ID}_s{seed}"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def disable_eval(kw: dict) -> dict:
    """Bỏ đánh giá giữa chừng (Trainer không có eval_dataset). Tên tham số đổi giữa các bản transformers."""
    return {k: ("no" if k in ("eval_strategy", "evaluation_strategy") else v) for k, v in kw.items()}


def val_scores(val_ids: pd.Series, val_labels: pd.Series, preds: pd.DataFrame) -> dict:
    """Macro F1 và F1 từng lớp tính từ file dự đoán đã ghi (đúng thứ tự tin của val), không từ biến trong bộ nhớ."""
    if list(preds["recruitment_id"]) != list(val_ids.astype(str)):
        raise ValueError("val predictions are not in the order of the val split")
    y, p = val_labels.to_numpy(), predicted_labels(preds)
    return {"macro_f1": macro_f1(y, p), **{f"f1_{k}": v for k, v in f1_per_class(y, p).items()}}


def baseline_val(results_csv: Path = RESULTS_CSV) -> tuple[float, str] | None:
    """(Macro F1, KTC 95%) của baseline B8 TF-IDF + LR trên val trong results.csv; None nếu không thấy."""
    import csv
    with open(results_csv, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["ma"] == "B8" and r["che_do"] == "val" and r["mo_ta"].startswith("TF-IDF")]
    return (float(rows[0]["macro_f1"]), rows[0]["ktc95"]) if rows else None


def summarize_seeds(scores: dict[int, dict]) -> dict:
    """Trung bình ± độ lệch chuẩn (ddof = 1) giữa các seed, cho Macro F1 và F1 từng lớp."""
    keys = ["macro_f1", *(f"f1_{k}" for k in LABELS)]
    out = {"n_seeds": len(scores)}
    for k in keys:
        v = np.array([s[k] for s in scores.values()], dtype=float)
        out[k] = float(v.mean())
        out[f"{k}_std"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
    return out


def paired_vs_baseline(val: pd.DataFrame, seeds, preds_dir: Path = PREDS_DIR, baseline_id: str = BASELINE_ID) -> dict[int, dict]:
    """Paired bootstrap trên val của từng seed so với baseline: {seed: {delta, ci_low, ci_high}} (delta = PhoBERT - B8)."""
    ids = val["recruitment_id"]
    base = predicted_labels(read_preds(baseline_id, "val", expected_ids=ids, preds_dir=preds_dir))
    return {s: paired_bootstrap(val["label"].to_numpy(), base,
                                predicted_labels(read_preds(seed_id(s), "val", expected_ids=ids, preds_dir=preds_dir)))
            for s in seeds}


def ensemble_probs(seeds, expected_ids, preds_dir: Path = PREDS_DIR) -> pd.DataFrame:
    """Trung bình xác suất của các seed trên val (cách Hiệp chốt ở #124, sau khi có số val); cột recruitment_id + p_*."""
    dfs = [read_preds(seed_id(s), "val", expected_ids=expected_ids, preds_dir=preds_dir) for s in seeds]
    ids = dfs[0]["recruitment_id"]
    if any(not d["recruitment_id"].equals(ids) for d in dfs):
        raise ValueError("seeds' val predictions are not in the same order")
    proba = np.mean([d[list(PROB_COLS)].astype(float).to_numpy() for d in dfs], axis=0)
    out = pd.DataFrame(proba, columns=list(PROB_COLS))
    out.insert(0, "recruitment_id", ids.to_numpy())
    return out


def ensemble_report(val: pd.DataFrame, ens: pd.DataFrame, preds_dir: Path = PREDS_DIR, baseline_id: str = BASELINE_ID) -> dict:
    """Macro F1, F1 từng lớp, KTC 95% bootstrap theo tin (B18) của ensemble và paired bootstrap so với B8."""
    y = val["label"].to_numpy()
    pred = predicted_labels(ens)
    rep = evaluate(y, pred)
    base = predicted_labels(read_preds(baseline_id, "val", expected_ids=val["recruitment_id"], preds_dir=preds_dir))
    return {**{k: rep[k] for k in ("macro_f1", "ci_low", "ci_high", *(f"f1_{c}" for c in LABELS))},
            "paired": paired_bootstrap(y, base, pred)}


def publish_oof(train: pd.DataFrame, src_id: str = CV_CONFIG_ID, dst_id: str = FINAL_ID, preds_dir: Path = PREDS_DIR) -> None:
    """Chép oof, oof_page, oof_post của cấu hình chọn bằng CV sang preds/<dst_id>/ để cùng thư mục với val.csv (định dạng #112).
    Mỗi file được kiểm với train trước và sau khi ghi."""
    ids = train["recruitment_id"].astype(str)
    folds = pd.Series(train["fold"].to_numpy(), index=ids)
    for kind in OOF_KINDS:
        df = read_preds(src_id, kind, ids, folds, preds_dir)
        write_preds(dst_id, kind, df["recruitment_id"], df[list(PROB_COLS)].to_numpy(), fold=df["fold"], preds_dir=preds_dir)
        read_preds(dst_id, kind, ids, folds, preds_dir)


def b19_final_markdown(cfg: dict, scores: dict[int, dict], summary: dict, hashes: dict[int, str],
                       seconds: dict[int, float], baseline: tuple[float, str] | None, gpu: str, paired: dict[int, dict] | None = None,
                       ens: dict | None = None) -> str:
    rows = [f"| {s} | {sc['macro_f1']:.4f} | {sc['f1_clean']:.4f} | {sc['f1_warning']:.4f} | {sc['f1_seeding']:.4f} | "
            f"{seconds[s] / 60:.1f} | `{hashes[s]}` |" for s, sc in scores.items()]
    base = (f"B8 TF-IDF + LR trên val: {baseline[0]:.4f} (KTC 95% {baseline[1]})." if baseline else "")
    return "\n".join([
        "# B19 (phần val): PhoBERT huấn luyện lại trên toàn train, ba seed (#124, M3v)", "",
        f"Cấu hình chọn bằng CV (M3), không đổi sau khi thấy val: lr {cfg['lr']:g}, {cfg['epochs']} epoch, batch {cfg['batch_size']}, "
        f"`max_len` {cfg['max_len']}, fp16, `vinai/phobert-base`, {gpu}. Huấn luyện trên toàn train (8.437 tin), "
        "không đánh giá giữa chừng; val đọc một lần, sau khi huấn luyện xong, và không dùng để chọn gì.", "",
        "| Seed | Macro F1 val | F1 clean | F1 warning | F1 seeding | Huấn luyện (phút) | SHA-256 trọng số |",
        "|---|---|---|---|---|---|---|", *rows, "",
        f"**Trung bình ba seed: Macro F1 val {summary['macro_f1']:.4f} ± {summary['macro_f1_std']:.4f}** "
        f"(độ lệch chuẩn giữa seed, ddof = 1). F1 từng lớp: clean {summary['f1_clean']:.4f} ± {summary['f1_clean_std']:.4f}, "
        f"warning {summary['f1_warning']:.4f} ± {summary['f1_warning_std']:.4f}, "
        f"seeding {summary['f1_seeding']:.4f} ± {summary['f1_seeding_std']:.4f}.", "",
        *(_ensemble_lines(ens, baseline) if ens else []),
        *(_paired_lines(paired) if paired else []),
        "## Cách báo KTC và hạn chế", "",
        "- Cách báo KTC cho ba seed do Hiệp chốt ở #124: lấy trung bình xác suất của ba seed trên val, argmax, coi là một mô hình PhoBERT, "
        "rồi báo KTC 95% bootstrap theo tin và paired bootstrap so với B8; số đăng ký vẫn là trung bình ± độ lệch chuẩn giữa ba seed "
        "để cho thấy độ ổn định. Cách này được chốt **sau khi đã có số val** (đọc lại các file dự đoán val có sẵn; không huấn luyện lại, "
        "không đọc nhãn val để chọn cấu hình), không phải trước khi chạy như ô 1 của #124 yêu cầu.",
        "- Ensemble cao hơn trung bình seed là hiệu ứng thông thường của ensemble, không phải một phát hiện riêng. "
        "Không dùng KTC của riêng một seed cho kết luận.",
        "- Epoch 4 là biên của lưới epoch và đường Macro F1 theo CV chưa giảm (xem B19 phần CV); chưa biết số epoch lớn hơn có tốt hơn không.",
        f"- Val 1.000 tin có nhiễu lớn: độ lệch chuẩn giữa seed ({summary['macro_f1_std']:.4f}) lớn hơn chênh giữa hai lr ở bước CV.", ""])


def _ensemble_lines(ens: dict, baseline: tuple[float, str] | None) -> list[str]:
    d = ens["paired"]
    contains0 = d["ci_low"] <= 0 <= d["ci_high"]
    base = f" B8 trên val: {baseline[0]:.4f} (KTC 95% {baseline[1]})." if baseline else ""
    return [f"## Ensemble ba seed (trung bình xác suất, `preds/{ENSEMBLE_ID}/val.csv`)", "",
            f"Macro F1 val **{ens['macro_f1']:.4f}**, KTC 95% bootstrap theo tin {ens['ci_low']:.4f}-{ens['ci_high']:.4f}. "
            f"F1 từng lớp: clean {ens['f1_clean']:.4f}, warning {ens['f1_warning']:.4f}, seeding {ens['f1_seeding']:.4f}.{base} "
            f"`preds/{FINAL_ID}/val.csv` là seed {REPRESENTATIVE_SEED} (cùng mô hình với `oof*.csv`, vì P1 #126 học nhiệt độ trên OOF rồi áp lên val); "
            f"ensemble ở `preds/{ENSEMBLE_ID}/val.csv`, từng seed ở `preds/phobert_s*/val.csv`.", "",
            f"So với B8 (paired bootstrap theo tin): Δ {d['delta']:+.4f}, KTC 95% [{d['ci_low']:+.4f}; {d['ci_high']:+.4f}]. "
            + ("KTC chứa 0 nên chưa viết PhoBERT tốt hơn B8 trên val." if contains0 else "KTC không chứa 0."), ""]


def _paired_lines(paired: dict[int, dict]) -> list[str]:
    rows = [f"| {s} | {d['delta']:+.4f} | {d['ci_low']:+.4f} đến {d['ci_high']:+.4f} | "
            f"{'có' if d['ci_low'] <= 0 <= d['ci_high'] else 'không'} |" for s, d in paired.items()]
    n_clear = sum(not (d["ci_low"] <= 0 <= d["ci_high"]) for d in paired.values())
    return ["## So với B8 trên val (paired bootstrap theo tin, từng seed)", "",
            "| Seed | Δ Macro F1 (PhoBERT - B8) | KTC 95% của Δ | KTC chứa 0 |", "|---|---|---|---|", *rows, "",
            f"Chỉ {n_clear}/{len(paired)} seed có KTC của Δ không chứa 0, nên chưa kết luận PhoBERT tốt hơn B8 trên val "
            "chỉ dựa vào từng seed riêng lẻ; xu hướng là cao hơn.", ""]


def result_fields(cfg: dict, summary: dict, ens: dict, nguoi: str, ma: str, data_version: str) -> list[dict]:
    """Hai dòng val: (1) trung bình ba seed (số đăng ký), ktc95 n/a; (2) ensemble ba seed kèm KTC bootstrap (cách Hiệp chốt)."""
    common = dict(nguoi=nguoi, ma=ma, phien_ban_du_lieu=data_version, che_do="val",
                  gia_thuyet="PhoBERT huấn luyện lại trên toàn train vẫn cao hơn baseline B8 trên val (registry M3v)")
    cfg_note = f"batch {cfg['batch_size']}, max_len {cfg['max_len']}"
    mean_row = dict(
        **common,
        mo_ta=f"PhoBERT-base lr {cfg['lr']:g}, {cfg['epochs']} epoch, train toàn bộ, {summary['n_seeds']} seed (trung bình)",
        macro_f1=f"{summary['macro_f1']:.4f}", ktc95="n/a",
        **{f"f1_{k}": f"{summary[f'f1_{k}']:.4f}" for k in LABELS},
        ghi_chu=(f"trung bình {summary['n_seeds']} seed chạy riêng, std giữa seed {summary['macro_f1_std']:.4f}; "
                 f"ktc95 n/a: KTC bootstrap tính cho ensemble (dòng kế); {cfg_note}"))
    d = ens["paired"]
    ens_row = dict(
        **common,
        mo_ta=f"PhoBERT-base lr {cfg['lr']:g}, {cfg['epochs']} epoch, train toàn bộ, ensemble {summary['n_seeds']} seed (trung bình xác suất; model_id {ENSEMBLE_ID})",
        macro_f1=f"{ens['macro_f1']:.4f}", ktc95=f"{ens['ci_low']:.4f}-{ens['ci_high']:.4f}",
        **{f"f1_{k}": f"{ens[f'f1_{k}']:.4f}" for k in LABELS},
        ghi_chu=(f"ktc95 là KTC 95% bootstrap theo tin của ensemble; delta vs B8 {d['delta']:+.4f}, "
                 f"95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]; cách báo chốt sau khi có số val (Hiệp, #124); {cfg_note}"))
    return [mean_row, ens_row]


# ---------------------------------------------------------------- phần cần torch + GPU

def run_seed(cfg: Config) -> dict:
    """Huấn luyện trên toàn train, dự đoán val một lần, lưu trọng số và hash."""
    import inspect
    import os
    if cfg.single_gpu:
        restrict_to_one_gpu(os.environ)
    import torch
    from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer,
                              TrainingArguments, set_seed)

    from src.data.split import VERSION, load_data
    from src.models.phobert_data import LABEL2ID, MODEL_NAME, PhoBertDataset, get_tokenizer, phobert_texts
    from src.models.train_phobert import labels_from_proba, softmax
    from src.prep import segment

    if cfg.segmented_dir:
        segment.CACHE_DIR = Path(cfg.segmented_dir)
    set_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_data("train", splits_dir=cfg.splits_dir)            # chỉ train cho tới khi huấn luyện xong
    fit_ds = PhoBertDataset(phobert_texts(train, "structured"), train["label"], cfg.max_len)
    use_fp16 = cfg.fp16 and torch.cuda.is_available()
    args = TrainingArguments(**disable_eval(training_kwargs(cfg, out_dir / "trainer", use_fp16,
                                                            inspect.signature(TrainingArguments.__init__).parameters)))
    if args.train_batch_size != cfg.batch_size:
        raise RuntimeError(f"effective train batch {args.train_batch_size} != config batch_size {cfg.batch_size} "
                           f"(n_gpu={args.n_gpu}); use single_gpu=true")
    print(f"n_gpu={args.n_gpu}, effective batch {args.train_batch_size}, fp16={use_fp16}", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    trainer = Trainer(model=model, args=args, train_dataset=fit_ds, data_collator=DataCollatorWithPadding(get_tokenizer()))
    trainer.train()

    model_dir = out_dir / "model"                                   # trọng số trước khi đọc val, để lỗi dự đoán không mất lần huấn luyện
    trainer.save_model(str(model_dir))
    get_tokenizer().save_pretrained(str(model_dir))
    digest = sha256_file(model_dir / WEIGHTS_FILE)

    val = load_data("val", splits_dir=cfg.splits_dir)               # đọc val LẦN ĐẦU: chỉ để dự đoán
    val_ds = PhoBertDataset(phobert_texts(val, "structured"), val["label"], cfg.max_len)
    proba = softmax(trainer.predict(val_ds).predictions)
    kw = {"preds_dir": Path(cfg.preds_dir)} if cfg.preds_dir else {}
    path = write_preds(cfg.model_id, "val", val["recruitment_id"], proba, **kw)
    print(f"wrote {path}", flush=True)

    report = evaluate(val["label"].to_numpy(), labels_from_proba(proba))
    history = trainer.state.log_history
    seconds = next((h["train_runtime"] for h in reversed(history) if "train_runtime" in h), float("nan"))
    metrics = {"seed": cfg.seed, "macro_f1": report["macro_f1"], "ci": [report["ci_low"], report["ci_high"]],
               **{f"f1_{k}": report[f"f1_{k}"] for k in LABELS}, "n_samples": report["n_samples"],
               "sha256": digest, "train_seconds": seconds, "n_train": len(train), "fp16": use_fp16, "data_version": VERSION}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "train_log.json").write_text(json.dumps({"config": asdict(cfg), "log_history": history}, indent=2), encoding="utf-8")
    print(f"seed {cfg.seed}: val Macro F1 = {report['macro_f1']:.4f}; sha256 {digest}", flush=True)
    return metrics


# ---------------------------------------------------------------- gộp trên máy (không cần torch)

def summarize(seeds, log: bool, nguoi: str, ma: str, splits_dir, preds_dir: Path = PREDS_DIR,
              checkpoints_dir: Path = CHECKPOINTS_DIR, figures_dir: Path = FIGURES_DIR, results: Path = RESULTS_CSV,
              oof_from: str | None = None) -> dict:
    from src.data.split import VERSION, load_data
    val = load_data("val", splits_dir=splits_dir)
    scores, hashes, seconds = {}, {}, {}
    for s in seeds:
        preds = read_preds(seed_id(s), "val", expected_ids=val["recruitment_id"], preds_dir=preds_dir)
        scores[s] = val_scores(val["recruitment_id"], val["label"], preds)
        m = json.loads((Path(checkpoints_dir) / seed_id(s) / "metrics.json").read_text(encoding="utf-8"))
        if abs(m["macro_f1"] - scores[s]["macro_f1"]) > 2e-3:
            raise ValueError(f"seed {s}: metrics.json F1 {m['macro_f1']:.4f} != F1 from val.csv {scores[s]['macro_f1']:.4f}")
        hashes[s], seconds[s] = m["sha256"], m["train_seconds"]
    summary = summarize_seeds(scores)
    ens_probs = ensemble_probs(seeds, val["recruitment_id"], preds_dir)
    ens = ensemble_report(val, ens_probs, preds_dir)
    write_preds(ENSEMBLE_ID, "val", ens_probs["recruitment_id"], ens_probs[list(PROB_COLS)].to_numpy(), preds_dir=preds_dir)
    read_preds(ENSEMBLE_ID, "val", expected_ids=val["recruitment_id"], preds_dir=preds_dir)
    rep_seed = read_preds(seed_id(REPRESENTATIVE_SEED), "val", expected_ids=val["recruitment_id"], preds_dir=preds_dir)
    write_preds(FINAL_ID, "val", rep_seed["recruitment_id"], rep_seed[list(PROB_COLS)].astype(float).to_numpy(), preds_dir=preds_dir)
    read_preds(FINAL_ID, "val", expected_ids=val["recruitment_id"], preds_dir=preds_dir)
    cfg = json.loads((Path(checkpoints_dir) / seed_id(seeds[0]) / "train_log.json").read_text(encoding="utf-8"))["config"]
    paired = paired_vs_baseline(val, seeds, preds_dir)
    if oof_from:
        publish_oof(load_data("train", splits_dir=splits_dir), oof_from, FINAL_ID, preds_dir)
    md = b19_final_markdown(cfg, scores, summary, hashes, seconds, baseline_val(results), "Kaggle T4, 1 GPU", paired, ens)
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    (Path(figures_dir) / B19_FINAL_NAME).write_text(md, encoding="utf-8")
    if log:
        for fields in result_fields(cfg, summary, ens, nguoi, ma, VERSION):
            append_result(None, path=results, **fields)
    return {"scores": scores, "summary": summary, "ens": ens, "hashes": hashes, "paired": paired}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="PhoBERT full-train, 3 seeds, val once (#124).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True, type=Path)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--splits-dir", default=None)
    t.add_argument("--segmented-dir", default=None)
    s = sub.add_parser("summarize")
    s.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    s.add_argument("--splits-dir", default=None)
    s.add_argument("--log", action="store_true")
    s.add_argument("--nguoi", default="Khang")
    s.add_argument("--ma", default="M3v")
    s.add_argument("--oof-from", default=CV_CONFIG_ID, help="CV config whose oof*.csv go to preds/phobert/ (default: %(default)s)")
    args = ap.parse_args(argv)
    if args.cmd == "train":
        cfg = load_config(args.config, model_id=seed_id(args.seed), out_dir=f"checkpoints/{seed_id(args.seed)}",
                          seed=args.seed, splits_dir=args.splits_dir, segmented_dir=args.segmented_dir)
        run_seed(cfg)
    else:
        out = summarize(args.seeds, args.log, args.nguoi, args.ma, args.splits_dir, oof_from=args.oof_from)
        for sd, sc in out["scores"].items():
            print(f"seed {sd}: Macro F1 val {sc['macro_f1']:.4f}  sha256 {out['hashes'][sd]}")
        for sd, d in out["paired"].items():
            print(f"seed {sd} vs B8: delta {d['delta']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
        sm = out["summary"]
        e = out["ens"]
        print(f"mean {sm['macro_f1']:.4f} ± {sm['macro_f1_std']:.4f}; ensemble {e['macro_f1']:.4f} CI {e['ci_low']:.4f}-{e['ci_high']:.4f}; "
              f"vs B8 {e['paired']['delta']:+.4f} [{e['paired']['ci_low']:+.4f}, {e['paired']['ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
