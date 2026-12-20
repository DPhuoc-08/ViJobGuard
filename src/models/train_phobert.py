"""Fine-tune PhoBERT trên 4 fold của train, đánh giá trên fold còn lại (H6, #31). Dùng lại cho CV ở #124.

    python -m src.models.train_phobert --config configs/phobert_fold0.json
    python -m src.models.train_phobert --config configs/phobert_fold0.json --fold 1 --model-id phobert_f1 --no-log

`eval_train=true` (mặc định tắt, #204): sau mỗi epoch đo thêm loss và Macro F1 trên phần train của fold với dropout tắt,
ghi vào log_history dưới khóa `fit_loss`, `fit_macro_f1`. Khi đó hình H6 vẽ đường train bằng hai khóa này (cùng cách đo
với fold giữ lại), không vẽ loss mà Trainer ghi mỗi 50 bước (đo khi dropout bật). Trạng thái RNG được giữ nguyên quanh
lần đo thêm nên quỹ đạo huấn luyện không đổi.

Mọi tham số nằm trong file cấu hình JSON (xem `Config`); cờ dòng lệnh chỉ ghi đè vài khóa để chạy từng fold.
Chạy trên GPU (Kaggle/Colab); trên máy không có torch vẫn import được module này để chạy test phần thuần.

Giao thức (kế hoạch BC2 v3, mục 5): script KHÔNG đọc val và KHÔNG đọc test. Số epoch cố định theo cấu hình,
không chọn "epoch tốt nhất" theo fold giữ lại (chọn theo kết quả của chính tập đánh giá là rò rỉ).

Đầu ra:
    <out_dir>/metrics.json, train_log.json    cấu hình, log_history của Trainer, chỉ số cuối
    <out_dir>/model/                          trọng số (nếu save_model); `checkpoints/` bị .gitignore, không commit
    preds/<model_id>/oof.csv                  xác suất fold giữ lại, định dạng #112 (chỉ có tin của fold này)
    preds/<model_id>/oof_page.csv, oof_post.csv   nếu `formats` có page/post (kế hoạch v4, ghi ngay lúc chạy CV)
    reports/progress2/figures/H6_phobert_loss.png (+ .md)   đường loss train và fold giữ lại (model_id khác phobert_f0 thì
                                              thêm hậu tố `_<model_id>` để không ghi đè hình của fold 0; phần `## Nhận xét` viết tay được giữ)
    reports/progress1/results.csv             một dòng che_do=cv (tắt bằng log_results=false hoặc --no-log)
"""
from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import math
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import LABELS
from src.data.text import INPUT_FORMATS
from src.eval.evaluate import append_result, evaluate
from src.eval.preds import FORMAT_OF, N_FOLDS, write_preds

ROOT = Path(__file__).resolve().parents[2]
KIND_OF_FORMAT = {fmt: kind for kind, fmt in FORMAT_OF.items()}    # structured → oof, page → oof_page, post → oof_post
FIGURES_DIR = ROOT / "reports" / "progress2" / "figures"
FIGURE_NAME = "H6_phobert_loss.png"
DEFAULT_MODEL_ID = "phobert_f0"
N_BOOT = 2000
NOTES_HEADING = "## Nhận xét"


def figure_name(model_id: str) -> str:
    """Tên hình H6: fold 0 mặc định giữ tên cũ; model_id khác có hậu tố riêng để chạy fold khác không ghi đè."""
    return FIGURE_NAME if model_id == DEFAULT_MODEL_ID else FIGURE_NAME.replace(".png", f"_{model_id}.png")



@dataclass
class Config:
    """Tham số một lần chạy. Mặc định là cấu hình của #31: lr 2e-5, 3 epoch, max_len 256, batch 16, seed 42."""
    model_id: str = "phobert_f0"          # preds/<model_id>/...; chữ thường, số, gạch dưới
    fold: int = 0                         # fold giữ lại (cột `fold` của train.csv); huấn luyện trên các fold còn lại
    lr: float = 2e-5
    epochs: int = 3
    batch_size: int = 16
    max_len: int = 256                    # PhoBERT chỉ có 258 vị trí, không tăng lên 512 được
    seed: int = 42
    fp16: bool = True                     # tự tắt nếu không có GPU
    single_gpu: bool = True               # chỉ dùng 1 GPU: Trainer chia batch cho mọi GPU nhìn thấy (2 T4 → batch hiệu dụng 32, loss log gấp đôi)
    weight_decay: float = 0.0             # giữ mặc định của Trainer; chỉnh phải ghi vào registry.csv (#124)
    warmup_ratio: float = 0.0
    eval_batch_size: int = 64
    formats: tuple[str, ...] = ("structured",)    # thêm "page", "post" khi chạy CV cho #124 (kế hoạch v4)
    splits_dir: str | None = None         # Kaggle: /kaggle/input/vijobguard-data
    segmented_dir: str | None = None      # thư mục cache tách từ (data/segmented); Kaggle không có Java thì bắt buộc
    out_dir: str = "checkpoints/phobert_f0"
    preds_dir: str | None = None
    figures_dir: str | None = None
    debug_rows: int = 0                   # > 0: chỉ lấy ngần này tin mỗi phần để chạy thử nhanh; kết quả không dùng làm số liệu
    save_model: bool = True
    log_results: bool = True              # ghi một dòng vào results.csv
    eval_train: bool = False              # đo thêm loss và Macro F1 trên phần train của fold sau mỗi epoch (#204)
    nguoi: str = ""                       # 4 khóa dưới đây bắt buộc khi log_results
    ma: str = ""
    mo_ta: str = ""
    gia_thuyet: str = ""


def load_config(path: str | Path, **overrides) -> Config:
    """Đọc JSON thành Config; khóa lạ báo lỗi (gõ sai tên không bị bỏ qua). overrides (khác None) ghi đè.
    Đổi model_id mà không đặt out_dir thì out_dir = checkpoints/<model_id>, để chạy fold khác không ghi đè fold 0."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    over = {k: v for k, v in overrides.items() if v is not None}
    if "model_id" in over and "out_dir" not in over:
        over["out_dir"] = f"checkpoints/{over['model_id']}"
    return make_config({**raw, **over})


def make_config(raw: dict) -> Config:
    known = {f.name for f in fields(Config)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"unknown config keys {unknown}; expected {sorted(known)}")
    cfg = Config(**raw)
    cfg.formats = tuple(cfg.formats)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    if cfg.fold not in range(N_FOLDS):
        raise ValueError(f"fold must be 0-{N_FOLDS - 1}, got {cfg.fold}")
    bad = [f for f in cfg.formats if f not in INPUT_FORMATS]
    if bad or not cfg.formats or cfg.formats[0] != "structured":
        raise ValueError(f"formats must start with 'structured' and use {list(INPUT_FORMATS)}, got {list(cfg.formats)}")
    if not 1 <= cfg.max_len <= 256:
        raise ValueError(f"max_len must be 1-256 (PhoBERT has 258 positions), got {cfg.max_len}")
    if cfg.log_results:
        missing = [k for k in ("nguoi", "ma", "mo_ta") if not getattr(cfg, k).strip()]
        if missing:
            raise ValueError(f"log_results needs {missing} in the config (results.csv columns); "
                             f"or set log_results=false / --no-log")


# ---------------------------------------------------------------- phần thuần (không cần torch)

def split_fold(train: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(tin huấn luyện, tin fold giữ lại). Fold theo cụm nên hai phần không chung cụm tin gần trùng."""
    held = train["fold"] == fold
    if not held.any() or held.all():
        raise ValueError(f"fold {fold} must select some but not all rows of train")
    return train[~held], train[held]


def softmax(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def labels_from_proba(proba) -> np.ndarray:
    """Nhãn chữ = argmax theo thứ tự LABELS (clean=0, warning=1, seeding=2), cùng quy ước src.eval.preds."""
    return np.asarray(LABELS, dtype=object)[np.asarray(proba).argmax(axis=1)]


def curves(log_history: list[dict]) -> dict:
    """Tách log_history của Trainer: loss huấn luyện theo epoch lẻ (`train`), loss + Macro F1 của fold giữ lại mỗi epoch
    (`held`), và loss + Macro F1 đo thêm trên phần train mỗi epoch (`fit`, chỉ có khi chạy với eval_train; log cũ cho [])."""
    train = [(h["epoch"], h["loss"]) for h in log_history if "loss" in h and "epoch" in h]
    held = [(h["epoch"], h["eval_loss"], h.get("eval_macro_f1")) for h in log_history if "eval_loss" in h]
    fit = [(h["epoch"], h["fit_loss"], h.get("fit_macro_f1")) for h in log_history if "fit_loss" in h]
    return {"train": train, "held": held, "fit": fit}


def plot_loss(log_history: list[dict], fold: int):
    """H6: trái là loss, phải là Macro F1. Đường train là số đo thêm cuối mỗi epoch (`fit`, dropout tắt) nếu log có;
    log cũ không có thì đường train là loss Trainer ghi theo bước (dropout bật) và ô phải chỉ có fold giữ lại."""
    import matplotlib.pyplot as plt

    from src.viz.style import apply_style

    apply_style()
    c = curves(log_history)
    blue, pink = "#2a78d6", "#d55181"        # cặp màu tách bạch cho người mù màu (CLAUDE.md)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    if c["fit"]:
        ep, loss, f1 = zip(*c["fit"])
        label = "Train (4 fold, dropout tắt)"
        ax1.plot(ep, loss, color=blue, marker="s", lw=1.5, label=label)
        ax2.plot(ep, [v if v is not None else math.nan for v in f1], color=blue, marker="s", lw=1.5, label=label)
    elif c["train"]:
        ax1.plot(*zip(*c["train"]), color=blue, lw=1.5, label="Train (mỗi 50 bước)")
    if c["held"]:
        ep, loss, f1 = zip(*c["held"])
        ax1.plot(ep, loss, color=pink, marker="o", lw=1.5, label=f"Fold {fold} (giữ lại)")
        ax2.plot(ep, [v if v is not None else math.nan for v in f1], color=pink, marker="o", lw=1.5,
                 label=f"Fold {fold} (giữ lại)")
        ax2.set_xticks(list(ep))
    ax1.set(xlabel="Epoch", ylabel="Loss (cross-entropy)", title="Loss")
    ax1.legend()
    ax2.set(xlabel="Epoch", ylabel="Macro F1", title="Macro F1" if c["fit"] else f"Macro F1 trên fold {fold}")
    if c["fit"]:
        ax2.legend()
    fig.suptitle(f"PhoBERT fine-tune: huấn luyện trên 4 fold, đánh giá trên fold {fold}")
    fig.tight_layout()
    return fig


def epoch_table_md(log_history: list[dict], fold: int) -> str:
    """Bảng markdown theo epoch cho file H6_*.md: số trong bảng lấy từ log, không gõ tay."""
    c = curves(log_history)
    if not c["fit"]:
        rows = [f"| {e:.0f} | {loss:.4f} | {f1:.4f} |" for e, loss, f1 in c["held"]]
        return "\n".join([f"| Epoch | Loss fold {fold} | Macro F1 fold {fold} |", "|---|---|---|", *rows])
    fit = {round(e): (loss, f1) for e, loss, f1 in c["fit"]}
    rows = [f"| {e:.0f} | {fit[round(e)][0]:.4f} | {loss:.4f} | {fit[round(e)][1]:.4f} | {f1:.4f} |"
            for e, loss, f1 in c["held"]]
    return "\n".join([f"| Epoch | Loss train (dropout tắt) | Loss fold {fold} | Macro F1 train | Macro F1 fold {fold} |",
                      "|---|---|---|---|---|", *rows])


def write_epoch_md(path: Path, table: str) -> None:
    """Ghi bảng theo epoch, giữ nguyên phần `## Nhận xét` viết tay nếu file đã có (chạy lại không làm mất nhận xét)."""
    notes = ""
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if NOTES_HEADING in old:
            notes = "\n" + old[old.index(NOTES_HEADING):].rstrip() + "\n"
    path.write_text(table + "\n" + notes, encoding="utf-8")


def cluster_bootstrap_ci(y_true, y_pred, clusters, n: int = N_BOOT, seed: int = 42, alpha: float = 0.05):
    """KTC percentile của Macro F1, lấy mẫu lại theo CỤM (cluster_id) chứ không theo tin: tin gần trùng nằm cùng cụm
    (và cùng fold) nên lấy mẫu theo tin làm khoảng hẹp hơn thực tế. Lấy mẫu lại theo cluster_id trong fold giữ lại (chỉ cho một fold;
    compare.py không có KTC cho OOF, chỉ trung bình ± sd qua 5 fold)."""
    from src.eval.evaluate import K, _encode_pair, _f1_from_confusion

    t, p = _encode_pair(y_true, y_pred)
    codes, inverse = np.unique(np.asarray(clusters), return_inverse=True)
    per_cluster = np.bincount(inverse * K * K + t * K + p, minlength=len(codes) * K * K).reshape(-1, K, K)
    idx = np.random.default_rng(seed).integers(0, len(codes), size=(n, len(codes)))
    scores = _f1_from_confusion(per_cluster[idx].sum(axis=1)).mean(axis=1)
    lo, hi = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), len(codes)


def result_fields(cfg: Config, report: dict, data_version: str, cluster_ci: tuple | None = None) -> dict:
    """Các cột của dòng results.csv (che_do=cv). cluster_ci = (thấp, cao, số cụm) từ cluster_bootstrap_ci thì điền ktc95
    (KTC theo cụm); không có thì ktc95 để trống và ghi_chu giữ KTC theo tin làm tham khảo."""
    if cluster_ci:
        lo, hi, n_cl = cluster_ci
        ci_note = f"KTC 95% bootstrap theo cụm {lo:.4f}-{hi:.4f} ({n_cl} cụm, {N_BOOT} lần, seed 42)"
    else:
        ci_note = (f"KTC 95% bootstrap theo tin {report['ci_low']:.4f}-{report['ci_high']:.4f} "
                   f"(tham khảo, chưa tính cụm)")
    note = (f"fold {cfg.fold} giữ lại, train 4 fold còn lại; lr {cfg.lr:g}, {cfg.epochs} epoch, batch {cfg.batch_size}, "
            f"max_len {cfg.max_len}, seed {cfg.seed}; {ci_note}; n={report['n_samples']}")
    return dict(nguoi=cfg.nguoi, ma=cfg.ma, mo_ta=cfg.mo_ta, gia_thuyet=cfg.gia_thuyet, phien_ban_du_lieu=data_version,
                che_do="cv", macro_f1=f"{report['macro_f1']:.4f}",
                **({"ktc95": f"{cluster_ci[0]:.4f}-{cluster_ci[1]:.4f}"} if cluster_ci else {}),
                **{f"f1_{label}": f"{report[f'f1_{label}']:.4f}" for label in LABELS}, ghi_chu=note)


def restrict_to_one_gpu(environ: dict) -> None:
    """Chỉ cho PyTorch thấy GPU đầu tiên (gọi trước khi import torch). Đã đặt CUDA_VISIBLE_DEVICES thì giữ GPU đầu của danh sách đó."""
    first = environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    environ["CUDA_VISIBLE_DEVICES"] = first


def training_kwargs(cfg: Config, output_dir: Path, use_fp16: bool, accepted) -> dict:
    """Tham số TrainingArguments. `accepted`: tên tham số của phiên bản transformers đang cài, vì hai tên đã đổi:
    evaluation_strategy → eval_strategy (4.41), warmup_ratio → warmup_steps dạng số thực < 1 (5.x)."""
    kw = dict(output_dir=str(output_dir), learning_rate=cfg.lr, num_train_epochs=cfg.epochs,
              per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=cfg.eval_batch_size,
              weight_decay=cfg.weight_decay, seed=cfg.seed, fp16=use_fp16,
              logging_steps=50, save_strategy="no", report_to="none")
    kw["eval_strategy" if "eval_strategy" in accepted else "evaluation_strategy"] = "epoch"
    kw["warmup_ratio" if "warmup_ratio" in accepted else "warmup_steps"] = cfg.warmup_ratio
    return kw


# ---------------------------------------------------------------- phần cần torch + GPU

@contextlib.contextmanager
def preserve_rng():
    """Khôi phục trạng thái RNG (random, numpy, torch CPU và CUDA) sau một đoạn đo thêm, để đoạn đó không làm đổi thứ tự lô
    hay mặt nạ dropout của các bước huấn luyện sau."""
    import torch

    py, npy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(npy)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def add_fit_eval(trainer, fit_ds) -> None:
    """Gắn callback: sau mỗi lần Trainer đánh giá fold giữ lại (mỗi epoch), đo thêm trên fit_ds ở chế độ eval (dropout tắt,
    không gradient) rồi ghi `fit_loss`, `fit_macro_f1` vào log_history. Dùng `predict` nên không gọi lại on_evaluate."""
    from transformers import TrainerCallback

    class FitEval(TrainerCallback):
        def on_evaluate(self, args, state, control, **kwargs):
            with preserve_rng():
                metrics = trainer.predict(fit_ds, metric_key_prefix="fit").metrics
            trainer.log({"fit_loss": metrics["fit_loss"], "fit_macro_f1": metrics["fit_macro_f1"]})

    trainer.add_callback(FitEval())


def run(cfg: Config) -> dict:
    """Huấn luyện trên các fold khác cfg.fold, dự đoán fold cfg.fold, ghi đầu ra. Trả về chỉ số cuối."""
    import os
    if cfg.single_gpu:
        restrict_to_one_gpu(os.environ)
    import torch
    from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer,
                              TrainingArguments, set_seed)

    from src.data.split import VERSION, load_data
    from src.models.phobert_data import LABEL2ID, MODEL_NAME, PhoBertDataset, get_tokenizer, phobert_texts
    from src.prep import segment

    if cfg.segmented_dir:
        segment.CACHE_DIR = Path(cfg.segmented_dir)       # cache khóa theo nội dung nên dùng chung được; có cache thì không cần Java
    set_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_data("train", splits_dir=cfg.splits_dir)  # chỉ train; không đọc val, test
    fit, held = split_fold(train, cfg.fold)
    if cfg.debug_rows > 0:
        if cfg.log_results:
            raise ValueError("debug_rows is for smoke tests only; set log_results=false (--no-log)")
        fit, held = fit.sample(cfg.debug_rows, random_state=cfg.seed), held.sample(cfg.debug_rows, random_state=cfg.seed)
    print(f"fold {cfg.fold} held out: fit {len(fit):,} / held {len(held):,} posts", flush=True)

    def dataset(df, fmt="structured"):
        return PhoBertDataset(phobert_texts(df, fmt), df["label"], cfg.max_len)

    fit_ds, held_ds = dataset(fit), dataset(held)

    def compute_metrics(eval_pred):
        from src.eval.evaluate import macro_f1
        logits, y = eval_pred
        return {"macro_f1": macro_f1([LABELS[i] for i in y], labels_from_proba(softmax(logits)))}

    use_fp16 = cfg.fp16 and torch.cuda.is_available()
    args = TrainingArguments(**training_kwargs(cfg, out_dir / "trainer", use_fp16,
                                               inspect.signature(TrainingArguments.__init__).parameters))
    if args.train_batch_size != cfg.batch_size:      # batch hiệu dụng phải đúng cấu hình (nhiều GPU làm nhân đôi)
        raise RuntimeError(f"effective train batch {args.train_batch_size} != config batch_size {cfg.batch_size} "
                           f"(n_gpu={args.n_gpu}); use single_gpu=true")
    print(f"n_gpu={args.n_gpu}, effective batch {args.train_batch_size}, fp16={use_fp16}", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    trainer = Trainer(model=model, args=args, train_dataset=fit_ds, eval_dataset=held_ds,
                      data_collator=DataCollatorWithPadding(get_tokenizer()), compute_metrics=compute_metrics)
    if cfg.eval_train:
        add_fit_eval(trainer, fit_ds)
    trainer.train()

    probas = {}
    for fmt in cfg.formats:                                # dự đoán fold giữ lại ở từng dạng đầu vào, không huấn luyện thêm
        ds = held_ds if fmt == "structured" else dataset(held, fmt)
        probas[fmt] = softmax(trainer.predict(ds).predictions)
        kw = {"preds_dir": Path(cfg.preds_dir)} if cfg.preds_dir else {}
        path = write_preds(cfg.model_id, KIND_OF_FORMAT[fmt], held["recruitment_id"], probas[fmt],
                           fold=held["fold"], **kw)
        print(f"wrote {path}", flush=True)

    report = evaluate(held["label"].to_numpy(), labels_from_proba(probas["structured"]))
    history = trainer.state.log_history
    cluster_ci = (cluster_bootstrap_ci(held["label"].to_numpy(), labels_from_proba(probas["structured"]),
                                       held["cluster_id"].to_numpy()) if "cluster_id" in held else None)
    metrics = {"fold": cfg.fold, "macro_f1": report["macro_f1"], "ci": [report["ci_low"], report["ci_high"]],
               "ci_cluster": list(cluster_ci[:2]) if cluster_ci else None,
               **{f"f1_{label}": report[f"f1_{label}"] for label in LABELS}, "n_samples": report["n_samples"],
               "fp16": use_fp16, "data_version": VERSION}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "train_log.json").write_text(json.dumps({"config": asdict(cfg), "log_history": history},
                                                      indent=2), encoding="utf-8")

    from src.viz.style import save_fig
    fig_dir = Path(cfg.figures_dir) if cfg.figures_dir else FIGURES_DIR
    fig_path = save_fig(plot_loss(history, cfg.fold), figure_name(cfg.model_id), figures_dir=fig_dir, close=True)
    write_epoch_md(fig_path.with_suffix(".md"), epoch_table_md(history, cfg.fold))
    print(f"saved {fig_path}", flush=True)

    if cfg.save_model:
        trainer.save_model(str(out_dir / "model"))
        get_tokenizer().save_pretrained(str(out_dir / "model"))
    if cfg.log_results:
        print("results.csv:", append_result(None, **result_fields(cfg, report, VERSION, cluster_ci)), flush=True)
    print(f"fold {cfg.fold}: Macro F1 = {report['macro_f1']:.4f}", flush=True)
    return metrics


def check_fold_override(cfg_fold: int, cfg_model_id: str, fold: int | None, model_id: str | None, no_log: bool) -> None:
    """Chạy fold khác fold trong config thì phải có --model-id mới (nếu không ghi đè preds/, checkpoints/ và hình của
    model_id cũ) và --no-log (dòng results.csv mang mã `ma` của config, mỗi lần chạy mới phải đăng ký registry trước)."""
    if fold is None or fold == cfg_fold:
        return
    if model_id is None or model_id == cfg_model_id:
        raise ValueError(f"--fold {fold} differs from the config fold {cfg_fold}: also pass a new --model-id "
                         f"(not '{cfg_model_id}'), or the outputs of that model_id are overwritten")
    if not no_log:
        raise ValueError(f"--fold {fold} differs from the config fold {cfg_fold}: also pass --no-log "
                         f"(the results.csv row would carry the config's code; register new runs in registry.csv first)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Fine-tune PhoBERT on 4 folds of train, evaluate on the held-out fold.")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--model-id", dest="model_id", default=None)
    ap.add_argument("--out-dir", dest="out_dir", default=None)
    ap.add_argument("--splits-dir", dest="splits_dir", default=None)
    ap.add_argument("--segmented-dir", dest="segmented_dir", default=None)
    ap.add_argument("--no-log", action="store_true", help="do not append to results.csv")
    args = ap.parse_args(argv)
    raw = json.loads(args.config.read_text(encoding="utf-8"))
    try:
        check_fold_override(raw.get("fold", 0), raw.get("model_id", DEFAULT_MODEL_ID), args.fold, args.model_id, args.no_log)
    except ValueError as e:
        ap.error(str(e))
    cfg = load_config(args.config, fold=args.fold, model_id=args.model_id, out_dir=args.out_dir,
                      splits_dir=args.splits_dir, segmented_dir=args.segmented_dir,
                      log_results=False if args.no_log else None)
    run(cfg)


if __name__ == "__main__":
    main()
