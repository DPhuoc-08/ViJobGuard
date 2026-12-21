"""Huấn luyện mô hình kết hợp PhoBERT + đặc trưng rủi ro: CV, toàn train, dự đoán val (#125, M4).

Giao thức theo dòng M4 của reports/progress2/registry.csv (commit trước khi chạy):
- cấu hình như M3 (configs/hybrid.json): lr 3e-5 cho cả encoder và đầu MLP, 4 epoch, batch 16, max_len 256, fp16, 1 GPU;
  MLP 256, dropout 0,1; không dò tham số;
- CV: đặc trưng fit trong phần train của fold; ablation (bỏ lần lượt từng nhóm) chỉ chạy CV;
- toàn train: seed 42/43/44; val chỉ được đọc MỘT lần, sau khi cả ba seed đã huấn luyện xong (`predict-val`).
  Có thể lưu riêng checkpoint `nomissing` cho RQ3 sau khi đăng ký lượt chạy.
Không đọc test.

    # trên GPU (Kaggle): scripts/run_hybrid_kaggle.py gọi lần lượt
    python -m src.models.hybrid_train fold --variant full --fold 0 [--splits-dir ... --segmented-dir ...]
    python -m src.models.hybrid_train full --seed 42                    # huấn luyện toàn train, KHÔNG đọc val
    python -m src.models.hybrid_train predict-val --seeds 42 43 44      # đọc val một lần, dự đoán bằng cả ba mô hình
    # gộp và viết B20 trên máy: python -m src.models.hybrid_report
    # RQ3: checkpoint văn bản tự do, chỉ dùng toàn train
    python -m src.models.hybrid_train full --variant nomissing --seed 42

Đầu ra:
    preds/<id>_f<k>/{oof[,oof_page,oof_post]}.csv     fold giữ lại (bị .gitignore); page/post chỉ ở biến thể bỏ nhóm `missing`
    checkpoints/<id>_f<k>/{metrics.json,train_log.json}
    checkpoints/hybrid_s<seed>/{model/,metrics.json,train_log.json}
    checkpoints/hybrid_nomissing_s<seed>/{model/,metrics.json,train_log.json}
    preds/hybrid_s<seed>/val.csv
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from src.data.load import LABELS
from src.eval.preds import FORMAT_OF, write_preds
from src.features.build_matrix import GROUPS
from src.models import hybrid
from src.models.phobert_final import disable_eval, sha256_file
from src.models.train_phobert import (KIND_OF_FORMAT, Config, labels_from_proba, restrict_to_one_gpu, softmax,
                                      split_fold, training_kwargs, validate_config)

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS_DIR = ROOT / "checkpoints"
DEFAULT_CONFIG = ROOT / "configs" / "hybrid.json"
DEFAULT_SEEDS = (42, 43, 44)
FINAL_ID = "hybrid"                      # bản đủ đặc trưng; preds/hybrid/ (đầu ra của #125)
ENSEMBLE_ID = "hybrid_ens"


def _without(group: str) -> tuple[str, ...]:
    return tuple(g for g in GROUPS if g != group)


# biến thể → (model_id, nhóm đặc trưng, nhóm bị bỏ). "nomissing" chạy trước và là bản dùng cho page/post, app.
VARIANTS = {
    "full": (FINAL_ID, GROUPS, None),
    "nomissing": ("hybrid_nomissing", _without("missing"), "missing"),
    "nosalary": ("hybrid_nosalary", _without("salary"), "salary"),
    "nokeyword": ("hybrid_nokeyword", _without("keyword"), "keyword"),
    "noobfuscation": ("hybrid_noobfuscation", _without("obfuscation"), "obfuscation"),
    # đối chứng (registry M4-ctl): cùng kiến trúc, số tham số và khởi tạo như bản đủ, nhưng mọi đặc trưng bằng 0.
    # Bản đủ − đối chứng là tác dụng của đặc trưng, không lẫn tác dụng của đầu MLP.
    "control": ("hybrid_control", GROUPS, None),
}
CONTROL = "control"
ABLATIONS = tuple(v for v in VARIANTS if v not in ("full", CONTROL))
FULL_TRAIN_VARIANTS = ("full", "nomissing")


@dataclass
class HybridConfig(Config):
    """Như Config của PhoBERT, thêm biến thể và đầu MLP. `groups`, `model_id`, `formats` suy ra từ `variant`."""
    variant: str = "full"
    groups: tuple[str, ...] = GROUPS
    hidden: int = hybrid.HIDDEN
    dropout: float = hybrid.DROPOUT


# khóa không được đặt trong file cấu hình: suy ra từ biến thể, fold hoặc seed
DERIVED_KEYS = ("model_id", "groups", "formats", "out_dir", "variant")


def seed_id(seed: int, variant: str = "full") -> str:
    return f"{VARIANTS[variant][0]}_s{seed}"


def formats_of(groups) -> tuple[str, ...]:
    """Dạng đầu vào ghi được OOF: structured; thêm page, post khi biến thể không dùng nhóm `missing`."""
    return tuple(FORMAT_OF[k] for k in hybrid.kinds_for(groups))


def make_config(path: str | Path = DEFAULT_CONFIG, variant: str = "full", **overrides) -> HybridConfig:
    """Đọc JSON, gắn biến thể. overrides (khác None) ghi đè: fold, seed, splits_dir, segmented_dir, model_id, out_dir..."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {tuple(VARIANTS)}")
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {f.name for f in fields(HybridConfig)}
    bad = sorted((set(raw) - known) | (set(raw) & set(DERIVED_KEYS)))
    if bad:
        raise ValueError(f"unknown or derived config keys {bad}")
    model_id, groups, _ = VARIANTS[variant]
    over = {k: v for k, v in overrides.items() if v is not None}
    values = {**raw, "variant": variant, "model_id": model_id, "groups": groups, "formats": formats_of(groups), **over}
    values.setdefault("out_dir", str(CHECKPOINTS_DIR / values["model_id"]))
    cfg = HybridConfig(**values)
    cfg.formats, cfg.groups = tuple(cfg.formats), tuple(cfg.groups)
    validate_config(cfg)
    return cfg


def fold_config(path, variant: str, fold: int, **overrides) -> HybridConfig:
    mid = f"{VARIANTS[variant][0]}_f{fold}" if variant in VARIANTS else None
    overrides.setdefault("out_dir", str(CHECKPOINTS_DIR / mid) if mid else None)
    return make_config(path, variant, fold=fold, model_id=mid, **overrides)


def seed_config(path, seed: int, *, variant: str = "full", **overrides) -> HybridConfig:
    """Cấu hình toàn train cho bản đủ đặc trưng hoặc checkpoint RQ3."""
    if variant not in FULL_TRAIN_VARIANTS:
        raise ValueError(f"unsupported full train variant {variant!r}; expected one of {FULL_TRAIN_VARIANTS}")
    model_id = seed_id(seed, variant)
    overrides.setdefault("out_dir", str(CHECKPOINTS_DIR / model_id))
    return make_config(path, variant, seed=seed, model_id=model_id, **overrides)


# ---------------------------------------------------------------- phần cần torch (GPU khi chạy thật)

def encodings_of(df, input_format: str, max_len: int):
    """(token id của các tin ở một dạng đầu vào, pad id): cùng văn bản và tokenizer như PhoBERT."""
    from src.models.phobert_data import encode, get_tokenizer

    return encode(hybrid.phobert_texts(df, input_format), max_len), get_tokenizer().pad_token_id


def save_tokenizer(model_dir: Path) -> None:
    from src.models.phobert_data import get_tokenizer

    get_tokenizer().save_pretrained(str(model_dir))


def _setup(cfg: HybridConfig):
    """Gọi trước khi dùng torch: 1 GPU, cache tách từ, seed (trước from_pretrained để đầu MLP khởi tạo lặp lại được)."""
    if cfg.single_gpu:
        restrict_to_one_gpu(os.environ)
    from transformers import set_seed

    from src.prep import segment

    if cfg.segmented_dir:
        segment.CACHE_DIR = Path(cfg.segmented_dir)
    set_seed(cfg.seed)


def _training_args(cfg: HybridConfig, out_dir: Path, evaluate_each_epoch: bool):
    import torch
    from transformers import TrainingArguments

    use_fp16 = cfg.fp16 and torch.cuda.is_available()
    kw = training_kwargs(cfg, out_dir / "trainer", use_fp16, inspect.signature(TrainingArguments.__init__).parameters)
    args = TrainingArguments(**(kw if evaluate_each_epoch else disable_eval(kw)))
    if args.train_batch_size != cfg.batch_size:
        raise RuntimeError(f"effective train batch {args.train_batch_size} != config batch_size {cfg.batch_size} "
                           f"(n_gpu={args.n_gpu}); use single_gpu=true")
    print(f"n_gpu={args.n_gpu}, effective batch {args.train_batch_size}, fp16={use_fp16}", flush=True)
    return args, use_fp16


def _metrics_fn(eval_pred):
    from src.eval.evaluate import macro_f1

    logits, y = eval_pred
    return {"macro_f1": macro_f1([LABELS[i] for i in y], labels_from_proba(softmax(logits)))}


def _write_logs(out_dir: Path, metrics: dict, cfg: HybridConfig, history: list) -> None:
    (out_dir / "train_log.json").write_text(json.dumps({"config": asdict(cfg), "log_history": history}, indent=2),
                                            encoding="utf-8")
    # metrics.json ghi sau cùng: script Kaggle coi file này là dấu hiệu lần chạy đã xong
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def run_fold(cfg: HybridConfig) -> dict:
    """Huấn luyện trên các fold khác cfg.fold, dự đoán fold cfg.fold ở các dạng trong cfg.formats."""
    _setup(cfg)
    from src.data.split import VERSION, load_data
    from src.eval.evaluate import evaluate

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train = load_data("train", splits_dir=cfg.splits_dir)             # chỉ train; không đọc val, test
    fit, held = split_fold(train, cfg.fold)
    if cfg.debug_rows > 0:
        fit, held = fit.sample(cfg.debug_rows, random_state=cfg.seed), held.sample(cfg.debug_rows, random_state=cfg.seed)
    print(f"{cfg.variant} fold {cfg.fold} held out: fit {len(fit):,} / held {len(held):,} posts", flush=True)

    fm, X_fit, X_held = hybrid.fold_features(fit, held, cfg.groups, cfg.formats)     # fit chỉ trên phần train của fold
    if cfg.variant == CONTROL:
        X_fit, X_held = X_fit * 0, {f: x * 0 for f, x in X_held.items()}
        print("control: every feature set to 0", flush=True)
    print(f"{fm.n_features_} features, groups {list(cfg.groups)}", flush=True)
    enc_fit, pad = encodings_of(fit, "structured", cfg.max_len)
    fit_ds = hybrid.HybridDataset(enc_fit, X_fit, fit["label"])
    held_sets = {f: hybrid.HybridDataset(encodings_of(held, f, cfg.max_len)[0], X_held[f], held["label"])
                 for f in cfg.formats}

    args, use_fp16 = _training_args(cfg, out_dir, evaluate_each_epoch=True)
    model = hybrid.from_pretrained(fm.n_features_, hidden=cfg.hidden, dropout=cfg.dropout)
    # đánh giá mỗi epoch chỉ để có đường loss/F1 như M3; số epoch cố định, không chọn epoch tốt nhất
    trainer = hybrid.make_trainer(model, args, fit_ds, held_sets["structured"], pad_token_id=pad,
                                  compute_metrics=_metrics_fn)
    trainer.train()

    probas = {}
    for fmt, ds in held_sets.items():
        probas[fmt] = softmax(trainer.predict(ds).predictions)
        kw = {"preds_dir": Path(cfg.preds_dir)} if cfg.preds_dir else {}
        path = write_preds(cfg.model_id, KIND_OF_FORMAT[fmt], held["recruitment_id"], probas[fmt], fold=held["fold"], **kw)
        print(f"wrote {path}", flush=True)

    report = evaluate(held["label"].to_numpy(), labels_from_proba(probas["structured"]))
    metrics = {"variant": cfg.variant, "fold": cfg.fold, "macro_f1": report["macro_f1"],
               **{f"f1_{k}": report[f"f1_{k}"] for k in LABELS}, "n_samples": report["n_samples"],
               "n_features": fm.n_features_, "feature_names": fm.feature_names_, "fp16": use_fp16, "data_version": VERSION}
    _write_logs(out_dir, metrics, cfg, trainer.state.log_history)
    print(f"{cfg.variant} fold {cfg.fold}: Macro F1 = {report['macro_f1']:.4f}", flush=True)
    return metrics


def train_full(cfg: HybridConfig) -> dict:
    """Huấn luyện trên toàn train và lưu mô hình. Không đọc val (val đọc ở `predict_val`, sau khi đủ ba seed)."""
    _setup(cfg)
    from src.data.split import VERSION, load_data
    from src.features.build_matrix import FeatureMatrix

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train = load_data("train", splits_dir=cfg.splits_dir)
    if cfg.debug_rows > 0:
        train = train.sample(cfg.debug_rows, random_state=cfg.seed)
    fm = FeatureMatrix(groups=cfg.groups).fit(train)
    enc, pad = encodings_of(train, "structured", cfg.max_len)
    fit_ds = hybrid.HybridDataset(enc, fm.transform(train), train["label"])

    args, use_fp16 = _training_args(cfg, out_dir, evaluate_each_epoch=False)
    model = hybrid.from_pretrained(fm.n_features_, hidden=cfg.hidden, dropout=cfg.dropout)
    trainer = hybrid.make_trainer(model, args, fit_ds, pad_token_id=pad)
    trainer.train()

    model_dir = out_dir / "model"
    hybrid.save_model(trainer.model, fm, model_dir)
    save_tokenizer(model_dir)
    digest = sha256_file(model_dir / hybrid.WEIGHTS_FILE)
    history = trainer.state.log_history
    seconds = next((h["train_runtime"] for h in reversed(history) if "train_runtime" in h), float("nan"))
    metrics = {"seed": cfg.seed, "sha256": digest, "train_seconds": seconds, "n_train": len(train),
               "n_features": fm.n_features_, "feature_names": fm.feature_names_, "fp16": use_fp16, "data_version": VERSION}
    _write_logs(out_dir, metrics, cfg, history)
    print(f"seed {cfg.seed}: trained on {len(train):,} posts; sha256 {digest}", flush=True)
    return metrics


def predict_val(path=DEFAULT_CONFIG, seeds=DEFAULT_SEEDS, checkpoints_dir: Path = CHECKPOINTS_DIR,
                splits_dir: str | None = None, segmented_dir: str | None = None, preds_dir: Path | None = None,
                batch_size: int = 64) -> dict[int, float]:
    """Đọc val một lần và dự đoán bằng mô hình của mọi seed. Từ chối nếu thiếu seed chưa huấn luyện xong,
    hoặc đã có file val của một seed (val đã được đọc). Trả về {seed: Macro F1} và ghi vào metrics.json."""
    cfg = seed_config(path, seeds[0], segmented_dir=segmented_dir)
    _setup(cfg)
    import torch

    from src.data.split import load_data
    from src.eval.evaluate import macro_f1
    from src.eval.preds import PREDS_DIR, path_of

    preds_dir = Path(preds_dir or PREDS_DIR)
    dirs = {s: Path(checkpoints_dir) / seed_id(s) for s in seeds}
    unfinished = [s for s, d in dirs.items()
                  if not (d / "metrics.json").exists() or not (d / "model" / hybrid.WEIGHTS_FILE).exists()]
    if unfinished:
        raise RuntimeError(f"seeds {unfinished} are not trained yet; val is read only after all seeds are trained")
    done = [s for s in seeds if path_of(seed_id(s), "val", preds_dir).exists()]
    if done:
        raise RuntimeError(f"val predictions already exist for seeds {done}; val is predicted only once (registry M4)")
    metrics = {s: json.loads((d / "metrics.json").read_text(encoding="utf-8")) for s, d in dirs.items()}
    for s, d in dirs.items():
        if sha256_file(d / "model" / hybrid.WEIGHTS_FILE) != metrics[s]["sha256"]:
            raise RuntimeError(f"seed {s}: weights do not match the sha256 recorded after training")

    val = load_data("val", splits_dir=splits_dir)                     # đọc val LẦN ĐẦU: chỉ để dự đoán
    enc, pad = encodings_of(val, "structured", cfg.max_len)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    probas = {}
    for s, d in dirs.items():
        model, fm = hybrid.load_model(d / "model")
        ds = hybrid.HybridDataset(enc, fm.transform(val))
        probas[s] = hybrid.predict_proba(model.to(device), ds, batch_size=batch_size, pad_token_id=pad)
        del model
    scores = {}
    for s, proba in probas.items():                                   # ghi sau khi đã dự đoán đủ mọi seed
        print(f"wrote {write_preds(seed_id(s), 'val', val['recruitment_id'], proba, preds_dir=preds_dir)}", flush=True)
        scores[s] = macro_f1(val["label"].to_numpy(), labels_from_proba(proba))
        metrics[s]["val_macro_f1"] = scores[s]
        (dirs[s] / "metrics.json").write_text(json.dumps(metrics[s], indent=2), encoding="utf-8")
        print(f"seed {s}: val Macro F1 = {scores[s]:.4f}", flush=True)
    return scores


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Hybrid PhoBERT + risk features: CV fold, full train, val prediction (#125).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fold", "full", "predict-val"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        p.add_argument("--splits-dir", default=None)
        p.add_argument("--segmented-dir", default=None)
        if name == "fold":
            p.add_argument("--variant", choices=tuple(VARIANTS), required=True)
            p.add_argument("--fold", type=int, required=True)
        elif name == "full":
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--variant", choices=FULL_TRAIN_VARIANTS, default="full")
        else:
            p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    args = ap.parse_args(argv)
    dirs = {"splits_dir": args.splits_dir, "segmented_dir": args.segmented_dir}
    if args.cmd == "fold":
        run_fold(fold_config(args.config, args.variant, args.fold, **dirs))
    elif args.cmd == "full":
        train_full(seed_config(args.config, args.seed, variant=args.variant, **dirs))
    else:
        predict_val(args.config, args.seeds, **dirs)


if __name__ == "__main__":
    main()
