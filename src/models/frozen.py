"""Mô hình đóng băng cho G4 (#136): lưu trọng số LR và SVM, và các hàm `predictor` mà src/eval/lock.py gọi.

LR (B8) và SVM (M1) chưa từng được lưu ra file: B8 và M1 chỉ fit lại để ghi preds. Ở đây fit lại ĐÚNG cấu hình đã
chốt trên toàn train (không chọn lại gì), lưu `checkpoints/<model_id>.joblib` (ngoài repo, .gitignore) và in SHA-256 để
chép vào reports/progress2/freeze_manifest.yaml. Trước khi lưu, mô hình dự đoán lại val (chỉ đọc văn bản, không đọc nhãn)
và phải trùng xác suất đã commit ở preds/<model_id>/val.csv (sai lệch ≤ 1e-6); lệch thì dừng, không ghi gì.
Không đọc test.

PhoBERT seed 42 (D14) đã có trọng số từ #124 (`checkpoints/phobert_s42/model/`, SHA-256 trong B19_phobert_final.md);
`predict_phobert` chỉ nạp lại và dự đoán, cùng cách dựng văn bản và tách từ như lúc huấn luyện (`phobert_texts`).

    python -m src.models.frozen            # fit + kiểm val + lưu b8_lr và svm, in SHA-256
    python -m src.models.frozen --models --phobert-weights checkpoints/phobert_s42/model/model.safetensors
                                           # kiểm predict_phobert: dự đoán lại val phải khớp preds/phobert_s42/val.csv
    python -m src.eval.lock --check        # sau khi điền manifest
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.load import LABELS
from src.data.split import VERSION, load_data
from src.eval.preds import PREDS_DIR, PROB_COLS, proba_in_label_order, read_preds
from src.models.b8_baseline import split_params
from src.models.b8_preds import CONFIG as LR_CONFIG
from src.models.run_baseline import TEXT_COL, _inputs, build_pipeline
from src.models.svm import build_svm
from src.eval.evaluate import SEED

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS_DIR = ROOT / "checkpoints"
SVM_CONFIG = dict(ngram_range=(1, 2), C=1.0, class_weight=None)   # cấu hình M1 đã chọn (M1_svm.md)
TOLERANCE = 1e-6
PHOBERT_BATCH = 16
PHOBERT_TOLERANCE = 1e-2   # fp16 (Kaggle) so với fp32 (CPU)


def build(model_id: str, seed: int = SEED):
    """Pipeline chưa fit của mô hình đã chốt."""
    if model_id == "b8_lr":
        return build_pipeline("lr", TEXT_COL, seed=seed, **split_params(LR_CONFIG))
    if model_id == "svm":
        return build_svm(SVM_CONFIG, TEXT_COL, seed=seed)
    raise ValueError(f"unknown model_id {model_id!r}; expected b8_lr or svm")


def proba_labels_order(pipe, features: pd.DataFrame) -> np.ndarray:
    return proba_in_label_order(pipe.predict_proba(_inputs(features)), pipe.classes_)


def freeze(model_id: str, train: pd.DataFrame, val: pd.DataFrame, out_dir: Path = CHECKPOINTS_DIR,
           preds_dir: Path = PREDS_DIR, tol: float = TOLERANCE) -> Path:
    """Fit trên toàn train, kiểm lại xác suất val đã commit, rồi mới lưu joblib. Trả về đường dẫn file trọng số."""
    pipe = build(model_id)
    pipe.fit(_inputs(train), train["label"].to_numpy())
    committed = read_preds(model_id, "val", expected_ids=val["recruitment_id"], preds_dir=preds_dir)
    got = proba_labels_order(pipe, val.drop(columns=["label"], errors="ignore"))
    diff = float(np.abs(got - committed[list(PROB_COLS)].to_numpy()).max())
    if diff > tol:
        raise SystemExit(f"{model_id}: refit differs from preds/{model_id}/val.csv by {diff:.2e} > {tol:g}; not saving")
    path = Path(out_dir) / f"{model_id}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    print(f"{model_id}: val probabilities match the committed file (max diff {diff:.1e}); saved {path.as_posix()}")
    return path


def predict_sklearn(weights_path: Path, features: pd.DataFrame, config: dict) -> np.ndarray:
    """Predictor cho lock.py (LR, SVM): nạp joblib, trả xác suất (n, 3) theo thứ tự LABELS."""
    pipe = joblib.load(weights_path)
    return proba_labels_order(pipe, features)


def predict_phobert(weights_path: Path, features: pd.DataFrame, config: dict) -> np.ndarray:
    """Predictor cho lock.py (PhoBERT seed 42). `weights_path` là model.safetensors trong thư mục mô hình đã lưu.

    Văn bản dựng lại từ các trường theo dạng `features.attrs["input_format"]` bằng `phobert_texts` (giống lúc huấn luyện
    và lúc dự đoán OOF ba dạng), không dùng cột `text` P0."""
    import torch
    from transformers import AutoModelForSequenceClassification

    from src.models.phobert_data import encode, phobert_texts

    fmt = features.attrs.get("input_format", "structured")
    model = AutoModelForSequenceClassification.from_pretrained(str(Path(weights_path).parent)).eval()
    enc = encode(phobert_texts(features, fmt), int(config.get("max_len", 256)))
    pad = 1   # <pad> của PhoBERT
    out = []
    with torch.no_grad():
        for i in range(0, len(enc["input_ids"]), PHOBERT_BATCH):
            ids = enc["input_ids"][i:i + PHOBERT_BATCH]
            width = max(len(x) for x in ids)
            input_ids = torch.tensor([x + [pad] * (width - len(x)) for x in ids])
            mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids])
            out.append(torch.softmax(model(input_ids=input_ids, attention_mask=mask).logits.float(), dim=-1).numpy())
    return np.concatenate(out).astype(float)


def check_phobert(weights_path: Path, val: pd.DataFrame, model_id: str = "phobert_s42", preds_dir: Path = PREDS_DIR,
                  tol: float = PHOBERT_TOLERANCE) -> float:
    """Kiểm predict_phobert trước G4: dự đoán lại val (không đọc nhãn) phải gần preds/phobert_s42/val.csv của #124.
    Sai lệch nhỏ là bình thường (Kaggle chạy fp16 trên GPU, ở đây fp32), nhưng nhãn argmax phải trùng hết."""
    committed = read_preds(model_id, "val", expected_ids=val["recruitment_id"], preds_dir=preds_dir)
    feats = val.drop(columns=["label"], errors="ignore")
    feats.attrs["input_format"] = "structured"
    got = predict_phobert(weights_path, feats, {"max_len": 256})
    ref = committed[list(PROB_COLS)].to_numpy()
    diff = float(np.abs(got - ref).max())
    same = int((got.argmax(axis=1) == ref.argmax(axis=1)).sum())
    print(f"{model_id}: max prob diff vs committed val.csv {diff:.1e}; same argmax {same}/{len(val)}")
    if diff > tol or same != len(val):
        raise SystemExit(f"{model_id}: predict_phobert does not reproduce preds/{model_id}/val.csv; do not open the test set")
    return diff


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Refit the chosen LR and SVM on train, check val, save frozen weights.")
    ap.add_argument("--models", nargs="*", default=["b8_lr", "svm"])
    ap.add_argument("--phobert-weights", type=Path, default=None,
                    help="model.safetensors of PhoBERT seed 42: check predict_phobert against preds/phobert_s42/val.csv")
    ap.add_argument("--version", default=VERSION)
    args = ap.parse_args(argv)
    train, val = load_data("train", args.version), load_data("val", args.version)
    from src.eval.lock import sha256_file
    if args.phobert_weights:
        check_phobert(args.phobert_weights, val)
        print(f"  sha256 {sha256_file(args.phobert_weights)}")
    for mid in args.models:
        path = freeze(mid, train, val)
        print(f"  sha256 {sha256_file(path)}")


if __name__ == "__main__":
    main()
