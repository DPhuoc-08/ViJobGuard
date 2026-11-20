"""Xuất mô hình B8 cho app (#115): TF-IDF âm tiết 1-2gram + LR class_weight=balanced, fit trên train.

Chỉ dùng train của bản dữ liệu hiện hành; không đọc val hay test. Pipeline của run_baseline có
bước FunctionTransformer trỏ tới hàm của dự án, nên khi pickle thì app phải import được cả
src.models. Script tách bước TF-IDF và LR đã fit ra một Pipeline mới nhận thẳng chuỗi văn bản,
rồi kiểm xác suất của hai pipeline trùng nhau trên train.

Đầu ra (không commit, .gitignore chặn models/):
    models/b8_lr/model.joblib   Pipeline([tfidf, clf]) nhận list[str] văn bản P0
    models/b8_lr/meta.json      cấu hình, phiên bản sklearn, md5 của train, sha256 của model.joblib

    python -m app.export_model                        # fit + lưu + kiểm
    python -m app.export_model --check-format         # thêm bảng lệch train/serve (app/README.md)
    python -m app.export_model --push <user>/<repo>   # tải lên repo PRIVATE trên Hugging Face Hub

Trọng số chỉ được để ở repo private (docs/data_card.md, mục "Mô hình đã huấn luyện và app công khai").
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.data.clean import format_texts, normalize_p0
from src.data.split import SPLITS_DIR, VERSION, load_data, read_md5sums
from src.data.text import DEFAULT_ORDER, INPUT_FORMATS, build_text
from src.models.run_baseline import LR_PARAMS, TFIDF_PARAMS, build_pipeline

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "b8_lr"
OUT_DIR = ROOT / "models" / MODEL_ID
LR_OVERRIDE = {"class_weight": "balanced"}   # cấu hình B8 đã chọn bằng CV (results.csv, "B8 grid 10/12; selected")


def fit_b8(train: pd.DataFrame) -> Pipeline:
    return build_pipeline("lr", lr_params=LR_OVERRIDE).fit(train, train["label"])


def to_text_pipeline(full: Pipeline) -> Pipeline:
    """Pipeline của run_baseline (DataFrame vào) → Pipeline([tfidf, clf]) nhận list[str]."""
    union = full.named_steps["features"]
    if len(union.transformer_list) != 1:
        raise ValueError("expected a text-only pipeline (no extra features)")
    tfidf = union.transformer_list[0][1].named_steps["tfidf"]
    if hasattr(tfidf, "stop_words_"):   # sklearn cũ lưu mọi n-gram df=1 ở đây; không đưa vào file mô hình
        delattr(tfidf, "stop_words_")
    return Pipeline([("tfidf", tfidf), ("clf", full.named_steps["clf"])])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_serve_format(train: pd.DataFrame) -> pd.DataFrame:
    """Macro F1 OOF (5-fold theo `fold`, chỉ train) khi fit trên dạng có cấu trúc và dự đoán fold
    giữ lại ở từng dạng đầu vào (INPUT_FORMATS), cộng cách sai cũ: cả tin (giá trị các trường nối
    lại) đưa vào trường body qua build_text(), các trường khác thành "(trống)"."""
    whole = ["\n".join(str(r[f]).strip() for f in DEFAULT_ORDER if str(r[f]).strip())
             for r in train.to_dict("records")]
    formats = {name: format_texts(train, name).tolist() for name in INPUT_FORMATS}
    formats["free_in_body_build_text"] = [normalize_p0(build_text({"body": t})) for t in whole]
    preds = {k: np.empty(len(train), dtype=object) for k in formats}
    folds = train["fold"].to_numpy()
    for k in sorted(set(folds)):
        m = folds == k
        pipe = to_text_pipeline(fit_b8(train[~m]))
        for name, texts in formats.items():
            preds[name][m] = pipe.predict([t for t, keep in zip(texts, m) if keep])
    y = train["label"].to_numpy()
    rows = []
    for name, p in preds.items():
        dist = pd.Series(p).value_counts(normalize=True)
        rows.append({"format": name, "oof_macro_f1": round(f1_score(y, p.astype(str), average="macro"), 4),
                     **{f"pred_{c}": round(dist.get(c, 0.0), 3) for c in ("clean", "warning", "seeding")}})
    return pd.DataFrame(rows)


def export(out_dir: Path = OUT_DIR) -> dict:
    train = load_data("train")
    full = fit_b8(train)
    model = to_text_pipeline(full)
    p_full, p_text = full.predict_proba(train), model.predict_proba(train["text"].tolist())
    gap = float(np.abs(p_full - p_text).max())
    if gap > 1e-12:
        raise AssertionError(f"exported pipeline differs from the trained one (max |dp| = {gap:.2e})")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.joblib"
    joblib.dump(model, path, compress=3)
    meta = {
        "model_id": MODEL_ID,
        "description": "TF-IDF syllable 1-2gram + LR class_weight=balanced (B8 selected config)",
        "tfidf_params": {k: list(v) if isinstance(v, tuple) else v for k, v in TFIDF_PARAMS.items()},
        "lr_params": {**LR_PARAMS, **LR_OVERRIDE},
        "classes": [str(c) for c in model.classes_],
        "trained_on": f"train ({VERSION}, {len(train)} posts); no val/test",
        "train_md5": read_md5sums(SPLITS_DIR / VERSION).get("train.csv"),
        "input": "list[str] of P0 text; for free text use src.data.clean.preprocess_free_text",
        "sklearn_version": sklearn.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": sha256(path),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB), vocabulary {len(model.named_steps['tfidf'].vocabulary_)}")
    print(f"sha256 {meta['sha256']}; max |dp| vs trained pipeline = {gap:.1e}")
    return meta


def push(repo_id: str, out_dir: Path = OUT_DIR) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)   # chưa có thì tạo private
    info = api.repo_info(repo_id, repo_type="model")
    if not info.private:
        raise SystemExit(f"{repo_id} is public; model weights may only go to a private repo (docs/data_card.md)")
    api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=out_dir, path_in_repo=MODEL_ID,
                      commit_message=f"Upload {MODEL_ID}")
    print(f"Uploaded {out_dir} to {repo_id}/{MODEL_ID} (private)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export the B8 model for the app.")
    ap.add_argument("--check-format", action="store_true", help="print the train/serve format table (train OOF)")
    ap.add_argument("--push", metavar="REPO_ID", help="upload models/b8_lr to this private HF model repo")
    a = ap.parse_args(argv)
    if a.check_format:
        print(check_serve_format(load_data("train")).to_string(index=False))
    export()
    if a.push:
        push(a.push)


if __name__ == "__main__":
    main()
