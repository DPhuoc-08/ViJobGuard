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

Mô hình đã đóng băng (không fit lại, #220): `--from-joblib` nhận file joblib của run_baseline (pipeline nhận
DataFrame), kiểm SHA-256 của file nguồn với KNOWN_SHA256, tách bước TF-IDF + LR như trên, kiểm xác suất trùng
pipeline nguồn trên văn bản train, rồi ghi models/<model_id>/. meta.json giữ cả `source_sha256` (file đóng băng)
lẫn `sha256` (file app tải về). Byte joblib đổi theo lần dump nên hai hash khác nhau; xác suất thì giống hệt.

    python -m app.export_model --from-joblib checkpoints/b8_lr_mix.joblib --model-id b8_lr_mix
    python -m app.export_model --from-joblib checkpoints/b8_lr_mix.joblib --model-id b8_lr_mix --push vijobguard/vijobguard-models

Trọng số chỉ được để ở repo private (docs/data_card.md, mục "Mô hình đã huấn luyện và app công khai").
"""
import argparse
import hashlib
import json
from collections.abc import Sequence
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
MAX_GAP = 1e-12

# SHA-256 của file joblib đóng băng được phép xuất cho app. b8_lr: reports/progress2/freeze_manifest.yaml (G4);
# b8_lr_mix: A2 (#217, PR #248), file Phước gửi, cùng cấu hình B8, học trên train trộn ba dạng.
KNOWN_SHA256 = {
    "b8_lr": "4d7d868f63580a2417d5b096cdf0921fa1e17467a6ff54b0c6700b9f3fb21ff9",
    "b8_lr_mix": "e27388a865db7110b5498a744d2a7c5afffcd7defaebffa348e3e5d7688e294d",
}
FROZEN_INFO = {
    "b8_lr": ("TF-IDF syllable 1-2gram + LR class_weight=balanced (B8), frozen for G4",
              "train (v2, structured format); no val/test; reports/progress2/freeze_manifest.yaml"),
    "b8_lr_mix": ("TF-IDF syllable 1-2gram + LR class_weight=balanced (B8 config), trained on train mixed in three "
                  "input formats (structured, page, post); A2, #217",
                  "train (v2) x 3 formats; no val/test; reports/progress2/figures/A2_app_model_cv.md"),
}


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


def export_frozen(src: Path, model_id: str, texts: Sequence[str], out_dir: Path | None = None,
                  expected_sha256: str | None = None) -> dict:
    """Xuất một mô hình đã đóng băng cho app, không fit lại.

    `src` là joblib của run_baseline (Pipeline nhận DataFrame). `texts`: văn bản để kiểm xác suất của file app trùng
    file nguồn (train; không dùng val/test). Hash nguồn sai, pipeline có đặc trưng ngoài văn bản, hoặc xác suất lệch
    quá MAX_GAP thì dừng, không ghi gì.
    """
    expected = expected_sha256 or KNOWN_SHA256.get(model_id)
    if expected is None:
        raise SystemExit(f"no known sha256 for {model_id!r}; add it to KNOWN_SHA256 (from the freeze record) first")
    src = Path(src)
    digest = sha256(src)
    if digest != expected:
        raise SystemExit(f"{src.name}: sha256 {digest} != expected {expected} for {model_id}; not exporting")
    full = joblib.load(src)
    model = to_text_pipeline(full)
    text_col = full.named_steps["features"].transformer_list[0][1].named_steps["select"].kw_args["text_col"]
    texts = list(texts)
    p_full = full.predict_proba(pd.DataFrame({text_col: texts}))
    p_text = model.predict_proba(texts)
    gap = float(np.abs(p_full - p_text).max())
    if gap > MAX_GAP:
        raise AssertionError(f"exported pipeline differs from {src.name} (max |dp| = {gap:.2e})")

    out_dir = Path(out_dir) if out_dir is not None else ROOT / "models" / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.joblib"
    joblib.dump(model, path, compress=3)
    description, trained_on = FROZEN_INFO.get(model_id, ("frozen run_baseline pipeline", "see freeze record"))
    meta = {
        "model_id": model_id,
        "description": description,
        "classes": [str(c) for c in model.classes_],
        "trained_on": trained_on,
        "source_file": src.name,
        "source_sha256": digest,
        "check": f"max |dp| vs source on {len(texts)} train texts = {gap:.1e}",
        "input": "list[str] of P0 text; for free text use src.data.clean.preprocess_free_text",
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": sha256(path),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB) from {src.name} (sha256 {digest[:8]}..., matches)")
    print(f"app sha256 {meta['sha256']}; max |dp| vs source = {gap:.1e}")
    return meta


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


def push(repo_id: str, out_dir: Path = OUT_DIR, model_id: str = MODEL_ID) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)   # chưa có thì tạo private
    info = api.repo_info(repo_id, repo_type="model")
    if not info.private:
        raise SystemExit(f"{repo_id} is public; model weights may only go to a private repo (docs/data_card.md)")
    api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=out_dir, path_in_repo=model_id,
                      commit_message=f"Upload {model_id}")
    print(f"Uploaded {out_dir} to {repo_id}/{model_id} (private)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Export the B8 model for the app.")
    ap.add_argument("--check-format", action="store_true", help="print the train/serve format table (train OOF)")
    ap.add_argument("--push", metavar="REPO_ID", help="upload models/<model_id> to this private HF model repo")
    ap.add_argument("--from-joblib", type=Path, metavar="PATH",
                    help="export this frozen run_baseline joblib instead of fitting (sha256 must match KNOWN_SHA256)")
    ap.add_argument("--model-id", default=MODEL_ID, help=f"model id for --from-joblib (default {MODEL_ID})")
    a = ap.parse_args(argv)
    if a.from_joblib:
        out_dir = ROOT / "models" / a.model_id
        export_frozen(a.from_joblib, a.model_id, load_data("train")["text"].tolist(), out_dir)
        if a.push:
            push(a.push, out_dir, a.model_id)
        return
    if a.check_format:
        print(check_serve_format(load_data("train")).to_string(index=False))
    export()
    if a.push:
        push(a.push)


if __name__ == "__main__":
    main()
