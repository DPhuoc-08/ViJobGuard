"""Nạp mô hình và dự đoán cho app.

Thứ tự tìm mô hình:
1. Thư mục cục bộ `$MODEL_DIR/<MODEL_ID>/` (mặc định `models/`), có model.joblib + meta.json
   (sinh bằng `python -m app.export_model`).
2. Nếu không có và đặt `HF_MODEL_REPO`: tải từ repo PRIVATE trên Hugging Face Hub bằng `HF_TOKEN`
   (trên Space, token để trong Settings → Secrets). Trọng số không nằm trong repo của Space.

sha256 của model.joblib phải khớp meta.json, nếu không thì từ chối chạy (luật mục 5: app cuối kỳ
phải dùng đúng file có hash đã ghi).

App không lưu văn bản người dùng nhập: không ghi log nội dung, không ghi file.
"""
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import joblib

from src.data.clean import preprocess_free_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = os.environ.get("MODEL_ID", "b8_lr")
LABELS = ("clean", "warning", "seeding")
MAX_CHARS = 50_000          # dài hơn thì trả 413; tin dài nhất của train ngắn hơn nhiều
WORD_RE = re.compile(r"\w")


class EmptyTextError(ValueError):
    """Sau khi làm sạch (bỏ emoji, HTML, khoảng trắng) không còn chữ hay số nào."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _locate(model_id: str) -> tuple[Path, Path]:
    local = Path(os.environ.get("MODEL_DIR", ROOT / "models")) / model_id
    if (local / "model.joblib").exists():
        return local / "model.joblib", local / "meta.json"
    repo = os.environ.get("HF_MODEL_REPO")
    if not repo:
        raise FileNotFoundError(f"no model at {local} and HF_MODEL_REPO is not set; "
                                "run `python -m app.export_model` or set HF_MODEL_REPO and HF_TOKEN")
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN")
    get = lambda name: Path(hf_hub_download(repo, f"{model_id}/{name}", token=token))  # noqa: E731
    return get("model.joblib"), get("meta.json")


@dataclass
class Predictor:
    model: object
    meta: dict

    @classmethod
    def load(cls, model_id: str = MODEL_ID) -> "Predictor":
        model_path, meta_path = _locate(model_id)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        digest = _sha256(model_path)
        if digest != meta.get("sha256"):
            raise ValueError(f"{model_path.name}: sha256 {digest[:12]}… does not match meta.json")
        model = joblib.load(model_path)
        if sorted(map(str, model.classes_)) != sorted(LABELS):
            raise ValueError(f"model classes {list(model.classes_)} != {list(LABELS)}")
        return cls(model=model, meta=meta)

    def predict(self, text: str) -> dict:
        clean = preprocess_free_text(text)
        if not WORD_RE.search(clean):
            raise EmptyTextError("no letters or digits left after cleaning (emoji, HTML and spaces are removed)")
        proba = self.model.predict_proba([clean])[0]
        probs = {str(c): float(p) for c, p in zip(self.model.classes_, proba)}
        label = str(self.model.classes_[proba.argmax()])     # argmax trên xác suất chưa làm tròn
        return {"label": label, "probs": {k: round(probs[k], 4) for k in LABELS}}


_PREDICTOR: Predictor | None = None


def get_predictor() -> Predictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = Predictor.load()
    return _PREDICTOR
