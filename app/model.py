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
import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path

import joblib
import numpy as np
import yaml

from src.data.clean import preprocess_free_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = os.environ.get("MODEL_ID", "b8_lr")
LABELS = ("clean", "warning", "seeding")
MAX_CHARS = 50_000          # dài hơn thì trả 413; tin dài nhất của train ngắn hơn nhiều
WORD_RE = re.compile(r"\w")
P1_THRESHOLDS = ROOT / "reports/progress2/p1_thresholds.yaml"
log = logging.getLogger(__name__)


class EmptyTextError(ValueError):
    """Sau khi làm sạch (bỏ emoji, HTML, khoảng trắng) không còn chữ hay số nào."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ReviewRule:
    """Ngưỡng rà soát P1 (#126) của một mô hình: độ chắc sau hiệu chuẩn bằng T mà nhỏ hơn τ thì nên xem lại."""
    temperature: float
    tau: float

    def needs_review(self, proba: np.ndarray) -> bool:
        # Cùng công thức với src.eval.calibration.apply_temperature. Không import module đó vì ảnh Docker
        # không có src/eval/; test_app.py kiểm hai bên cho cùng kết quả.
        z = np.log(np.clip(proba, 1e-12, 1.0)) / self.temperature
        e = np.exp(z - z.max())
        return bool((e / e.sum()).max() < self.tau)


@lru_cache
def load_review_rule(model_id: str | None, path: Path = P1_THRESHOLDS) -> ReviewRule | None:
    """T, τ đã đăng ký cho ĐÚNG model_id. Không có thì trả None: app không khuyến nghị, không mượn của mô hình khác."""
    try:
        models = yaml.safe_load(path.read_text(encoding="utf-8"))["models"]
        if model_id not in models:
            return None
        t, tau = models[model_id]["temperature"], models[model_id]["tau"]
        if not all(type(v) in (int, float) and isfinite(v) for v in (t, tau)) or t <= 0 or not 0 <= tau <= 1:
            raise ValueError
        return ReviewRule(t, tau)
    except (OSError, yaml.YAMLError, ValueError, KeyError, TypeError):
        log.warning("P1 thresholds missing or invalid; no review recommendation will be shown")
        return None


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

    def _proba(self, text: str) -> np.ndarray:
        clean = preprocess_free_text(text)
        if not WORD_RE.search(clean):
            raise EmptyTextError("no letters or digits left after cleaning (emoji, HTML and spaces are removed)")
        return self.model.predict_proba([clean])[0]

    def _output(self, proba: np.ndarray) -> dict:
        probs = {str(c): float(p) for c, p in zip(self.model.classes_, proba)}
        label = str(self.model.classes_[proba.argmax()])     # argmax trên xác suất chưa làm tròn
        return {"label": label, "probs": {k: round(probs[k], 4) for k in LABELS}}

    def predict(self, text: str) -> dict:
        return self._output(self._proba(text))

    def predict_with_review(self, text: str) -> tuple[dict, bool | None]:
        """Như predict(), kèm khuyến nghị rà soát P1; None nếu mô hình này chưa có ngưỡng đăng ký."""
        proba = self._proba(text)
        rule = load_review_rule(self.meta.get("model_id"))
        return self._output(proba), None if rule is None else rule.needs_review(proba)


_PREDICTOR: Predictor | None = None


def get_predictor() -> Predictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = Predictor.load()
    return _PREDICTOR
