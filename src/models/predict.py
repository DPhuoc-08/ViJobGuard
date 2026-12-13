"""predict(text): dự đoán nhãn cho MỘT văn bản tự do bằng mô hình đã đóng băng G4 (#130).

    from src.models.predict import predict
    predict("…văn bản tin tuyển dụng…")                      # PhoBERT seed 42, mô hình được chọn (mặc định)
    predict("…", model="b8_lr")                               # LR (B8), nhẹ hơn
    # -> {"label": "warning", "probs": {"clean": 0.2, "warning": 0.7, "seeding": 0.1}}

    python -m src.models.predict --text "…"                   # thử nhanh từ dòng lệnh

Quy ước đầu vào (kế hoạch v4 mục 5, #149): văn bản tự do đi qua `preprocess_free_text()` (làm sạch nền + chuẩn hóa P0),
rồi PhoBERT tách từ thêm. KHÔNG đi qua `build_text()`: đặt cả tin vào một trường và ghi "(trống)" cho các trường còn lại
làm LR đoán 89% là WARNING.

Nạp trọng số: SHA-256 của file được so với `reports/progress2/freeze_manifest.yaml` TRƯỚC khi nạp (joblib là pickle, nạp
file lạ có thể chạy mã tùy ý). Sai hash là từ chối, không có chế độ bỏ qua; chỉ khi gọi tường minh với
`expected_sha256=` (dùng cho test và đo độ trễ trên bản fit lại ở máy khác) mới so với hash đó thay vì manifest.
Trọng số nằm ngoài repo: mặc định `checkpoints/...` theo manifest, hoặc biến môi trường
`VIJOBGUARD_WEIGHTS_<MODEL_ID>` (ví dụ `VIJOBGUARD_WEIGHTS_PHOBERT=D:\\w\\phobert_s42\\model.safetensors`).

PhoBERT: thư mục trọng số chỉ có `model.safetensors`, nên config dựng từ `vinai/phobert-base` (num_labels=3,
clean=0, warning=1, seeding=2) và tokenizer cũng từ đó (tải một lần từ Hugging Face, hoặc đặt
`VIJOBGUARD_PHOBERT_BASE` trỏ tới thư mục cục bộ có config + tokenizer). Cần Java 17 (JAVA_HOME) và thư mục `vncorenlp/`
như `python -m src.prep.segment`. Văn bản người dùng không bao giờ ghi ra đĩa: tách từ ở đây không dùng cache
của `src.prep.segment`.

Nếu file không có ở máy và đặt `HF_MODEL_REPO`, tải từ repo PRIVATE trên Hugging Face Hub bằng `HF_TOKEN` (cho phép theo
docs/data_card.md), đường dẫn `<model_id>/model.safetensors` hoặc `<model_id>/model.joblib` như app/model.py; file tải về
cũng phải khớp SHA-256 của manifest.
"""
import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from src.data.clean import preprocess_free_text
from src.data.load import LABELS
from src.eval.lock import MANIFEST_PATH, ROOT, sha256_file

PHOBERT_BASE = "vinai/phobert-base"
DEFAULT_MODEL = "phobert"          # mô hình được chọn theo luật của nhóm (BC2, mục chọn mô hình)
MAX_LEN = 256                       # PhoBERT có 258 vị trí; 256 đã tính <s> và </s>
PAD_ID = 1
WORD_RE = re.compile(r"\w")
MODEL_ALIASES = {"phobert_s42": "phobert", "lr": "b8_lr"}
FIRST_USE = {}                      # model_id -> Predictor, nạp ở lần dùng đầu


class EmptyTextError(ValueError):
    """Sau khi làm sạch (bỏ emoji, HTML, khoảng trắng) không còn chữ hay số nào."""


class WeightsHashError(ValueError):
    """SHA-256 của file trọng số không khớp manifest: không nạp."""


def manifest_entry(model_id: str, manifest_path: Path = MANIFEST_PATH) -> dict:
    model_id = MODEL_ALIASES.get(model_id, model_id)
    manifest = yaml.safe_load(Path(manifest_path).read_text(encoding="utf-8"))
    for entry in manifest["models"]:
        if entry["model_id"] == model_id:
            return entry
    raise KeyError(f"{model_id!r} is not in {Path(manifest_path).name}; "
                   f"expected one of {[m['model_id'] for m in manifest['models']]}")


def weights_location(entry: dict) -> Path:
    env = os.environ.get(f"VIJOBGUARD_WEIGHTS_{entry['model_id'].upper()}")
    return Path(env) if env else ROOT / entry["weights"]


def download_weights(entry: dict, repo: str) -> Path:
    """Tải file trọng số của một mô hình từ repo private trên Hugging Face Hub; hash được kiểm sau, như file cục bộ."""
    from huggingface_hub import hf_hub_download

    name = f"{entry['model_id']}/model{Path(entry['weights']).suffix}"
    return Path(hf_hub_download(repo, name, token=os.environ.get("HF_TOKEN")))


def verify_weights(path: Path, expected_sha256: str) -> None:
    """Từ chối (WeightsHashError) nếu hash file khác `expected_sha256`; thiếu file thì FileNotFoundError."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"weights not found: {path}")
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise WeightsHashError(f"{path.name}: sha256 {digest[:12]}… != expected {expected_sha256[:12]}…; refusing to load")


def free_text(text: str) -> str:
    """Văn bản tự do → văn bản P0; báo lỗi nếu chẳng còn chữ hay số nào."""
    clean = preprocess_free_text(text if isinstance(text, str) else "")
    if not WORD_RE.search(clean):
        raise EmptyTextError("no letters or digits left after cleaning (emoji, HTML and spaces are removed)")
    return clean


def segment_free_text(clean: str) -> str:
    """Tách từ VnCoreNLP cho PhoBERT, không cache (không ghi văn bản người dùng ra data/segmented/).
    Cùng cách che `</s>` và "_" như src.prep.segment.segmented_fields."""
    from src.prep.segment import SEP, get_model, protect_sep

    out = get_model().annotate_text(protect_sep(clean).replace("_", " "))
    words = " ".join(t["wordForm"] for i in sorted(out) for t in out[i])
    return SEP.join(p.strip(" _") for p in words.split("|"))


def _result(proba: np.ndarray) -> dict:
    """proba theo thứ tự LABELS; nhãn là argmax của xác suất chưa làm tròn."""
    proba = np.asarray(proba, dtype=float)
    return {"label": LABELS[int(proba.argmax())], "probs": {k: round(float(p), 4) for k, p in zip(LABELS, proba)}}


@dataclass
class Predictor:
    """Một mô hình đã nạp và kiểm hash. `proba(clean)` nhận văn bản P0 và trả xác suất (3,) theo thứ tự LABELS."""
    model_id: str
    sha256: str
    proba: Callable[[str], np.ndarray]

    def predict(self, text: str) -> dict:
        return _result(self.proba(free_text(text)))


def _sklearn_proba(pipe) -> Callable[[str], np.ndarray]:
    classes = [str(c) for c in pipe.classes_]
    if sorted(classes) != sorted(LABELS):
        raise ValueError(f"model classes {classes} != {list(LABELS)}")
    order = [classes.index(k) for k in LABELS]

    def proba(clean: str) -> np.ndarray:
        # pipeline B8/M1 đóng băng nhận DataFrame có cột `text` (src.models.run_baseline.TEXT_COL)
        return pipe.predict_proba(pd.DataFrame({"text": [clean]}))[0][order]

    return proba


def _load_sklearn(path: Path) -> Callable[[str], np.ndarray]:
    import joblib
    return _sklearn_proba(joblib.load(path))


def phobert_proba(model, encode: Callable[[list[str]], dict], segment: Callable[[str], str] = segment_free_text
                  ) -> Callable[[str], np.ndarray]:
    """Hàm xác suất từ một mô hình phân loại kiểu Hugging Face (logits theo LABELS), hàm `encode` (văn bản đã tách từ →
    {"input_ids", "attention_mask"}, đã cắt 256 token) và hàm tách từ. Tách riêng để test với encoder nhỏ."""
    import torch

    def proba(clean: str) -> np.ndarray:
        enc = encode([segment(clean)])
        with torch.no_grad():
            logits = model(input_ids=torch.tensor(enc["input_ids"]), attention_mask=torch.tensor(enc["attention_mask"])).logits
        return torch.softmax(logits.float(), dim=-1)[0].numpy()

    return proba


def _load_phobert(path: Path) -> Callable[[str], np.ndarray]:
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForSequenceClassification

    from src.models.phobert_data import encode, from_hub

    base = os.environ.get("VIJOBGUARD_PHOBERT_BASE", PHOBERT_BASE)
    config = from_hub(AutoConfig.from_pretrained, base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
                      label2id={k: i for i, k in enumerate(LABELS)})
    model = AutoModelForSequenceClassification.from_config(config)
    model.load_state_dict(load_file(str(path)), strict=True)   # thiếu hay thừa khóa là lỗi, không đoán
    return phobert_proba(model.eval(), lambda texts: encode(texts, MAX_LEN))


_LOADERS = {"predict_sklearn": _load_sklearn, "predict_phobert": _load_phobert}


def load_predictor(model_id: str = DEFAULT_MODEL, weights_path: Path | None = None, expected_sha256: str | None = None,
                   manifest_path: Path = MANIFEST_PATH) -> Predictor:
    """Nạp mô hình đóng băng: tìm trong manifest, kiểm SHA-256 file trọng số, rồi mới nạp.

    `expected_sha256` chỉ dành cho test và đo đạc trên bản fit lại; mặc định hash lấy từ manifest."""
    entry = manifest_entry(model_id, manifest_path)
    path = Path(weights_path) if weights_path else weights_location(entry)
    if not weights_path and not path.is_file() and os.environ.get("HF_MODEL_REPO"):
        path = download_weights(entry, os.environ["HF_MODEL_REPO"])
    verify_weights(path, expected_sha256 or entry["sha256"])
    loader = _LOADERS[entry["predictor"].split(":")[1]]
    return Predictor(entry["model_id"], sha256_file(path), loader(path))


def get_predictor(model_id: str = DEFAULT_MODEL) -> Predictor:
    model_id = MODEL_ALIASES.get(model_id, model_id)
    if model_id not in FIRST_USE:
        FIRST_USE[model_id] = load_predictor(model_id)
    return FIRST_USE[model_id]


def predict(text: str, model: str = DEFAULT_MODEL) -> dict:
    """Nhãn và xác suất của một văn bản tự do. Trả {"label", "probs": {clean, warning, seeding}}.
    Ném EmptyTextError nếu văn bản không còn chữ hay số sau khi làm sạch."""
    return get_predictor(model).predict(text)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Predict the label of one free-text job post (frozen G4 model).")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="phobert (default), b8_lr or svm")
    ap.add_argument("--weights", type=Path, default=None, help="weights file (default: manifest path or env var)")
    ap.add_argument("--text", required=True)
    args = ap.parse_args(argv)
    print(load_predictor(args.model, args.weights).predict(args.text))


if __name__ == "__main__":
    main()
