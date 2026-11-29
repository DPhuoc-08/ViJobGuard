"""Mô hình kết hợp PhoBERT + đặc trưng rủi ro (#116, F2; chạy CV và ablation ở #125, M4).

Kiến trúc: vector ẩn của token đầu `<s>` (vai trò [CLS] ở RoBERTa/PhoBERT) ghép với vector đặc trưng đã chuẩn hóa
(src/features/build_matrix.py), rồi qua MLP một lớp ẩn → 3 lớp. Đây là cách ghép "concat" đơn giản nhất trong
Multimodal-Toolkit (Gu & Budhkar, 2021, "A Package for Learning on Tabular and Text Data with Transformers",
Proceedings of the Third Workshop on Multimodal Artificial Intelligence, NAACL 2021). Encoder được fine-tune
cùng MLP.

Để so sánh RQ2 công bằng, huấn luyện dùng cùng HF `Trainer` như PhoBERT (src/models/train_phobert.py, #159):
tham số TrainingArguments do nơi gọi truyền vào, nên M4 dùng đúng cấu hình đã chốt của M3. Hai mô hình chỉ khác
ở vector đặc trưng và phần đầu MLP.

Mọi thống kê của đặc trưng fit trên phần train của fold (`fold_features`), không đọc fold giữ lại hay nhãn.
Ở dạng "page", "post" và văn bản tự do không có nhóm cờ thiếu (plan-to-w10 v4): `kinds_for()` chỉ cho ghi
`oof_page`, `oof_post` khi biến thể không dùng nhóm `missing`.

Phần nặng (torch, transformers) chỉ import khi dùng, như train_phobert.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.load import LABELS
from src.eval.preds import FORMAT_OF
from src.features.build_matrix import FeatureMatrix

KIND_OF_FORMAT = {fmt: kind for kind, fmt in FORMAT_OF.items()}   # structured → oof, page → oof_page, post → oof_post
HIDDEN = 256
DROPOUT = 0.1


def kinds_for(groups, formats=("structured", "page", "post")) -> list[str]:
    """Loại file OOF ghi được cho một biến thể: dạng phụ chỉ khi biến thể không dùng nhóm cờ thiếu."""
    out = []
    for fmt in formats:
        if fmt not in KIND_OF_FORMAT:
            raise ValueError(f"unknown input format {fmt!r}")
        if fmt == "structured" or "missing" not in groups:
            out.append(KIND_OF_FORMAT[fmt])
    return out


def fold_features(fit: pd.DataFrame, held: pd.DataFrame, groups, formats=("structured",)):
    """Fit FeatureMatrix trên phần train của fold; trả (fm, X_fit, {dạng: X_held})."""
    fm = FeatureMatrix(groups=groups).fit(fit)
    return fm, fm.transform(fit), {fmt: fm.transform(held, input_format=fmt) for fmt in formats}


def phobert_texts(df: pd.DataFrame, input_format: str = "structured") -> pd.Series:
    """Văn bản cho PhoBERT ở một dạng đầu vào: dùng đúng hàm của PhoBERT (phobert_data, #159) để hai mô hình
    nhận cùng văn bản."""
    from src.models.phobert_data import phobert_texts as _phobert_texts
    return _phobert_texts(df, input_format)


# ---------------------------------------------------------------- phần cần torch
def _torch():
    import torch
    return torch


class HybridDataset:
    """Token id (chưa padding) + vector đặc trưng (+ nhãn nếu có). Dùng với `collate`."""

    def __init__(self, encodings: dict, features: np.ndarray, labels=None):
        n = len(encodings["input_ids"])
        if len(features) != n or (labels is not None and len(labels) != n):
            raise ValueError(f"length mismatch: {n} encodings, {len(features)} feature rows, "
                             f"{None if labels is None else len(labels)} labels")
        self.encodings = encodings
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = None if labels is None else [LABELS.index(y) if isinstance(y, str) else int(y) for y in labels]

    def __len__(self):
        return len(self.features)

    def __getitem__(self, i):
        item = {"input_ids": self.encodings["input_ids"][i], "attention_mask": self.encodings["attention_mask"][i],
                "features": self.features[i]}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


def make_collate(pad_token_id: int):
    """Đệm input_ids/attention_mask tới độ dài lớn nhất của batch; xếp chồng features và labels."""
    torch = _torch()

    def collate(batch):
        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[r, :n] = torch.as_tensor(b["input_ids"], dtype=torch.long)
            mask[r, :n] = torch.as_tensor(b["attention_mask"], dtype=torch.long)
        out = {"input_ids": ids, "attention_mask": mask,
               "features": torch.as_tensor(np.stack([b["features"] for b in batch]), dtype=torch.float32)}
        if "labels" in batch[0]:
            out["labels"] = torch.as_tensor([b["labels"] for b in batch], dtype=torch.long)
        return out

    return collate


def HybridClassifier(encoder, n_features: int, n_labels: int = len(LABELS), hidden: int = HIDDEN,
                     dropout: float = DROPOUT):
    """nn.Module: encoder → h(<s>) ‖ features → Linear → GELU → Dropout → Linear. forward trả {"loss", "logits"}."""
    torch = _torch()
    nn = torch.nn

    class _Hybrid(nn.Module):
        def __init__(self):
            super().__init__()
            if n_features < 1:
                raise ValueError("n_features must be >= 1 (use plain PhoBERT when there are no features)")
            self.encoder = encoder
            self.n_features = n_features
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Sequential(nn.Linear(encoder.config.hidden_size + n_features, hidden), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(hidden, n_labels))

        def forward(self, input_ids, attention_mask, features, labels=None):
            if features.shape[-1] != self.n_features:
                raise ValueError(f"expected {self.n_features} features, got {features.shape[-1]}")
            cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
            logits = self.head(torch.cat([self.dropout(cls), features.to(cls.dtype)], dim=-1))
            out = {"logits": logits}
            if labels is not None:
                out["loss"] = nn.functional.cross_entropy(logits, labels)
            return out

    return _Hybrid()


def from_pretrained(n_features: int, model_name: str | None = None, **kw):
    """HybridClassifier với encoder PhoBERT đã huấn luyện sẵn (mặc định vinai/phobert-base)."""
    from transformers import AutoModel

    from src.models.phobert_data import MODEL_NAME
    return HybridClassifier(AutoModel.from_pretrained(model_name or MODEL_NAME), n_features, **kw)


def make_trainer(model, args, train_dataset, eval_dataset=None, pad_token_id: int = 1, compute_metrics=None):
    """HF Trainer cho mô hình kết hợp; `args` là TrainingArguments (cùng cấu hình M3). pad của PhoBERT là 1.

    Dừng nếu Trainer thấy hơn 1 GPU: batch hiệu dụng sẽ nhân lên (2 T4 → 32) và M4 không còn cùng cấu hình M3.
    Gọi `restrict_to_one_gpu(os.environ)` (train_phobert) trước khi import torch."""
    if args.n_gpu > 1:
        raise RuntimeError(f"n_gpu={args.n_gpu}: the effective batch would differ from M3; "
                           "call restrict_to_one_gpu(os.environ) before importing torch")
    from transformers import Trainer

    args.remove_unused_columns = False           # giữ cột features cho collate
    return Trainer(model=model, args=args, train_dataset=train_dataset, eval_dataset=eval_dataset,
                   data_collator=make_collate(pad_token_id), compute_metrics=compute_metrics)


WEIGHTS_FILE = "model.safetensors"
SPEC_FILE = "hybrid.json"
FEATURES_FILE = "features.joblib"


def save_model(model, fm, model_dir) -> None:
    """Lưu đủ để dựng lại mô hình: trọng số, cấu hình encoder, kích thước đầu MLP và FeatureMatrix đã fit.
    `features.joblib` học từ train (từ vựng, trung vị ngành) nên chỉ để ở checkpoints/, không commit."""
    import json
    from pathlib import Path

    import joblib
    from safetensors.torch import save_file

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(model_dir / WEIGHTS_FILE))
    model.encoder.config.save_pretrained(model_dir)
    spec = {"n_features": model.n_features, "hidden": model.head[0].out_features, "dropout": model.dropout.p,
            "groups": list(fm.groups), "feature_names": list(fm.feature_names_)}
    (model_dir / SPEC_FILE).write_text(json.dumps(spec, indent=2), encoding="utf-8")
    joblib.dump(fm, model_dir / FEATURES_FILE)


def load_model(model_dir):
    """(mô hình ở chế độ eval, FeatureMatrix) từ thư mục do `save_model` ghi. Chỉ nạp thư mục do nhóm tạo
    (joblib chạy được mã tùy ý khi nạp)."""
    import json
    from pathlib import Path

    import joblib
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    model_dir = Path(model_dir)
    spec = json.loads((model_dir / SPEC_FILE).read_text(encoding="utf-8"))
    model = HybridClassifier(AutoModel.from_config(AutoConfig.from_pretrained(model_dir)), spec["n_features"],
                             hidden=spec["hidden"], dropout=spec["dropout"])
    model.load_state_dict(load_file(str(model_dir / WEIGHTS_FILE)))
    fm = joblib.load(model_dir / FEATURES_FILE)
    if list(fm.feature_names_) != spec["feature_names"]:
        raise ValueError(f"{model_dir}: features.joblib does not match {SPEC_FILE}")
    return model.eval(), fm


def predict_proba(model, dataset, batch_size: int = 64, pad_token_id: int = 1, device=None) -> np.ndarray:
    """Xác suất (n, 3) theo thứ tự LABELS, không cần Trainer (dùng cho fold giữ lại, các dạng phụ, app)."""
    torch = _torch()
    device = device or next(model.parameters()).device
    collate = make_collate(pad_token_id)
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = collate([dataset[i] for i in range(start, min(start + batch_size, len(dataset)))])
            batch.pop("labels", None)
            logits = model(**{k: v.to(device) for k, v in batch.items()})["logits"]
            out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, len(LABELS)), dtype=np.float32)
