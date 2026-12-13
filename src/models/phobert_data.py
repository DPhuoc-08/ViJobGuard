"""Chuẩn bị đầu vào cho PhoBERT: dựng văn bản, tokenize và cắt ở 256 token."""
import pandas as pd
from torch.utils.data import Dataset

from src.data.clean import normalize_p0
from src.data.load import LABELS
from src.data.text import build_texts
from src.prep.segment import SEP, segmented_fields

MODEL_NAME = "vinai/phobert-base"
MAX_LEN = 256   # PhoBERT có 258 vị trí; 256 đã tính cả <s> và </s>
LABEL2ID = {label: i for i, label in enumerate(LABELS)}   # clean=0, warning=1, seeding=2

_tokenizer = None

GATED_HINT = (f"{MODEL_NAME} is a gated repo on Hugging Face: set the HF_TOKEN environment variable to a read-only "
              f"token of an account that has accepted its terms at https://huggingface.co/{MODEL_NAME} (#240)")


def from_hub(load, name: str, **kw):
    """Gọi `load(name, **kw)` (ví dụ AutoTokenizer.from_pretrained); lỗi gated/401 được đổi thành OSError nói rõ cần HF_TOKEN."""
    try:
        return load(name, **kw)
    except OSError as e:
        msg = str(e)
        if "gated repo" in msg or "401" in msg:
            raise OSError(f"{GATED_HINT}. Original error: {msg.splitlines()[0] if msg else type(e).__name__}") from e
        raise


def get_tokenizer():
    """Nạp tokenizer ở lần gọi đầu tiên; các lần sau dùng lại."""
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer
        _tokenizer = from_hub(AutoTokenizer.from_pretrained, MODEL_NAME)
    return _tokenizer


def phobert_texts(df: pd.DataFrame, input_format: str = "structured") -> pd.Series:
    """Dựng văn bản theo docs/data_card.md rồi tách từ, giữ nguyên dấu phân cách </s>.

    input_format: "structured" (mặc định, dạng huấn luyện), "page" hoặc "post" (kế hoạch v4, chỉ để dự đoán OOF)."""
    return build_texts(df, input_format, sep=SEP).map(normalize_p0).map(segmented_fields)


def encode(texts, max_len: int = MAX_LEN):
    """Đổi văn bản đã tách từ thành token id; văn bản quá dài bị cắt phần cuối."""
    return get_tokenizer()(list(texts), max_length=max_len, truncation=True)


def n_tokens(texts) -> list[int]:
    """Số token của từng văn bản trước khi cắt, gồm cả <s> và </s> (dùng cho #28, #29)."""
    return [len(ids) for ids in get_tokenizer()(list(texts))["input_ids"]]


class PhoBertDataset(Dataset):
    """Dataset cho Trainer. Chưa thêm padding: DataCollatorWithPadding sẽ làm theo từng batch."""

    def __init__(self, texts, labels, max_len: int = MAX_LEN):
        self.encodings = encode(texts, max_len)
        self.labels = [LABEL2ID[label] for label in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.encodings["input_ids"][i],
            "attention_mask": self.encodings["attention_mask"][i],
            "labels": self.labels[i],
        }
