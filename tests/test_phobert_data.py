"""Test phobert_data.py trên câu tự soạn; cần tokenizer vinai/phobert-base, không cần Java."""
import pandas as pd
import pytest
from transformers import DataCollatorWithPadding

from src.data.text import DEFAULT_ORDER
from src.models import phobert_data
from src.models.phobert_data import MAX_LEN, PhoBertDataset, encode, get_tokenizer, n_tokens, phobert_texts

SHORT = "tuyển nhân_viên </s> Hà_Nội"
LONG = " ".join(["nhân_viên"] * 400)   # 400 token + <s> + </s> = 402 > 256


def test_short_text_is_not_cut_or_padded():
    ids = encode([SHORT])["input_ids"][0]
    tok = get_tokenizer()
    assert tok.convert_ids_to_tokens(ids) == ["<s>", "tuyển", "nhân_viên", "</s>", "Hà_Nội", "</s>"]


def test_long_text_is_cut_at_max_len_and_keeps_special_tokens():
    tok = get_tokenizer()
    ids = encode([LONG])["input_ids"][0]
    assert len(ids) == MAX_LEN == 256
    assert ids[0] == tok.cls_token_id
    assert ids[-1] == tok.sep_token_id


def test_n_tokens_counts_before_cutting():
    assert n_tokens([SHORT, LONG]) == [6, 402]


def test_dataset_returns_what_trainer_needs():
    ds = PhoBertDataset([SHORT, LONG], ["clean", "seeding"])
    assert len(ds) == 2
    assert set(ds[1]) == {"input_ids", "attention_mask", "labels"}
    assert len(ds[1]["input_ids"]) == 256
    assert [ds[0]["labels"], ds[1]["labels"]] == [0, 2]


def test_dataset_rejects_unknown_label():
    with pytest.raises(KeyError):
        PhoBertDataset([SHORT], ["CLEAN"])


def test_collator_pads_a_batch_to_the_same_length():
    ds = PhoBertDataset([SHORT, LONG], ["clean", "seeding"])
    batch = DataCollatorWithPadding(get_tokenizer())([ds[0], ds[1]])
    assert batch["input_ids"].shape == (2, 256)
    assert batch["attention_mask"][0].sum() == 6      # tin ngắn: 6 token thật, còn lại là đệm
    assert batch["labels"].tolist() == [0, 2]


def test_phobert_texts_keeps_field_separators(monkeypatch):
    monkeypatch.setattr(phobert_data, "segmented_fields", lambda t: t)   # không cần Java
    df = pd.DataFrame([{field: "" for field in DEFAULT_ORDER}])
    assert phobert_texts(df).iloc[0].count("</s>") == len(DEFAULT_ORDER) - 1


def test_several_short_texts_stay_whole():
    tok = get_tokenizer()
    shorts = ["tuyển nhân_viên </s> Hà_Nội", "việc nhẹ lương cao", "công_ty tuyển kế_toán </s> TP. HCM </s> 2 năm"]
    encoded = encode(shorts)["input_ids"]
    assert [len(ids) for ids in encoded] == n_tokens(shorts)
    assert all(len(ids) < MAX_LEN for ids in encoded)
    assert all(ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id for ids in encoded)


def _raise(exc):
    def load(name, **kw):
        raise exc
    return load


def test_gated_repo_error_says_to_set_hf_token(monkeypatch):
    """#240: vinai/phobert-base là repo gated; lỗi 401 phải chỉ rõ cần HF_TOKEN (không cần mạng, không cần token)."""
    import transformers
    monkeypatch.setattr(phobert_data, "_tokenizer", None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        _raise(OSError("You are trying to access a gated repo.\n401 Client Error.")))
    with pytest.raises(OSError, match="HF_TOKEN") as info:
        get_tokenizer()
    assert "gated repo" in str(info.value) and isinstance(info.value.__cause__, OSError)
    assert phobert_data._tokenizer is None   # lỗi không được lưu vào cache


def test_other_load_errors_are_not_rewritten():
    original = OSError("disk full")
    with pytest.raises(OSError) as info:
        phobert_data.from_hub(_raise(original), "vinai/phobert-base")
    assert info.value is original


def test_from_hub_passes_name_and_kwargs():
    assert phobert_data.from_hub(lambda name, **kw: (name, kw), "m", num_labels=3) == ("m", {"num_labels": 3})
