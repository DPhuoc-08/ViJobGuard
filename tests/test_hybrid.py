"""Test #116: mô hình kết hợp trên CPU với encoder nhỏ và tin giả (không tải PhoBERT, không cần data/)."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.features.build_matrix import FeatureMatrix
from src.models import hybrid
from tests.test_build_matrix import fake_posts

# ---------------------------------------------------------------- chống rò rỉ (không cần torch)


def test_fold_features_fits_only_on_the_fit_part():
    """Góp ý #165: fold giữ lại có nội dung rất khác; mọi thống kê phải đúng như chỉ fit trên phần train."""
    import pandas as pd

    groups = ("missing", "salary", "keyword", "obfuscation")
    df = fake_posts()
    fit, held = df[df.fold != 0], df[df.fold == 0].copy()
    held["body"] = "đóng phí đặt cọc z.a.l.o " * 3
    held["min_salary"], held["salary_type"] = "90 triệu", "Theo tháng"
    fm, X_fit, _ = hybrid.fold_features(fit, held, groups)
    ref = FeatureMatrix(groups=groups).fit(fit)
    np.testing.assert_array_equal(fm.scaler_.mean_, ref.scaler_.mean_)
    assert fm.vocab_ == ref.vocab_
    pd.testing.assert_frame_equal(fm.job_stats_.table, ref.job_stats_.table)
    pd.testing.assert_series_equal(fm.job_stats_.overall, ref.job_stats_.overall)
    np.testing.assert_array_equal(X_fit, ref.transform(fit))


def test_make_trainer_rejects_more_than_one_gpu():
    with pytest.raises(RuntimeError, match="n_gpu=2"):
        hybrid.make_trainer(None, SimpleNamespace(n_gpu=2), None)


# ---------------------------------------------------------------- mô hình (CPU, encoder nhỏ)
torch = pytest.importorskip("torch", reason="torch not installed")
transformers = pytest.importorskip("transformers", reason="transformers not installed")


def tiny_encoder():
    cfg = transformers.RobertaConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=32, max_position_embeddings=40, pad_token_id=1)
    torch.manual_seed(0)
    return transformers.RobertaModel(cfg)


def fake_dataset(n_features: int, n: int = 6, labels=True):
    rng = np.random.default_rng(0)
    ids = [[0] + list(rng.integers(5, 60, size=int(rng.integers(3, 12)))) + [2] for _ in range(n)]
    enc = {"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]}
    feats = rng.normal(size=(n, n_features)).astype(np.float32)
    return hybrid.HybridDataset(enc, feats, ["clean", "warning", "seeding"] * (n // 3) if labels else None)


def test_one_batch_forward_backward_on_cpu():
    model = hybrid.HybridClassifier(tiny_encoder(), n_features=5, hidden=8)
    ds = fake_dataset(5)
    batch = hybrid.make_collate(1)([ds[i] for i in range(len(ds))])
    assert batch["input_ids"].shape == batch["attention_mask"].shape and batch["features"].shape == (6, 5)
    out = model(**batch)
    assert out["logits"].shape == (6, 3) and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.head[0].weight.grad is not None and model.encoder.embeddings.word_embeddings.weight.grad is not None


def test_padding_does_not_change_prediction():
    """Một tin cho cùng xác suất khi đứng một mình hay đi cùng tin dài hơn (mask đúng)."""
    model = hybrid.HybridClassifier(tiny_encoder(), n_features=5, hidden=8).eval()
    ds = fake_dataset(5)
    together = hybrid.predict_proba(model, ds, batch_size=6)
    alone = np.concatenate([hybrid.predict_proba(model, _Subset(ds, [i]), batch_size=1) for i in range(len(ds))])
    np.testing.assert_allclose(together, alone, atol=1e-5)
    np.testing.assert_allclose(together.sum(axis=1), 1, atol=1e-6)


def test_features_change_the_output():
    model = hybrid.HybridClassifier(tiny_encoder(), n_features=5, hidden=8).eval()
    ds = fake_dataset(5)
    p = hybrid.predict_proba(model, ds)
    ds.features = ds.features + 3.0
    assert not np.allclose(p, hybrid.predict_proba(model, ds))


def test_wrong_feature_width_rejected():
    model = hybrid.HybridClassifier(tiny_encoder(), n_features=5, hidden=8)
    ds = fake_dataset(4)
    with pytest.raises(ValueError, match="features"):
        model(**hybrid.make_collate(1)([ds[0]]))
    with pytest.raises(ValueError, match="length"):
        hybrid.HybridDataset({"input_ids": [[0, 2]], "attention_mask": [[1, 1]]}, np.zeros((2, 3)))


def test_trainer_runs_one_step_on_cpu(tmp_path):
    """Cùng HF Trainer như PhoBERT (#159): một bước huấn luyện, loss hữu hạn, trọng số đổi."""
    model = hybrid.HybridClassifier(tiny_encoder(), n_features=5, hidden=8)
    before = model.head[0].weight.detach().clone()
    args = transformers.TrainingArguments(output_dir=str(tmp_path), max_steps=1, per_device_train_batch_size=6,
                                          learning_rate=1e-2, report_to="none", save_strategy="no",
                                          use_cpu=True, logging_steps=1)
    result = hybrid.make_trainer(model, args, fake_dataset(5)).train()
    assert np.isfinite(result.training_loss)
    assert not torch.equal(before, model.head[0].weight.detach())


def test_end_to_end_fold_features_into_model():
    """build_matrix → mô hình: số chiều đặc trưng của fold khớp đầu vào MLP."""
    df = fake_posts()
    fit, held = df[df.fold != 0], df[df.fold == 0]
    groups = ("salary", "keyword", "obfuscation")
    fm, X_fit, X_held = hybrid.fold_features(fit, held, groups, formats=("structured", "page", "post"))
    model = hybrid.HybridClassifier(tiny_encoder(), n_features=fm.n_features_, hidden=8).eval()
    for fmt, X in X_held.items():
        ds = fake_dataset(fm.n_features_, n=len(held), labels=False)
        ds.features = X
        p = hybrid.predict_proba(model, ds)
        assert p.shape == (len(held), 3), fmt


class _Subset:
    def __init__(self, ds, idx):
        self.ds, self.idx = ds, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds[self.idx[i]]
