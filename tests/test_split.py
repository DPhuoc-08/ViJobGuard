import numpy as np
import pandas as pd
import pytest

from src.data.dedup import dedup
from src.data.load import ASPECT_COLS
from src.data.split import FILES, assign_folds, load_data, make_splits, write_splits
from tests.test_dedup import DF

# Fixture của test_dedup chưa có các cột nhãn Task 2–3.
DF = DF.assign(**{c: "" for c in (*ASPECT_COLS, "explanation")})


def test_folds_keep_clusters_together_and_cover_all_rows():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"cluster_id": rng.integers(0, 60, 300),
                          "label": rng.choice(["clean", "warning", "seeding"], 300)})
    fold = assign_folds(train)
    assert set(fold) == {0, 1, 2, 3, 4}
    assert (pd.Series(fold).groupby(train["cluster_id"]).nunique() == 1).all()


def test_make_splits_moves_dropped_rows_to_removed():
    out, _ = dedup(DF)
    splits = make_splits(out, n_folds=2)
    assert set(splits["removed"]["recruitment_id"]) == {"4", "7"}
    assert set(splits["val"]["recruitment_id"]) == {"5"}
    assert (splits["train"]["fold"] >= 0).all()
    assert (splits["test"]["fold"] == -1).all()
    assert "drop_reason" not in splits["train"]


def test_write_then_load_roundtrip_and_checksum(tmp_path):
    out, _ = dedup(DF)
    splits = make_splits(out, n_folds=2)
    write_splits(splits, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {*FILES, "MD5SUMS"}

    train = load_data("train", splits_dir=tmp_path)
    assert train["cluster_id"].dtype.kind == "i"
    assert train["text"].tolist() == splits["train"]["text"].tolist()

    (tmp_path / "train.csv").write_text("tampered\n")
    with pytest.raises(ValueError, match="checksum"):
        load_data("train", splits_dir=tmp_path)
