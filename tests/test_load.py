import pytest

from src.data.load import LABELS, RAW_DIR, load_all

pytestmark = pytest.mark.skipif(
    not (RAW_DIR / "train.csv").exists(), reason="no data in data/raw/"
)


def test_split_sizes_match_paper():
    df = load_all()
    assert df["split"].value_counts().to_dict() == {"train": 8437, "test": 2412, "val": 1205}


def test_train_label_counts_match_paper():
    train = load_all().query("split == 'train'")
    assert train["label"].value_counts().to_dict() == {"clean": 3654, "warning": 2767, "seeding": 2016}


def test_no_nan_and_known_labels():
    df = load_all()
    assert not df.isna().any().any()
    assert set(df["label"]) <= set(LABELS)
