"""Đọc dữ liệu ViReCAX thô từ data/raw/.

Mọi cột giữ nguyên dạng chuỗi, ô trống là "" (không phải NaN), để build_text()
và các bước sau tự quyết định cách xử lý. File dev.csv được gọi là "val" trong
cột `split`, khớp cách gọi trong kế hoạch.

    python -m src.data.load      # in thống kê nhanh
"""
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
SPLIT_FILES = {"train": "train.csv", "val": "dev.csv", "test": "test.csv"}
LABELS = ("clean", "warning", "seeding")
ASPECT_COLS = ("title_aspect", "desc_aspect", "company_aspect", "other_aspect")
EXPECTED_COLS = (
    "recruitment_id", *ASPECT_COLS, "label", "explanation",
    "title", "job_type", "body", "experience", "education", "certification",
    "benefit", "company_name", "location", "phone", "contact_name", "vacancy",
    "contact_type", "salary_type", "min_salary", "max_salary", "gender",
    "min_age", "max_age",
)


def load_split(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Đọc một tập ("train", "val" hoặc "test") và kiểm tra cấu trúc."""
    path = Path(raw_dir) / SPLIT_FILES[split]
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")

    missing = set(EXPECTED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    bad_labels = set(df["label"]) - set(LABELS)
    if bad_labels:
        raise ValueError(f"{path.name}: unknown labels {sorted(bad_labels)}")
    if df["recruitment_id"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate recruitment_id")

    df.insert(1, "split", split)
    return df


def load_all(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Ghép cả ba tập thành một DataFrame, có cột `split`."""
    df = pd.concat([load_split(s, raw_dir) for s in SPLIT_FILES], ignore_index=True)
    if df["recruitment_id"].duplicated().any():
        raise ValueError("duplicate recruitment_id across splits")
    return df


if __name__ == "__main__":
    df = load_all()
    print(f"{len(df)} rows, {df.shape[1]} columns\n")
    print(pd.crosstab(df["split"], df["label"], margins=True), "\n")
    empty = (df == "").mean().sort_values(ascending=False)
    print("Empty-cell rate:")
    print(empty[empty > 0].round(3).to_string())
