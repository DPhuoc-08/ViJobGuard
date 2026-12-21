"""Chia tập và đóng băng dữ liệu (plan-to-w6.md, quyết định 3 và mục 3). Bản hiện hành: v2.

- v1 (29/10): loại tin val/test có tin train giống ≥ 0,9.
- v2 (01/11): ngưỡng 0,7, chọn bằng đọc tay hai vòng (#8). Train không đổi; val/test, cluster_id, fold đổi.

Giữ bộ chia gốc của ViReCAX, bỏ các tin dedup() đánh dấu loại (drop_reason khác ""),
và gán sẵn fold 5-fold CV cho train (StratifiedGroupKFold theo cluster_id, phân tầng
theo nhãn, seed 42) để cả nhóm chạy CV trên cùng một cách chia.

Ghi ra data/splits/<VERSION>/:
- train.csv, val.csv, test.csv: trường đã làm sạch nền, các cột nhãn (Task 1–3),
  text_orig / text_base / text, cluster_id, cluster_size, max_sim_train, fold (-1 ngoài train).
- removed.csv: các tin bị loại, thêm cột drop_reason (dựng B2; đo F1 trước/sau khử trùng).
- MD5SUMS: checksum của 4 file trên.
và reports/progress1/figures/B2_funnel.md, B3_label_dist.md.

    python -m src.data.split           # tạo VERSION; dừng nếu thư mục đã có
    python -m src.data.split --check   # dựng lại từ data/raw/, so checksum với bản đã đóng băng

Đọc:  from src.data.split import load_data;  train = load_data("train")   # bản hiện hành
      load_data("train", version="v1")                                    # bản cũ
"""
import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.dedup import THRESHOLD, dedup
from src.data.load import ASPECT_COLS, LABELS, SPLIT_FILES
from src.data.text import DEFAULT_ORDER

ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = ROOT / "data" / "splits"
FIGURES_DIR = ROOT / "reports" / "progress1" / "figures"
VERSION = "v2"
N_FOLDS = 5
SEED = 42

FILES = ("train.csv", "val.csv", "test.csv", "removed.csv")
COLUMNS = ("recruitment_id", "split", "label", *ASPECT_COLS, "explanation", *DEFAULT_ORDER,
           "text_orig", "text_base", "text", "cluster_id", "cluster_size", "max_sim_train", "fold")
INT_COLS = ("cluster_id", "cluster_size", "fold")


def assign_folds(train: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Fold của từng tin train; mọi tin cùng cluster_id rơi vào cùng một fold."""
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(train), -1)
    for k, (_, idx) in enumerate(cv.split(train, train["label"], groups=train["cluster_id"])):
        fold[idx] = k
    return fold


def make_splits(out: pd.DataFrame, n_folds: int = N_FOLDS) -> dict[str, pd.DataFrame]:
    """out từ dedup(). Trả về {"train", "val", "test", "removed"} theo thứ tự cột cố định."""
    df = out.copy()
    # float32 → làm tròn để CSV (và checksum) giống nhau trên mọi máy.
    df["max_sim_train"] = df["max_sim_train"].astype(float).round(4)
    df["fold"] = -1
    kept = df["drop_reason"] == ""
    train = kept & (df["split"] == "train")
    df.loc[train, "fold"] = assign_folds(df[train], n_folds)

    splits = {s: df.loc[kept & (df["split"] == s), list(COLUMNS)].reset_index(drop=True)
              for s in SPLIT_FILES}
    splits["removed"] = df.loc[~kept, [*COLUMNS, "drop_reason"]].reset_index(drop=True)
    return splits


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_md5sums(splits_dir: Path) -> dict[str, str]:
    lines = (Path(splits_dir) / "MD5SUMS").read_text().splitlines()
    return {name: digest for digest, name in (line.split() for line in lines if line)}


def write_splits(splits: dict[str, pd.DataFrame], dest: Path) -> dict[str, str]:
    """Ghi 4 file CSV và MD5SUMS vào dest; trả về {tên file: md5}."""
    dest.mkdir(parents=True, exist_ok=True)
    sums = {}
    for name, df in splits.items():
        path = dest / f"{name}.csv"
        df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        sums[path.name] = file_md5(path)
    (dest / "MD5SUMS").write_text("".join(f"{sums[f]}  {f}\n" for f in FILES))
    return sums


def load_data(split: str, version: str = VERSION, splits_dir: Path | None = None,
              verify: bool = True) -> pd.DataFrame:
    """Đọc một file ("train", "val", "test" hoặc "removed") của bản đã đóng băng. Mặc định
    kiểm tra checksum để chắc đang dùng đúng bản. splits_dir: thư mục chứa file, mặc định
    data/splits/<version>/ (trên Kaggle Notebook truyền /kaggle/input/vijobguard-data)."""
    splits_dir = Path(splits_dir) if splits_dir else SPLITS_DIR / version
    path = splits_dir / f"{split}.csv"
    if verify and file_md5(path) != read_md5sums(splits_dir).get(path.name):
        raise ValueError(f"{path.name}: checksum mismatch, not the frozen {version} file")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    df[list(INT_COLS)] = df[list(INT_COLS)].astype(int)
    df["max_sim_train"] = df["max_sim_train"].astype(float)
    return df


def load_v1(split: str, splits_dir: Path | None = None, verify: bool = True) -> pd.DataFrame:
    """Đọc bản v1 (giữ cho code viết trước khi có v2)."""
    return load_data(split, "v1", splits_dir, verify)


def funnel(out: pd.DataFrame) -> pd.DataFrame:
    """B2: số tin qua từng bước, theo tập."""
    def count(mask):
        return out.loc[mask, "split"].value_counts()

    t = pd.DataFrame({
        "raw (ViReCAX)": count(slice(None)),
        "removed: exact duplicate within split": -count(out["drop_reason"] == "exact_dup"),
        f"removed: train neighbor (cosine >= {THRESHOLD})": -count(out["drop_reason"] == "train_neighbor"),
        f"kept ({VERSION})": count(out["drop_reason"] == ""),
    }).T.reindex(columns=list(SPLIT_FILES)).fillna(0).astype(int)
    t["total"] = t.sum(axis=1)
    t.index.name = "step"
    return t


def label_dist(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """B3: số tin và tỷ lệ mỗi nhãn theo tập (sau khử trùng)."""
    rows = {}
    for s in SPLIT_FILES:
        n = splits[s]["label"].value_counts().reindex(LABELS, fill_value=0)
        rows[s] = {lab: f"{n[lab]} ({n[lab] / n.sum():.1%})" for lab in LABELS} | {"total": n.sum()}
    t = pd.DataFrame(rows).T
    t.index.name = "split"
    return t


def md_table(df: pd.DataFrame) -> str:
    cols = [df.index.name or "", *map(str, df.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(map(str, [i, *row])) + " |" for i, row in zip(df.index, df.to_numpy())]
    return "\n".join(lines) + "\n"


def build() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    from src.data.clean import preprocess
    from src.data.load import load_all

    out, _ = dedup(preprocess(load_all()))
    return out, make_splits(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Build and freeze data split {VERSION}.")
    parser.add_argument("--check", action="store_true",
                        help="rebuild from data/raw/ and compare checksums with the frozen files")
    args = parser.parse_args()
    dest = SPLITS_DIR / VERSION

    if args.check:
        _, splits = build()
        with tempfile.TemporaryDirectory() as tmp:
            sums = write_splits(splits, Path(tmp))
        frozen = read_md5sums(dest)
        diff = [f for f in FILES if sums[f] != frozen.get(f)]
        print(f"Checksum mismatch: {diff}" if diff else f"Rebuilt {VERSION} matches the frozen checksums")
        sys.exit(1 if diff else 0)

    if dest.exists():
        sys.exit(f"{dest} already exists: frozen splits must not be overwritten "
                 "(use --check, or bump VERSION for a new release)")

    out, splits = build()
    sums = write_splits(splits, dest)

    b2, b3 = funnel(out), label_dist(splits)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (FIGURES_DIR / "B2_funnel.md").write_text(md_table(b2), encoding="utf-8")
    (FIGURES_DIR / "B3_label_dist.md").write_text(md_table(b3), encoding="utf-8")

    print(f"B2 funnel\n{b2.to_string()}\n")
    print(f"B3 label distribution ({VERSION})\n{b3.to_string()}\n")
    train = splits["train"]
    print(f"CV folds on train ({N_FOLDS}-fold, grouped by cluster_id)")
    print(pd.crosstab(train["fold"], train["label"], margins=True).to_string(), "\n")
    print(f"Wrote {', '.join(FILES)}, MD5SUMS to {dest}")
    print("\n".join(f"  {sums[f]}  {f}" for f in FILES))
