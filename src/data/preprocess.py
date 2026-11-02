"""Run the existing data pipeline and persist reproducible processed splits.

Example: python -m src.data.preprocess --raw-dir data --output-dir data/processed
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.data.clean import preprocess
from src.data.dedup import THRESHOLD, dedup, describe_pairs, review_sample
from src.data.load import SPLIT_FILES, load_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    source = args.raw_dir.resolve()
    destination = args.output_dir.resolve()
    if source == destination:
        raise ValueError("Output directory must differ from the raw-data directory")
    filenames = ["all_records.csv", "train.csv", "val.csv", "test.csv",
                 "near_pairs.csv", "review_pairs.csv", "manifest.json"]
    existing = [name for name in filenames if (destination / name).exists()]
    if existing:
        raise FileExistsError(f"Use a new output directory; existing outputs: {existing}")

    inputs = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest()
        for name in SPLIT_FILES.values()
    }
    raw = load_all(source)
    print(f"Loaded {len(raw)} records", flush=True)
    cleaned = preprocess(raw)
    print("Cleaning and text construction completed; starting deduplication", flush=True)
    annotated, pairs = dedup(cleaned)
    kept = annotated.loc[annotated["drop_reason"] == ""].copy()

    destination.mkdir(parents=True, exist_ok=True)
    annotated.to_csv(destination / "all_records.csv", index=False, encoding="utf-8")
    for split in SPLIT_FILES:
        kept.loc[kept["split"] == split].to_csv(
            destination / f"{split}.csv", index=False, encoding="utf-8")
    describe_pairs(annotated, pairs).to_csv(destination / "near_pairs.csv", index=False)
    review_sample(annotated, pairs).to_csv(destination / "review_pairs.csv", index=False)

    manifest = {
        "input_sha256": inputs,
        "dedup_threshold": THRESHOLD,
        "raw_rows": raw.groupby("split").size().to_dict(),
        "kept_rows": kept.groupby("split").size().to_dict(),
        "drop_reasons": pd.crosstab(
            annotated["split"], annotated["drop_reason"].replace("", "kept")
        ).to_dict(),
        "label_counts": pd.crosstab(kept["split"], kept["label"]).to_dict(),
        "output_sha256": {
            name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
            for name in filenames if name != "manifest.json"
        },
    }
    for name, checksum in inputs.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != checksum:
            raise RuntimeError(f"Raw input changed during processing: {name}")
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=True, indent=2), flush=True)
    print(f"Saved outputs to {destination}", flush=True)


if __name__ == "__main__":
    main()
