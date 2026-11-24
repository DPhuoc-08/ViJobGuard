"""Chạy PhoBERT huấn luyện lại trên toàn train, ba seed, dự đoán val một lần mỗi seed (Kaggle, #124, M3v).

    python scripts/run_phobert_final_kaggle.py \
        --splits-dir /kaggle/input/datasets/trndykhng/vijobguard-v2-data \
        --segmented-dir /kaggle/input/datasets/trndykhng/vijobguard-segmented

Mỗi seed là một lần gọi `python -m src.models.phobert_final train`, để lại
    preds/phobert_s<seed>/val.csv                                  (nhỏ, chép về repo)
    checkpoints/phobert_s<seed>/{metrics.json,train_log.json}      (nhỏ)
    checkpoints/phobert_s<seed>/model/                             (trọng số ~0,5 GB, ngoài repo; lấy hash SHA-256 từ metrics.json)
Seed đã có `metrics.json` bị bỏ qua (chạy lại sau khi phiên ngắt thì không đọc val lần nữa). Mỗi lần chạy phải in
`n_gpu=1, effective batch 16`. Trước khi tốn GPU, kiểm cache tách từ có đủ văn bản train và val (dạng structured).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_phobert_cv_kaggle import gpu_line_ok, uncached_texts          # noqa: E402

CONFIG = "configs/phobert_final.json"


def build_command(seed: int, splits_dir, segmented_dir) -> list[str]:
    cmd = [sys.executable, "-m", "src.models.phobert_final", "train", "--config", CONFIG, "--seed", str(seed)]
    if splits_dir:
        cmd += ["--splits-dir", splits_dir]
    if segmented_dir:
        cmd += ["--segmented-dir", segmented_dir]
    return cmd


def run_seed(seed: int, batch_size: int, splits_dir, segmented_dir) -> None:
    cmd = build_command(seed, splits_dir, segmented_dir)
    print(f"\n=== seed {seed}: {' '.join(cmd)}", flush=True)
    seen = False
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            ok = gpu_line_ok(line, batch_size)
            if ok is not None:
                seen = True
                if not ok:
                    proc.kill()
                    raise SystemExit(f"seed {seed}: need n_gpu=1 and effective batch {batch_size}; got: {line.strip()}")
    if proc.returncode != 0:
        raise SystemExit(f"seed {seed}: phobert_final exited with {proc.returncode}")
    if not seen:
        raise SystemExit(f"seed {seed}: no 'n_gpu=..., effective batch ...' line in the log; cannot verify the batch size")


def main(argv: list[str] | None = None) -> None:
    from src.models.train_phobert import load_config

    ap = argparse.ArgumentParser(description="Full-train PhoBERT with several seeds, predict val once per seed.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--splits-dir", default=None)
    ap.add_argument("--segmented-dir", default=None)
    ap.add_argument("--skip-cache-check", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(ROOT / CONFIG)

    if not args.skip_cache_check:
        from src.data.split import load_data
        from src.prep import segment

        cache = args.segmented_dir or segment.CACHE_DIR
        missing = []
        for split in ("train", "val"):                                  # chỉ đọc văn bản; nhãn val không dùng ở bước này
            missing += uncached_texts(load_data(split, splits_dir=args.splits_dir), ["structured"], cache)
        if missing:
            raise SystemExit(f"{len(missing)} train/val texts are missing from the segmentation cache {cache}")
        print("segmentation cache covers all train and val texts", flush=True)

    for seed in args.seeds:
        if (ROOT / "checkpoints" / f"phobert_s{seed}" / "metrics.json").exists():
            print(f"skip seed {seed}: metrics.json exists", flush=True)
            continue
        run_seed(seed, cfg.batch_size, args.splits_dir, args.segmented_dir)
    print("\nall seeds done; summarize with: python -m src.models.phobert_final summarize --seeds "
          + " ".join(map(str, args.seeds)), flush=True)


if __name__ == "__main__":
    main()
