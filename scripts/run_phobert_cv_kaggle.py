"""Chạy PhoBERT CV 5 fold cho từng cấu hình lần lượt (Kaggle, #124). Mỗi fold là một lần gọi `train_phobert` riêng.

    python scripts/run_phobert_cv_kaggle.py \
        --splits-dir /kaggle/input/datasets/trndykhng/vijobguard-v2-data \
        --segmented-dir /kaggle/input/datasets/trndykhng/vijobguard-segmented

Mặc định chạy `configs/phobert_cv_lr2e5.json` rồi `configs/phobert_cv_lr3e5.json`, fold 0-4 (10 lần; chia nhiều phiên Kaggle
bằng `--configs`, `--folds`). Fold đã có `checkpoints/<model_id>_f<k>/metrics.json` bị bỏ qua,
nên chạy lại sau khi phiên bị ngắt thì tiếp tục từ fold dở. Đầu ra mỗi fold:
    preds/<model_id>_f<k>/{oof,oof_page,oof_post}.csv    rồi `python -m src.models.phobert_cv` gộp thành preds/<model_id>/
    checkpoints/<model_id>_f<k>/{metrics.json,train_log.json}      bị .gitignore, không commit
Mỗi lần chạy phải in `n_gpu=1, effective batch 16`; khác thì dừng (2 T4 làm batch hiệu dụng 32, xem train_phobert.single_gpu).
Không ghi results.csv (--no-log); dòng results do `phobert_cv --log` ghi sau khi gộp đủ 5 fold.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = ("configs/phobert_cv_lr2e5.json", "configs/phobert_cv_lr3e5.json")
GPU_LINE = re.compile(r"n_gpu=(\d+), effective batch (\d+)")


def build_command(config: str, fold: int, model_id: str, splits_dir: str | None, segmented_dir: str | None) -> list[str]:
    cmd = [sys.executable, "-m", "src.models.train_phobert", "--config", config, "--fold", str(fold),
           "--model-id", f"{model_id}_f{fold}", "--out-dir", f"checkpoints/{model_id}_f{fold}", "--no-log"]
    if splits_dir:
        cmd += ["--splits-dir", splits_dir]
    if segmented_dir:
        cmd += ["--segmented-dir", segmented_dir]
    return cmd


def gpu_line_ok(line: str, batch_size: int) -> bool | None:
    """True/False nếu `line` là dòng báo GPU (đúng 1 GPU và batch hiệu dụng = cấu hình); None nếu không phải dòng đó."""
    m = GPU_LINE.search(line)
    if not m:
        return None
    return int(m.group(1)) == 1 and int(m.group(2)) == batch_size


def run_fold(config: str, fold: int, model_id: str, batch_size: int, splits_dir, segmented_dir) -> None:
    cmd = build_command(config, fold, model_id, splits_dir, segmented_dir)
    print(f"\n=== {model_id} fold {fold}: {' '.join(cmd)}", flush=True)
    seen_gpu_line = False
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            ok = gpu_line_ok(line, batch_size)
            if ok is not None:
                seen_gpu_line = True
                if not ok:
                    proc.kill()
                    raise SystemExit(f"{model_id} fold {fold}: need n_gpu=1 and effective batch {batch_size}; got: {line.strip()}")
    if proc.returncode != 0:
        raise SystemExit(f"{model_id} fold {fold}: train_phobert exited with {proc.returncode}")
    if not seen_gpu_line:
        raise SystemExit(f"{model_id} fold {fold}: no 'n_gpu=..., effective batch ...' line in the log; cannot verify the batch size")


def main(argv: list[str] | None = None) -> None:
    sys.path.insert(0, str(ROOT))
    from src.models.train_phobert import load_config

    ap = argparse.ArgumentParser(description="Run PhoBERT 5-fold CV, one train_phobert call per fold (skips finished folds).")
    ap.add_argument("--configs", nargs="+", default=list(DEFAULT_CONFIGS))
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--splits-dir", default=None, help="Kaggle: /kaggle/input/datasets/trndykhng/vijobguard-v2-data")
    ap.add_argument("--segmented-dir", default=None, help="Kaggle: /kaggle/input/datasets/trndykhng/vijobguard-segmented")
    args = ap.parse_args(argv)

    for config in args.configs:
        cfg = load_config(ROOT / config)
        for fold in args.folds:
            if (ROOT / "checkpoints" / f"{cfg.model_id}_f{fold}" / "metrics.json").exists():
                print(f"skip {cfg.model_id} fold {fold}: metrics.json exists", flush=True)
                continue
            run_fold(config, fold, cfg.model_id, cfg.batch_size, args.splits_dir, args.segmented_dir)
    print("\nall requested folds done; merge with: python -m src.models.phobert_cv --models "
          + " ".join(load_config(ROOT / c).model_id for c in args.configs), flush=True)


if __name__ == "__main__":
    main()
