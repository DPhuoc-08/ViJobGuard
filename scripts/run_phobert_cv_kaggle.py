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
Trước khi tốn GPU, script kiểm cache tách từ có đủ văn bản của train ở mọi dạng đầu vào trong `formats` hay chưa (Kaggle không có
Java nên không tách thêm được; lần chạy đầu của #124 hỏng ở bước dự đoán dạng `page` vì thiếu cache); thiếu thì dừng, `--skip-cache-check` để bỏ qua.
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


def uncached_texts(train, formats, cache_dir) -> list[str]:
    """Văn bản (đã che `</s>`) của `train` ở các dạng `formats` mà cache tách từ ở `cache_dir` chưa có. Không cần Java hay torch."""
    from src.data.clean import normalize_p0
    from src.data.text import build_texts
    from src.prep import segment

    segment.CACHE_DIR = Path(cache_dir)
    missing = []
    for fmt in formats:
        texts = build_texts(train, fmt, sep=segment.SEP).map(normalize_p0).map(segment.protect_sep)
        missing += [t for t in dict.fromkeys(texts) if not segment.cache_path(t).exists()]
    return list(dict.fromkeys(missing))


def next_step(configs) -> str:
    """Lệnh gộp sau khi chạy xong. Các lần chạy `eval_train` (#204) KHÔNG đi qua phobert_cv, vì module đó ghi đè B19."""
    ids = [c.model_id for c in configs]
    if all(c.eval_train for c in configs):
        return f"build the train/held-out curves with: python -m src.eval.phobert_curve --model {' '.join(ids)}"
    return "merge with: python -m src.models.phobert_cv --models " + " ".join(ids)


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
    ap.add_argument("--skip-cache-check", action="store_true", help="do not check the segmentation cache before running")
    args = ap.parse_args(argv)

    if not args.skip_cache_check:
        from src.data.split import load_data
        from src.prep import segment

        train = load_data("train", splits_dir=args.splits_dir)
        formats = sorted({f for c in args.configs for f in load_config(ROOT / c).formats})
        missing = uncached_texts(train, formats, args.segmented_dir or segment.CACHE_DIR)
        if missing:
            raise SystemExit(f"{len(missing)} train texts (formats {formats}) are missing from the segmentation cache "
                             f"{args.segmented_dir or segment.CACHE_DIR}; segment them locally (needs Java) and add them to the cache dataset")
        print(f"segmentation cache covers all train texts for formats {formats}", flush=True)

    for config in args.configs:
        cfg = load_config(ROOT / config)
        for fold in args.folds:
            if (ROOT / "checkpoints" / f"{cfg.model_id}_f{fold}" / "metrics.json").exists():
                print(f"skip {cfg.model_id} fold {fold}: metrics.json exists", flush=True)
                continue
            run_fold(config, fold, cfg.model_id, cfg.batch_size, args.splits_dir, args.segmented_dir)
    print("\nall requested folds done; " + next_step([load_config(ROOT / c) for c in args.configs]), flush=True)


if __name__ == "__main__":
    main()
