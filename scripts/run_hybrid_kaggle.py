"""Chạy mô hình kết hợp PhoBERT + đặc trưng rủi ro trên Kaggle (#125, M4): CV, huấn luyện toàn train, dự đoán val.

    python scripts/run_hybrid_kaggle.py --stage cv \
        --splits-dir /kaggle/input/datasets/trndykhng/vijobguard-v2-data \
        --segmented-dir <thư mục cache đã gộp của hai dataset tách từ>

`--stage cv`: mỗi (biến thể, fold) là một lần gọi `python -m src.models.hybrid_train fold`; mặc định `full` rồi `nomissing`.
`--stage final`: huấn luyện toàn train từng seed (`full --seed`, không đọc val), đủ cả ba mới gọi `predict-val` MỘT lần.
`--stage all`: cv rồi final. Ba ablation còn lại: `--stage cv --variants nosalary nokeyword noobfuscation`.

Chạy lại được khi phiên bị ngắt: fold/seed đã có `metrics.json` (seed: kèm trọng số) thì bỏ qua; đã có val.csv của cả ba seed
thì không đọc val nữa. Mỗi lần huấn luyện phải in `n_gpu=1, effective batch 16`. Trước khi tốn GPU, kiểm cache tách từ có đủ
văn bản (Kaggle không có Java). Đầu ra cần chép về: preds/hybrid*/, checkpoints/*/{metrics,train_log}.json và
checkpoints/hybrid_s*/model/ (trọng số + features.joblib, ngoài repo). Không ghi results.csv: dùng `hybrid_report --log`.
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

from src.models.hybrid_train import DEFAULT_SEEDS, VARIANTS, formats_of, make_config, seed_id   # noqa: E402

DEFAULT_VARIANTS = ("full", "nomissing")          # ba ablation còn lại chạy sau G2


def build_command(sub: str, splits_dir, segmented_dir, *, variant=None, fold=None, seed=None, seeds=None) -> list[str]:
    cmd = [sys.executable, "-m", "src.models.hybrid_train", sub]
    if variant is not None:
        cmd += ["--variant", variant, "--fold", str(fold)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if seeds is not None:
        cmd += ["--seeds", *map(str, seeds)]
    if splits_dir:
        cmd += ["--splits-dir", splits_dir]
    if segmented_dir:
        cmd += ["--segmented-dir", segmented_dir]
    return cmd


def run_step(name: str, cmd: list[str], batch_size: int | None = None) -> None:
    """Chạy một lệnh, in lại log. batch_size khác None: bắt buộc thấy dòng báo đúng 1 GPU và batch hiệu dụng này."""
    print(f"\n=== {name}: {' '.join(cmd)}", flush=True)
    seen = False
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            ok = None if batch_size is None else gpu_line_ok(line, batch_size)
            if ok is not None:
                seen = True
                if not ok:
                    proc.kill()
                    raise SystemExit(f"{name}: need n_gpu=1 and effective batch {batch_size}; got: {line.strip()}")
    if proc.returncode != 0:
        raise SystemExit(f"{name}: hybrid_train exited with {proc.returncode}")
    if batch_size is not None and not seen:
        raise SystemExit(f"{name}: no 'n_gpu=..., effective batch ...' line in the log; cannot verify the batch size")


def fold_done(variant: str, fold: int, root: Path = ROOT) -> bool:
    return (root / "checkpoints" / f"{VARIANTS[variant][0]}_f{fold}" / "metrics.json").exists()


def seed_done(seed: int, root: Path = ROOT) -> bool:
    d = root / "checkpoints" / seed_id(seed)
    return (d / "metrics.json").exists() and (d / "model" / "model.safetensors").exists()


def val_done(seeds, root: Path = ROOT) -> bool:
    """True khi mọi seed đã có val.csv; False khi chưa seed nào; một phần thì dừng (val chỉ đọc một lần)."""
    have = [s for s in seeds if (root / "preds" / seed_id(s) / "val.csv").exists()]
    if have and len(have) != len(seeds):
        raise SystemExit(f"val predictions exist only for seeds {have}; check by hand, val is read only once")
    return bool(have)


def check_cache(splits_dir, segmented_dir, variants, final: bool) -> None:
    from src.data.split import load_data
    from src.prep import segment

    cache = segmented_dir or segment.CACHE_DIR
    formats = {"structured"}
    for v in variants:
        formats |= set(formats_of(VARIANTS[v][1]))
    train_formats = sorted(formats)
    missing = uncached_texts(load_data("train", splits_dir=splits_dir), train_formats, cache)
    if final:                                     # chỉ đọc văn bản val để kiểm cache; nhãn val không dùng ở bước này
        missing += uncached_texts(load_data("val", splits_dir=splits_dir), ["structured"], cache)
    if missing:
        raise SystemExit(f"{len(missing)} texts (train formats {train_formats}) are missing from the segmentation cache "
                         f"{cache}; segment them locally (needs Java) and add them to the cache dataset")
    print(f"segmentation cache covers train formats {train_formats}" + (" and val" if final else ""), flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the hybrid model on Kaggle: CV folds, full-train seeds, val once (#125).")
    ap.add_argument("--stage", choices=("cv", "final", "all"), required=True)
    ap.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(DEFAULT_VARIANTS))
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--splits-dir", default=None)
    ap.add_argument("--segmented-dir", default=None)
    ap.add_argument("--skip-cache-check", action="store_true")
    args = ap.parse_args(argv)
    cv, final = args.stage in ("cv", "all"), args.stage in ("final", "all")
    if final and sorted(args.seeds) != sorted(DEFAULT_SEEDS):
        ap.error(f"the final stage needs exactly the registered seeds {list(DEFAULT_SEEDS)} (val is read once for all)")
    batch = make_config().batch_size

    if not args.skip_cache_check:
        check_cache(args.splits_dir, args.segmented_dir, args.variants if cv else [], final)

    if cv:
        for variant in args.variants:
            for fold in args.folds:
                if fold_done(variant, fold):
                    print(f"skip {variant} fold {fold}: metrics.json exists", flush=True)
                    continue
                run_step(f"{variant} fold {fold}",
                         build_command("fold", args.splits_dir, args.segmented_dir, variant=variant, fold=fold), batch)
    if final:
        done = val_done(args.seeds)
        for seed in args.seeds:
            if seed_done(seed):
                print(f"skip seed {seed}: already trained", flush=True)
                continue
            if done:
                raise SystemExit(f"val was already predicted but seed {seed} has no weights; do not retrain silently")
            run_step(f"seed {seed}", build_command("full", args.splits_dir, args.segmented_dir, seed=seed), batch)
        if done:
            print("val predictions exist: val is not read again", flush=True)
        else:
            run_step("predict-val", build_command("predict-val", args.splits_dir, args.segmented_dir, seeds=args.seeds))
    print("\nall requested runs done; copy preds/ and checkpoints/ back, then: python -m src.models.hybrid_report", flush=True)


if __name__ == "__main__":
    main()
