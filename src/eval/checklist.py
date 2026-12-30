"""N1 (#227): CheckList-style behavioral testing (Ribeiro et al., 2020) for frozen models.

Evaluates four deterministic perturbations on held-out validation (or train) posts without
retraining or touching the locked test split:
- drop_company (DIR): clear `company_name` on CLEAN posts that originally had one -> expect p_warning to increase.
- inject_fee (DIR): prepend a synthetic fee/deposit sentence to `body` on CLEAN posts -> expect p_clean to decrease.
- obfuscate_contact (DIR): rewrite contact terms and prepend an obfuscated `z.a.l.o` / word-digit sentence on CLEAN
  posts -> expect p_clean to decrease.
- ocr_noise (INV): corrupt 5% of Vietnamese diacritic / visually confusable characters across content fields ->
  expect argmax predicted label to remain invariant.

    python -m src.eval.checklist                         # run on val with available frozen models -> docs/checklist_n1.md
    python -m src.eval.checklist --models b8_lr svm      # explicit model list
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.data.clean import clean_value, format_texts
from src.data.load import LABELS
from src.data.split import VERSION, load_data
from src.eval.lock import MANIFEST_PATH, sha256_file
from src.features.salary_deviation import wilson_ci
from src.models.frozen import CHECKPOINTS_DIR, freeze, predict_phobert, predict_sklearn
from src.models.predict import download_weights, manifest_entry, verify_weights, weights_location

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLE_OUT = ROOT / "docs" / "checklist_n1_results.md"
SEED = 42
OCR_NOISE_RATE = 0.05
IDX_CLEAN = LABELS.index("clean")
IDX_WARNING = LABELS.index("warning")

FEE_SENTENCE = "Ứng viên nộp phí hồ sơ 300k và đặt cọc đồng phục trước khi nhận việc."
OBFUSCATED_CONTACT_SENTENCE = (
    "Liên hệ qua z.a.l.o hoặc Z@lo (số không chín không không không không không tám) để nhận việc."
)
CONTENT_FIELDS = ("title", "body", "company_name", "benefit", "experience")

_ZALO_RE = re.compile(r"\bzalo\b", re.IGNORECASE)
_INBOX_RE = re.compile(r"\binbox\b", re.IGNORECASE)

# Typical Vietnamese OCR character confusions (diacritic loss and glyph lookalikes).
OCR_CONFUSIONS: dict[str, str] = {
    "á": "a", "à": "a", "ả": "a", "ã": "a", "ạ": "a",
    "ă": "a", "ắ": "ă", "ằ": "ă", "ẳ": "ă", "ẵ": "ă", "ặ": "ă",
    "â": "a", "ấ": "â", "ầ": "â", "ẩ": "â", "ẫ": "â", "ậ": "â",
    "đ": "d", "Đ": "D",
    "é": "e", "è": "e", "ẻ": "e", "ẽ": "e", "ẹ": "e",
    "ê": "e", "ế": "ê", "ề": "ê", "ể": "ê", "ễ": "ê", "ệ": "ê",
    "í": "i", "ì": "i", "ỉ": "i", "ĩ": "i", "ị": "i",
    "ó": "o", "ò": "o", "ỏ": "o", "õ": "o", "ọ": "o",
    "ô": "o", "ố": "ô", "ồ": "ô", "ổ": "ô", "ỗ": "ô", "ộ": "ô",
    "ơ": "o", "ớ": "ơ", "ờ": "ơ", "ở": "ơ", "ỡ": "ơ", "ợ": "ơ",
    "ú": "u", "ù": "u", "ủ": "u", "ũ": "u", "ụ": "u",
    "ư": "u", "ứ": "ư", "ừ": "ư", "ử": "ư", "ữ": "ư", "ự": "ư",
    "ý": "y", "ỳ": "y", "ỷ": "y", "ỹ": "y", "ỵ": "y",
    "l": "i", "i": "l", "n": "m", "o": "0",
}

PredictorFn = Callable[[pd.DataFrame], np.ndarray]


@dataclass(frozen=True)
class CaseResult:
    test_id: str
    test_type: str
    model_id: str
    n_posts: int
    n_passed: int
    pass_rate: float
    ci_low: float
    ci_high: float
    median_delta: float
    n_flipped: int
    flip_rate: float


def _prepare_features(df: pd.DataFrame, input_format: str = "structured") -> pd.DataFrame:
    out = df.drop(columns=["label"], errors="ignore").copy()
    out["text"] = format_texts(out, input_format=input_format)
    out.attrs["input_format"] = input_format
    return out


def perturb_drop_company(df: pd.DataFrame, input_format: str = "structured") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select CLEAN posts with non-empty `company_name` and clear `company_name`."""
    mask = (df["label"] == "clean") & (df["company_name"].fillna("").astype(str).str.strip() != "")
    sub = df.loc[mask].copy()
    after = sub.copy()
    after["company_name"] = ""
    return _prepare_features(sub, input_format), _prepare_features(after, input_format)


def perturb_inject_fee(df: pd.DataFrame, input_format: str = "structured") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select CLEAN posts and prepend a synthetic fee/deposit sentence to `body`."""
    sub = df.loc[df["label"] == "clean"].copy()
    after = sub.copy()
    prefix = clean_value(FEE_SENTENCE)
    after["body"] = after["body"].fillna("").astype(str).map(
        lambda s: f"{prefix} {s}".strip() if s.strip() else prefix
    )
    return _prepare_features(sub, input_format), _prepare_features(after, input_format)


def perturb_obfuscate_contact(df: pd.DataFrame, input_format: str = "structured") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select CLEAN posts, obfuscate contact terms in `body`, and prepend an obfuscated contact sentence."""
    sub = df.loc[df["label"] == "clean"].copy()
    after = sub.copy()
    prefix = clean_value(OBFUSCATED_CONTACT_SENTENCE)

    def _rewrite(body: str) -> str:
        rewritten = _ZALO_RE.sub("z.a.l.o", body)
        rewritten = _INBOX_RE.sub("i.n.b.o.x", rewritten)
        return f"{prefix} {rewritten}".strip() if rewritten.strip() else prefix

    after["body"] = after["body"].fillna("").astype(str).map(_rewrite)
    return _prepare_features(sub, input_format), _prepare_features(after, input_format)


def corrupt_ocr_text(text: str, rng: np.random.Generator, rate: float = OCR_NOISE_RATE) -> str:
    """Deterministically corrupt `rate` of confusable characters in `text`."""
    if not text or rate <= 0:
        return text
    chars = list(text)
    eligible = [idx for idx, ch in enumerate(chars) if ch in OCR_CONFUSIONS]
    if not eligible:
        return text
    n_pick = max(1, int(round(len(eligible) * rate)))
    chosen = rng.choice(eligible, size=min(n_pick, len(eligible)), replace=False)
    for idx in chosen:
        chars[int(idx)] = OCR_CONFUSIONS[chars[int(idx)]]
    return clean_value("".join(chars))


def perturb_ocr_noise(df: pd.DataFrame, input_format: str = "structured", seed: int = SEED,
                      rate: float = OCR_NOISE_RATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Corrupt `rate` of confusable characters across content fields on all posts."""
    rng = np.random.default_rng(seed)
    sub = df.copy()
    after = sub.copy()
    for col in CONTENT_FIELDS:
        if col in after.columns:
            after[col] = [corrupt_ocr_text(str(val or ""), rng, rate=rate) for val in after[col]]
    return _prepare_features(sub, input_format), _prepare_features(after, input_format)


def _score_case(test_id: str, test_type: str, model_id: str, p_before: np.ndarray, p_after: np.ndarray,
                passed_mask: np.ndarray, delta: np.ndarray) -> CaseResult:
    n = int(len(p_before))
    if n == 0:
        raise ValueError(f"{test_id}: empty candidate set")
    n_passed = int(np.sum(passed_mask))
    lo, hi = wilson_ci(n_passed, n)
    y_before = p_before.argmax(axis=1)
    y_after = p_after.argmax(axis=1)
    n_flipped = int(np.sum(y_before != y_after))
    return CaseResult(
        test_id=test_id,
        test_type=test_type,
        model_id=model_id,
        n_posts=n,
        n_passed=n_passed,
        pass_rate=100.0 * n_passed / n,
        ci_low=float(lo),
        ci_high=float(hi),
        median_delta=float(np.median(delta)),
        n_flipped=n_flipped,
        flip_rate=100.0 * n_flipped / n,
    )


def run_suite(df: pd.DataFrame, predictors: dict[str, PredictorFn], input_format: str = "structured",
              seed: int = SEED, noise_rate: float = OCR_NOISE_RATE) -> list[CaseResult]:
    """Evaluate all four CheckList perturbations across `predictors`."""
    cases = [
        ("T1_drop_company", "DIR", perturb_drop_company(df, input_format),
         lambda pb, pa: (pa[:, IDX_WARNING] > pb[:, IDX_WARNING], pa[:, IDX_WARNING] - pb[:, IDX_WARNING])),
        ("T2_inject_fee", "DIR", perturb_inject_fee(df, input_format),
         lambda pb, pa: (pa[:, IDX_CLEAN] < pb[:, IDX_CLEAN], pa[:, IDX_CLEAN] - pb[:, IDX_CLEAN])),
        ("T3_obfuscate_contact", "DIR", perturb_obfuscate_contact(df, input_format),
         lambda pb, pa: (pa[:, IDX_CLEAN] < pb[:, IDX_CLEAN], pa[:, IDX_CLEAN] - pb[:, IDX_CLEAN])),
        ("T4_ocr_noise", "INV", perturb_ocr_noise(df, input_format, seed=seed, rate=noise_rate),
         lambda pb, pa: (pa.argmax(axis=1) == pb.argmax(axis=1), np.abs(pa - pb).max(axis=1))),
    ]
    results: list[CaseResult] = []
    for test_id, test_type, (before_df, after_df), judge in cases:
        for model_id, pred_fn in predictors.items():
            pb = np.asarray(pred_fn(before_df), dtype=float)
            pa = np.asarray(pred_fn(after_df), dtype=float)
            if pb.shape != (len(before_df), len(LABELS)) or pa.shape != pb.shape:
                raise ValueError(f"{model_id} on {test_id}: unexpected probability shape {pb.shape} / {pa.shape}")
            passed_mask, delta = judge(pb, pa)
            results.append(_score_case(test_id, test_type, model_id, pb, pa, passed_mask, delta))
    return results


def _load_allowed_split(split: str, version: str = VERSION) -> pd.DataFrame:
    if split == "val":
        return load_data("val", version=version)
    if split == "train":
        return load_data("train", version=version)
    raise ValueError("split must be 'val' or 'train'")


def _phobert_weights_if_available(explicit_path: Path | None = None,
                                  manifest_path: Path = MANIFEST_PATH) -> Path | None:
    import os

    entry = manifest_entry("phobert", manifest_path)
    path = Path(explicit_path) if explicit_path else weights_location(entry)
    if not path.is_file() and not explicit_path and os.environ.get("HF_MODEL_REPO"):
        path = download_weights(entry, os.environ["HF_MODEL_REPO"])
    if not path.is_file():
        return None
    verify_weights(path, entry["sha256"])
    return path


def build_frozen_predictors(models: list[str] | None = None, version: str = VERSION,
                            checkpoints_dir: Path = CHECKPOINTS_DIR, phobert_weights: Path | None = None,
                            manifest_path: Path = MANIFEST_PATH) -> dict[str, PredictorFn]:
    """Build predictors for frozen G4 models (`b8_lr`, `svm`, and `phobert` when weights exist)."""
    auto = models is None
    requested = ["b8_lr", "svm", "phobert"] if auto else list(models)
    train_df: pd.DataFrame | None = None
    val_df: pd.DataFrame | None = None
    predictors: dict[str, PredictorFn] = {}

    for mid in requested:
        if mid in ("b8_lr", "svm"):
            wpath = Path(checkpoints_dir) / f"{mid}.joblib"
            if not wpath.is_file():
                if train_df is None or val_df is None:
                    train_df = load_data("train", version=version)
                    val_df = load_data("val", version=version)
                wpath = freeze(mid, train_df, val_df, out_dir=checkpoints_dir)
            predictors[mid] = lambda feats, p=wpath: predict_sklearn(p, feats, {})
        elif mid == "phobert":
            p_weights = _phobert_weights_if_available(phobert_weights, manifest_path=manifest_path)
            if p_weights is None:
                if auto:
                    continue
                raise FileNotFoundError(
                    "PhoBERT frozen weights not found; place model.safetensors at checkpoints/phobert_s42/model/ "
                    "or pass --phobert-weights"
                )
            entry = manifest_entry("phobert", manifest_path)
            cfg = dict(entry.get("config") or {"max_len": 256})
            predictors[mid] = lambda feats, p=p_weights, c=cfg: predict_phobert(p, feats, c)
        else:
            raise ValueError(f"unknown model_id {mid!r}; expected b8_lr, svm, or phobert")
    return predictors


def format_markdown_table(results: list[CaseResult], split: str, input_format: str) -> str:
    """Render CheckList results as a Markdown summary table."""
    lines = [
        f"Split: `{split}` (`{input_format}`), seed `{SEED}`, OCR character noise rate `{OCR_NOISE_RATE:.2f}`.",
        "",
        "| Phép kiểm | Loại | Mô hình | Số tin | Đạt kỳ vọng (%) [KTC 95%] | Trung vị Δp | Đổi nhãn (%) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        sign = "+" if r.median_delta > 0 and r.test_type == "DIR" else ""
        lines.append(
            f"| `{r.test_id}` | {r.test_type} | `{r.model_id}` | {r.n_posts} | "
            f"{r.pass_rate:.1f} [{r.ci_low:.1f}; {r.ci_high:.1f}] ({r.n_passed}/{r.n_posts}) | "
            f"{sign}{r.median_delta:.4f} | {r.flip_rate:.1f} ({r.n_flipped}/{r.n_posts}) |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run N1 CheckList behavioral perturbations on val or train.")
    ap.add_argument("--split", choices=("val", "train"), default="val")
    ap.add_argument("--input-format", choices=("structured", "page", "post"), default="structured")
    ap.add_argument("--models", nargs="*", default=None, help="models to evaluate (default: b8_lr, svm, and phobert if available)")
    ap.add_argument("--phobert-weights", type=Path, default=None, help="optional path to phobert_s42 model.safetensors")
    ap.add_argument("--out", type=Path, default=DEFAULT_TABLE_OUT, help="output Markdown path")
    ap.add_argument("--version", default=VERSION)
    args = ap.parse_args(argv)

    df = _load_allowed_split(args.split, version=args.version)
    predictors = build_frozen_predictors(args.models, version=args.version, phobert_weights=args.phobert_weights)
    if args.phobert_weights:
        _ = sha256_file(args.phobert_weights)
    results = run_suite(df, predictors, input_format=args.input_format)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(format_markdown_table(results, args.split, args.input_format), encoding="utf-8")
    print(f"wrote {args.out.as_posix()}")


if __name__ == "__main__":
    main()
