"""Generate RQ3 free-text predictions (reference.csv, ocr.csv) for real images (#129).

Implements the plan-to-w10 v4 input contract: both the human reference branch and the OCR
branch go through ``prepare_free_texts()`` (``preprocess_free_text()``), never ``build_text()``.
Supports serialized ``joblib`` text pipelines, fitting the frozen B8 baseline on ``train`` only,
and HuggingFace sequence-classification checkpoints (with optional VnCoreNLP segmentation).
Never reads val/test splits or writes raw post text or PII to CSV/logs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path

import joblib
import numpy as np

from src.data.load import LABELS
from src.eval.preds import MODEL_ID
from src.ocr.rq3 import prepare_free_texts, write_image_preds

DEFAULT_PIPELINE = "vietocr:vgg_transformer"
HASH_FIELDS = ("image_sha256", "reference_sha256")
REAL_ID_RE = re.compile(r"real_[0-9]{3,}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_regular_path(path: Path, label: str, *, expect_dir: bool = False) -> Path:
    if path.is_symlink():
        raise ValueError(f"Symlink not allowed for {label}")
    if expect_dir:
        if not path.is_dir():
            raise ValueError(f"Missing directory for {label}: {path}")
    elif not path.is_file():
        raise ValueError(f"Missing file for {label}: {path}")
    return path


def load_approved_inventory(path: Path) -> dict[str, dict]:
    """Read merged provenance or preflight JSON containing approved real input hashes."""
    _require_regular_path(path, "reference provenance")
    try:
        document = json.loads(path.read_bytes())
    except (ValueError, RecursionError):
        raise ValueError("Reference provenance must be valid JSON") from None
    rows = document.get("inventory") if isinstance(document, dict) else document
    if not isinstance(rows, list) or not rows:
        raise ValueError("Reference provenance must contain a nonempty inventory")

    approved: dict[str, dict] = {}
    for entry in rows:
        ident = entry.get("image_id") if isinstance(entry, dict) else None
        if not isinstance(ident, str) or not REAL_ID_RE.fullmatch(ident) or ident in approved:
            raise ValueError("Reference provenance must contain unique real image IDs")
        for field in HASH_FIELDS:
            value = entry.get(field)
            if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
                raise ValueError(f"Reference provenance has invalid {field} for {ident}")
        approved[ident] = entry
    return approved


def load_real_ocr_pairs(
    ocr_csv: Path,
    references_dir: Path,
    *,
    pipeline: str = DEFAULT_PIPELINE,
    reference_provenance: Path | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Load sorted (image_id, reference_text, ocr_text) triples for real OCR rows."""
    ocr_csv = _require_regular_path(Path(ocr_csv), "ocr_outputs.csv")
    references_dir = _require_regular_path(Path(references_dir), "references directory", expect_dir=True)
    references_root = references_dir.resolve()

    with ocr_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        required = {"image_id", "image_type", "pipeline", "text"}
        missing_cols = sorted(required - fieldnames)
        if missing_cols:
            raise ValueError(f"ocr_outputs.csv missing required columns: {', '.join(missing_cols)}")
        row_by_id: dict[str, dict[str, str]] = {}
        for row in reader:
            if row["image_type"] != "real" or row["pipeline"] != pipeline:
                continue
            ident = row["image_id"].strip()
            if not ident or Path(ident).name != ident or "/" in ident or "\\" in ident:
                raise ValueError("Invalid image_id in ocr_outputs.csv")
            if ident in row_by_id:
                raise ValueError(f"Duplicate real image_id for pipeline {pipeline}: {ident}")
            row_by_id[ident] = row

    if not row_by_id:
        raise ValueError(f"No real OCR rows found for pipeline {pipeline}")

    approved = load_approved_inventory(Path(reference_provenance)) if reference_provenance is not None else None
    if approved is not None:
        missing_ids = sorted(set(approved) - set(row_by_id))
        extra_ids = sorted(set(row_by_id) - set(approved))
        if missing_ids or extra_ids:
            raise ValueError(
                f"Real OCR rows do not match approved inventory "
                f"({len(missing_ids)} missing, {len(extra_ids)} unexpected)"
            )

    image_ids = sorted(row_by_id)
    ref_texts: list[str] = []
    ocr_texts: list[str] = []
    for ident in image_ids:
        ref_path = references_dir / f"{ident}.txt"
        if ref_path.is_symlink():
            raise ValueError(f"Symlink not allowed for reference {ident}")
        if not ref_path.resolve().is_relative_to(references_root):
            raise ValueError(f"Unsafe reference path outside references directory for {ident}")
        if not ref_path.is_file():
            raise ValueError(f"Missing reference transcript for {ident}")
        ref_bytes = ref_path.read_bytes()
        ref_sha = hashlib.sha256(ref_bytes).hexdigest()
        try:
            ref_text = ref_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"Reference transcript is not valid UTF-8 for {ident}") from None

        row = row_by_id[ident]
        if approved is not None:
            entry = approved[ident]
            for field in HASH_FIELDS:
                if not row.get(field):
                    raise ValueError(f"Missing {field} in ocr_outputs.csv for {ident}")
                if row[field] != entry[field]:
                    raise ValueError(f"{field} in ocr_outputs.csv does not match approved inventory for {ident}")
            if ref_sha != entry["reference_sha256"]:
                raise ValueError(f"Reference file bytes do not match approved inventory for {ident}")

        ref_texts.append(ref_text)
        ocr_texts.append(row["text"])

    return image_ids, ref_texts, ocr_texts


def load_joblib_estimator(model_path: Path, meta_path: Path | None = None):
    """Load a joblib text pipeline, verifying its SHA-256 against meta.json when provided."""
    model_path = _require_regular_path(Path(model_path), "joblib model")
    if meta_path is not None:
        meta_path = _require_regular_path(Path(meta_path), "model meta.json")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except ValueError:
            raise ValueError("Model meta.json must be valid JSON") from None
        expected = meta.get("sha256")
        if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
            raise ValueError("Model meta.json must contain a valid sha256")
        if _sha256_file(model_path) != expected:
            raise ValueError(f"{model_path.name} sha256 does not match {meta_path.name}")
    return joblib.load(model_path)


def fit_b8_text_pipeline(splits_dir: Path | None = None):
    """Fit the frozen B8 TF-IDF + LR configuration on train v2 only (never touches val/test)."""
    from app.export_model import fit_b8, to_text_pipeline
    from src.data.split import load_data

    train = load_data("train", splits_dir=splits_dir)
    return to_text_pipeline(fit_b8(train))


def predict_with_estimator(estimator, texts: Iterable[object]) -> tuple[np.ndarray, object]:
    """Run ``prepare_free_texts`` and ``estimator.predict_proba`` without ``build_text``."""
    cleaned = prepare_free_texts(texts)
    proba = np.asarray(estimator.predict_proba(cleaned), dtype=float)
    return proba, estimator.classes_


def _resolve_hf_classes(model) -> tuple[str, ...]:
    id2label = getattr(getattr(model, "config", None), "id2label", None)
    if not id2label:
        return tuple(LABELS)
    if not isinstance(id2label, dict):
        raise ValueError("Model config.id2label must be a mapping")
    parsed: dict[int, str] = {}
    for key, val in id2label.items():
        try:
            idx = int(key)
        except (TypeError, ValueError):
            raise ValueError("Model config.id2label keys must be integers") from None
        parsed[idx] = str(val).strip().lower()
    expected_indices = list(range(len(parsed)))
    if sorted(parsed) != expected_indices:
        raise ValueError("Model config.id2label indices must be contiguous starting at 0")
    classes = tuple(parsed[i] for i in expected_indices)
    if sorted(classes) != sorted(LABELS):
        raise ValueError(f"Model config.id2label {classes} does not match expected labels {LABELS}")
    return classes


def predict_with_hf_seqcls(
    model_path: Path | None,
    texts: Iterable[object],
    *,
    batch_size: int = 32,
    max_length: int = 256,
    segment: bool = False,
    device: str | None = None,
    tokenizer=None,
    model=None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Run ``prepare_free_texts`` (and optional VnCoreNLP segmentation) through an HF classifier."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if max_length < 1:
        raise ValueError("max_length must be positive")

    cleaned = prepare_free_texts(texts)
    if segment:
        from src.prep.segment import segmented

        cleaned = ["" if not text.strip() else segmented(text) for text in cleaned]

    loaded_from_disk = False
    if tokenizer is None or model is None:
        if model_path is None:
            raise ValueError("model_path is required when tokenizer or model is not provided")
        model_path = Path(model_path)
        if model_path.is_symlink():
            raise ValueError("Symlink not allowed for HF model path")
        if not model_path.exists():
            raise ValueError(f"Missing HF model path: {model_path}")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        if model is None:
            model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
            loaded_from_disk = True

    import torch

    if device is not None:
        target_device = torch.device(device)
    else:
        try:
            target_device = next(model.parameters()).device
        except (StopIteration, AttributeError):
            target_device = torch.device("cpu")

    if (device is not None or loaded_from_disk) and hasattr(model, "to"):
        model.to(target_device)
    if hasattr(model, "eval"):
        model.eval()

    classes = _resolve_hf_classes(model)
    if not cleaned:
        return np.empty((0, len(classes)), dtype=float), classes

    chunks = []
    with torch.no_grad():
        for start in range(0, len(cleaned), batch_size):
            batch = cleaned[start:start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: (v.to(target_device) if hasattr(v, "to") else v) for k, v in encoded.items()}
            outputs = model(**encoded)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            chunks.append(probs)

    proba = np.vstack(chunks).astype(float)
    if proba.shape != (len(cleaned), len(classes)):
        raise ValueError(f"Unexpected probability matrix shape {proba.shape}")
    return proba, classes


def generate_rq3_preds(
    ocr_csv: Path,
    references_dir: Path,
    out_dir: Path,
    model_id: str,
    predictor_fn: Callable[[list[str]], tuple[np.ndarray, object]],
    *,
    pipeline: str = DEFAULT_PIPELINE,
    reference_provenance: Path | None = None,
) -> tuple[Path, Path]:
    """Generate validated reference.csv and ocr.csv under ``out_dir / model_id``."""
    if not MODEL_ID.fullmatch(model_id):
        raise ValueError("Model id must use lowercase letters, digits and underscores")
    out_dir = Path(out_dir)
    if out_dir.is_symlink():
        raise ValueError("Symlink not allowed for output directory")

    image_ids, ref_texts, ocr_texts = load_real_ocr_pairs(
        ocr_csv,
        references_dir,
        pipeline=pipeline,
        reference_provenance=reference_provenance,
    )
    ref_proba, ref_classes = predictor_fn(ref_texts)
    ocr_proba, ocr_classes = predictor_fn(ocr_texts)

    model_dir = out_dir / model_id
    if model_dir.is_symlink():
        raise ValueError("Symlink not allowed for model output directory")
    ref_path = write_image_preds(model_dir / "reference.csv", image_ids, ref_proba, classes=ref_classes)
    ocr_path = write_image_preds(model_dir / "ocr.csv", image_ids, ocr_proba, classes=ocr_classes)
    return ref_path, ocr_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate RQ3 v4 free-text predictions (reference.csv and ocr.csv) for real OCR images."
    )
    parser.add_argument("--ocr-csv", type=Path, required=True, help="Completed run_ocr ocr_outputs.csv")
    parser.add_argument("--references", type=Path, required=True, help="Directory of approved <image_id>.txt files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output root directory (writes <model_id>/*.csv)")
    parser.add_argument("--model-id", required=True, help="Model directory name (lowercase, digits, underscore)")
    parser.add_argument("--backend", choices=["joblib", "b8-train", "hf-seqcls"], required=True)
    parser.add_argument("--model-path", type=Path, help="Model file (joblib) or checkpoint directory (hf-seqcls)")
    parser.add_argument("--meta-json", type=Path, help="Optional meta.json for SHA-256 verification (joblib only)")
    parser.add_argument("--pipeline", default=DEFAULT_PIPELINE, help=f"OCR pipeline filter (default: {DEFAULT_PIPELINE})")
    parser.add_argument("--reference-provenance", type=Path, help="Optional REFERENCE_PROVENANCE.json / inventory JSON")
    parser.add_argument("--splits-dir", type=Path, help="Optional splits directory for --backend b8-train")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size (hf-seqcls)")
    parser.add_argument("--max-length", type=int, default=256, help="Max token length (hf-seqcls)")
    parser.add_argument("--segment", action="store_true", help="Apply VnCoreNLP word segmentation (hf-seqcls)")
    parser.add_argument("--device", help="Torch device override (hf-seqcls)")
    args = parser.parse_args(argv)

    if not MODEL_ID.fullmatch(args.model_id):
        parser.error("Model id must use lowercase letters, digits and underscores")
    if args.backend in ("joblib", "hf-seqcls") and args.model_path is None:
        parser.error(f"--model-path is required for --backend {args.backend}")
    if args.meta_json is not None and args.backend != "joblib":
        parser.error("--meta-json is only supported with --backend joblib")
    if args.splits_dir is not None and args.backend != "b8-train":
        parser.error("--splits-dir is only supported with --backend b8-train")
    if (args.segment or args.device is not None) and args.backend != "hf-seqcls":
        parser.error("--segment and --device are only supported with --backend hf-seqcls")

    if args.backend == "joblib":
        estimator = load_joblib_estimator(args.model_path, args.meta_json)
        predictor = lambda texts: predict_with_estimator(estimator, texts)  # noqa: E731
    elif args.backend == "b8-train":
        estimator = fit_b8_text_pipeline(args.splits_dir)
        predictor = lambda texts: predict_with_estimator(estimator, texts)  # noqa: E731
    else:
        predictor = lambda texts: predict_with_hf_seqcls(  # noqa: E731
            args.model_path,
            texts,
            batch_size=args.batch_size,
            max_length=args.max_length,
            segment=args.segment,
            device=args.device,
        )

    ref_path, ocr_path = generate_rq3_preds(
        args.ocr_csv,
        args.references,
        args.out_dir,
        args.model_id,
        predictor,
        pipeline=args.pipeline,
        reference_provenance=args.reference_provenance,
    )
    with ref_path.open(encoding="utf-8", newline="") as handle:
        count = sum(1 for _ in csv.DictReader(handle))
    print(f"Wrote RQ3 predictions for {args.model_id} ({count} images): {ref_path}, {ocr_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
