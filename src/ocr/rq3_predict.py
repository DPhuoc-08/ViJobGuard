"""Generate RQ3 free-text predictions for real images or synthetic test posts (#129).

Implements the plan-to-w10 v4 input contract: both the human reference branch and the OCR
branch go through ``prepare_free_texts()`` (``preprocess_free_text()``), never ``build_text()``.
Supports serialized ``joblib`` text pipelines, fitting the frozen B8 (LR) or M1 (SVM) baselines
on ``train`` only, HuggingFace sequence-classification checkpoints (single or seed ensemble, with
optional VnCoreNLP segmentation), and the PhoBERT + risk-feature hybrid no-missing variant.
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
import pandas as pd

from src.data.clean import clean_value
from src.data.load import LABELS
from src.eval import lock
from src.eval.preds import MODEL_ID, proba_in_label_order
from src.ocr.rq3 import prepare_free_texts, write_image_preds
from src.ocr.rq3_synthetic import load_g4, load_synthetic_texts

DEFAULT_PIPELINE = "vietocr:vgg_transformer"
HASH_FIELDS = ("image_sha256", "reference_sha256")
REAL_ID_RE = re.compile(r"real_[0-9]{3,}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
# Selected M1 configuration on 5-fold CV (reports/progress2/figures/M1_svm.md, #123).
SVM_SELECTED_CFG = {"ngram_range": (1, 2), "C": 1, "class_weight": None}
HYBRID_WEIGHTS_FILE = "model.safetensors"
HYBRID_SPEC_FILE = "hybrid.json"
HYBRID_FEATURES_FILE = "features.joblib"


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
    estimator = joblib.load(model_path)
    # G4 stores DataFrame pipelines; reuse fitted text steps without refitting.
    steps = getattr(estimator, "named_steps", {})
    if "features" in steps:
        from app.export_model import to_text_pipeline

        return to_text_pipeline(estimator)
    if list(steps) == ["select", "tfidf", "clf"]:
        return estimator[1:]
    return estimator


def fit_b8_text_pipeline(splits_dir: Path | None = None):
    """Fit the frozen B8 TF-IDF + LR configuration on train v2 only (never touches val/test)."""
    from app.export_model import fit_b8, to_text_pipeline
    from src.data.split import load_data

    train = load_data("train", splits_dir=splits_dir)
    return to_text_pipeline(fit_b8(train))


def fit_svm_text_pipeline(splits_dir: Path | None = None):
    """Fit the frozen M1 TF-IDF + calibrated LinearSVC config on train v2 only (never touches val/test)."""
    from sklearn.pipeline import Pipeline
    from src.data.split import load_data
    from src.models.svm import SEED, build_svm

    train = load_data("train", splits_dir=splits_dir)
    full = build_svm(SVM_SELECTED_CFG, seed=SEED).fit(train, train["label"])
    tfidf = full.named_steps["tfidf"]
    if hasattr(tfidf, "stop_words_"):
        delattr(tfidf, "stop_words_")
    pipe = Pipeline([("tfidf", tfidf), ("clf", full.named_steps["clf"])])
    gap = float(np.abs(full.predict_proba(train) - pipe.predict_proba(train["text"].tolist())).max())
    if gap > 1e-12:
        raise RuntimeError(f"Exported SVM text pipeline differs from full pipeline (max |dp| = {gap:.2e})")
    return pipe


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
    _already_prepared: bool = False,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Run ``prepare_free_texts`` (and optional VnCoreNLP segmentation) through an HF classifier."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if max_length < 1:
        raise ValueError("max_length must be positive")

    cleaned = [str(t) for t in texts] if _already_prepared else prepare_free_texts(texts)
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


def predict_with_hf_seqcls_ensemble(
    model_paths: Iterable[Path],
    texts: Iterable[object],
    *,
    batch_size: int = 32,
    max_length: int = 256,
    segment: bool = False,
    device: str | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Average predicted class probabilities across one or more HF sequence-classification checkpoints."""
    paths = [Path(p) for p in model_paths]
    if not paths:
        raise ValueError("At least one model_path is required")
    if len(paths) == 1:
        return predict_with_hf_seqcls(
            paths[0],
            texts,
            batch_size=batch_size,
            max_length=max_length,
            segment=segment,
            device=device,
        )
    cleaned = prepare_free_texts(texts)
    if segment:
        from src.prep.segment import segmented

        cleaned = ["" if not text.strip() else segmented(text) for text in cleaned]
    ordered_probas = []
    for path in paths:
        proba, cls = predict_with_hf_seqcls(
            path,
            cleaned,
            batch_size=batch_size,
            max_length=max_length,
            segment=False,
            device=device,
            _already_prepared=True,
        )
        ordered_probas.append(proba_in_label_order(proba, classes=cls))
    return np.mean(ordered_probas, axis=0), tuple(LABELS)


def _load_hybrid_checkpoint(model_dir: Path):
    """Load (HybridClassifier in eval mode, FeatureMatrix) from a saved hybrid checkpoint directory."""
    model_dir = _require_regular_path(Path(model_dir), "hybrid checkpoint directory", expect_dir=True)
    for fname in (HYBRID_SPEC_FILE, HYBRID_WEIGHTS_FILE, HYBRID_FEATURES_FILE):
        _require_regular_path(model_dir / fname, fname)

    from src.models import hybrid

    if hasattr(hybrid, "load_model"):
        model, fm = hybrid.load_model(model_dir)
    else:
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel

        spec = json.loads((model_dir / HYBRID_SPEC_FILE).read_text(encoding="utf-8"))
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(str(model_dir)))
        model = hybrid.HybridClassifier(
            encoder,
            spec["n_features"],
            hidden=spec["hidden"],
            dropout=spec["dropout"],
        )
        model.load_state_dict(load_file(str(model_dir / HYBRID_WEIGHTS_FILE)))
        model.eval()
        fm = joblib.load(model_dir / HYBRID_FEATURES_FILE)
        if list(fm.feature_names_) != spec["feature_names"]:
            raise ValueError(f"{model_dir}: {HYBRID_FEATURES_FILE} does not match {HYBRID_SPEC_FILE}")

    if "missing" in tuple(fm.groups):
        raise ValueError(
            "RQ3 free-text hybrid predictions require the no-missing variant "
            "(groups without 'missing'; plan-to-w10 v4)"
        )
    return model, fm


def predict_with_hybrid(
    model_paths: Path | Iterable[Path] | None,
    texts: Iterable[object],
    *,
    batch_size: int = 32,
    max_length: int = 256,
    segment: bool = False,
    device: str | None = None,
    tokenizer=None,
    model=None,
    feature_matrix=None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Predict free-text probabilities with the PhoBERT + risk-feature hybrid (no-missing variant).

    Both branches pass base-cleaned text into ``FeatureMatrix.transform_free_text()`` (preserving
    case/emoji/styled Unicode for risk/obfuscation features without ``build_text()``) and P0 text
    via ``prepare_free_texts()`` (plus optional VnCoreNLP segmentation) into the encoder.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if max_length < 1:
        raise ValueError("max_length must be positive")

    raw_list = ["" if pd.isna(t) else str(t) for t in texts]
    base_texts = [clean_value(t) for t in raw_list]
    enc_texts = prepare_free_texts(raw_list)
    if segment:
        from src.prep.segment import segmented

        enc_texts = ["" if not t.strip() else segmented(t) for text in enc_texts for t in (text,)]

    if not raw_list:
        return np.empty((0, len(LABELS)), dtype=float), tuple(LABELS)

    import torch
    from src.models import hybrid

    target_device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if model is not None or feature_matrix is not None:
        if model is None or feature_matrix is None or tokenizer is None:
            raise ValueError("tokenizer, model, and feature_matrix must all be provided together")
        if "missing" in tuple(feature_matrix.groups):
            raise ValueError(
                "RQ3 free-text hybrid predictions require the no-missing variant "
                "(groups without 'missing'; plan-to-w10 v4)"
            )
        encoded = tokenizer(enc_texts, max_length=max_length, truncation=True)
        pad_id = int(getattr(tokenizer, "pad_token_id", 1) or 1)
        ds = hybrid.HybridDataset(encoded, feature_matrix.transform_free_text(base_texts))
        proba = hybrid.predict_proba(model.to(target_device), ds, batch_size=batch_size,
                                     pad_token_id=pad_id, device=target_device)
        return np.asarray(proba, dtype=float), tuple(LABELS)

    if model_paths is None:
        raise ValueError("model_paths is required when model/feature_matrix are not provided")
    paths = [Path(model_paths)] if isinstance(model_paths, (str, Path)) else [Path(p) for p in model_paths]
    if not paths:
        raise ValueError("At least one hybrid checkpoint path is required")

    from transformers import AutoTokenizer

    probas = []
    for path in paths:
        mdl, fm = _load_hybrid_checkpoint(path)
        tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(str(path))
        encoded = tok(enc_texts, max_length=max_length, truncation=True)
        pad_id = int(getattr(tok, "pad_token_id", 1) or 1)
        ds = hybrid.HybridDataset(encoded, fm.transform_free_text(base_texts))
        part = hybrid.predict_proba(mdl.to(target_device), ds, batch_size=batch_size,
                                    pad_token_id=pad_id, device=target_device)
        probas.append(np.asarray(part, dtype=float))
        del mdl
    return np.mean(probas, axis=0), tuple(LABELS)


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
    ref_path, ocr_path = write_rq3_preds(
        out_dir / model_id, image_ids, {"reference": ref_texts, "ocr": ocr_texts}, predictor_fn,
    )
    return ref_path, ocr_path


def write_rq3_preds(model_dir: Path, ids: list[str], texts: dict[str, list[str]], predictor_fn: Callable) -> tuple[Path, ...]:
    if model_dir.is_symlink() or model_dir.parent.is_symlink():
        raise ValueError("Symlink not allowed for prediction output directory")
    predicted = {branch: predictor_fn(values) for branch, values in texts.items()}
    return tuple(write_image_preds(model_dir / f"{branch}.csv", ids, proba, classes=classes)
                 for branch, (proba, classes) in predicted.items())


def verify_synthetic_weights(model_id: str, weights: Path, manifest_path: Path, marker_path: Path) -> None:
    manifest, _ = load_g4(manifest_path, marker_path)
    frozen = next((row for row in manifest["models"] if row["model_id"] == model_id), None)
    if frozen is None or _sha256_file(weights) != frozen["sha256"]:
        raise ValueError("Model ID and weights must match an entry in the G4 freeze manifest")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate RQ3 free-text predictions for real OCR images or synthetic test posts."
    )
    parser.add_argument("--ocr-csv", type=Path, required=True, help="Completed run_ocr ocr_outputs.csv")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--references", type=Path, help="Directory of approved <image_id>.txt files for real images")
    source.add_argument("--synthetic-dataset", type=Path, help="Folder containing the synthetic test image manifest")
    parser.add_argument("--freeze-manifest", type=Path, default=lock.MANIFEST_PATH)
    parser.add_argument("--test-marker", type=Path, default=lock.MARKER_PATH)
    parser.add_argument("--out-dir", type=Path, required=True, help="Output root directory (writes <model_id>/*.csv)")
    parser.add_argument("--model-id", required=True, help="Model directory name (lowercase, digits, underscore)")
    parser.add_argument(
        "--backend",
        choices=["joblib", "b8-train", "svm-train", "hf-seqcls", "hybrid"],
        required=True,
    )
    parser.add_argument("--model-path", type=Path, help="Model file (joblib) or checkpoint directory (hf-seqcls/hybrid)")
    parser.add_argument(
        "--extra-model-paths",
        type=Path,
        nargs="+",
        help="Optional additional checkpoint directories to probability-average (hf-seqcls/hybrid ensembles)",
    )
    parser.add_argument("--meta-json", type=Path, help="Optional meta.json for SHA-256 verification (joblib only)")
    parser.add_argument("--pipeline", default=DEFAULT_PIPELINE, help=f"OCR pipeline filter (default: {DEFAULT_PIPELINE})")
    parser.add_argument("--reference-provenance", type=Path, help="Optional REFERENCE_PROVENANCE.json / inventory JSON")
    parser.add_argument("--splits-dir", type=Path, help="Optional splits directory for --backend b8-train / svm-train")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size (hf-seqcls/hybrid)")
    parser.add_argument("--max-length", type=int, default=256, help="Max token length (hf-seqcls/hybrid)")
    parser.add_argument("--segment", action="store_true", help="Apply VnCoreNLP word segmentation (hf-seqcls/hybrid)")
    parser.add_argument("--device", help="Torch device override (hf-seqcls/hybrid)")
    args = parser.parse_args(argv)

    if not MODEL_ID.fullmatch(args.model_id):
        parser.error("Model id must use lowercase letters, digits and underscores")
    if args.backend in ("joblib", "hf-seqcls", "hybrid") and args.model_path is None:
        parser.error(f"--model-path is required for --backend {args.backend}")
    if args.extra_model_paths and args.backend not in ("hf-seqcls", "hybrid"):
        parser.error("--extra-model-paths is only supported with --backend hf-seqcls or hybrid")
    if args.meta_json is not None and args.backend != "joblib":
        parser.error("--meta-json is only supported with --backend joblib")
    if args.splits_dir is not None and args.backend not in ("b8-train", "svm-train"):
        parser.error("--splits-dir is only supported with --backend b8-train or svm-train")
    if (args.segment or args.device is not None) and args.backend not in ("hf-seqcls", "hybrid"):
        parser.error("--segment and --device are only supported with --backend hf-seqcls or hybrid")
    if args.synthetic_dataset:
        if args.reference_provenance or args.extra_model_paths or args.backend in ("b8-train", "svm-train"):
            parser.error("Synthetic predictions require one frozen checkpoint and the synthetic dataset manifest")
        weights = args.model_path if args.backend == "joblib" else args.model_path / HYBRID_WEIGHTS_FILE
        verify_synthetic_weights(args.model_id, weights, args.freeze_manifest, args.test_marker)

    if args.backend == "joblib":
        estimator = load_joblib_estimator(args.model_path, args.meta_json)
        predictor = lambda texts: predict_with_estimator(estimator, texts)  # noqa: E731
    elif args.backend == "b8-train":
        estimator = fit_b8_text_pipeline(args.splits_dir)
        predictor = lambda texts: predict_with_estimator(estimator, texts)  # noqa: E731
    elif args.backend == "svm-train":
        estimator = fit_svm_text_pipeline(args.splits_dir)
        predictor = lambda texts: predict_with_estimator(estimator, texts)  # noqa: E731
    elif args.backend == "hf-seqcls":
        all_paths = [args.model_path, *(args.extra_model_paths or ())]
        predictor = lambda texts: predict_with_hf_seqcls_ensemble(  # noqa: E731
            all_paths,
            texts,
            batch_size=args.batch_size,
            max_length=args.max_length,
            segment=args.segment,
            device=args.device,
        )
    else:
        all_paths = [args.model_path, *(args.extra_model_paths or ())]
        predictor = lambda texts: predict_with_hybrid(  # noqa: E731
            all_paths,
            texts,
            batch_size=args.batch_size,
            max_length=args.max_length,
            segment=args.segment,
            device=args.device,
        )

    if args.synthetic_dataset:
        ids, texts = load_synthetic_texts(args.synthetic_dataset, args.ocr_csv, pipeline=args.pipeline)
        paths = write_rq3_preds(args.out_dir / args.model_id, ids, texts, predictor)
        print(f"Wrote RQ3 predictions for {args.model_id} ({len(ids)} posts): " + ", ".join(map(str, paths)))
        return 0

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
    except (ValueError, OSError, lock.LockError) as exc:
        raise SystemExit(str(exc)) from None
