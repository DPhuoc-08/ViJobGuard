"""Download all OCR model assets once; inference can then run fully locally.

Run in a terminal with network access: python -m src.ocr.prepare_models
Only public official PaddlePaddle and VietOCR assets are downloaded. Dataset
images and reference texts are never sent to model hosts.
"""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

import requests
import yaml


ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = ROOT / "data/ocr_pairs/models"
DET_MODEL = "PP-OCRv5_mobile_det"
# Recognizers compared in docs/ocr_notes.md: the pilot's PP-OCRv3 Latin model and
# the two models PaddleOCR 3.7 maps lang="vi" to (PP-OCRv5 and PP-OCRv6).
REC_MODELS = ("latin_PP-OCRv3_mobile_rec", "latin_PP-OCRv5_mobile_rec", "PP-OCRv6_medium_rec")
PADDLE_MODELS = (DET_MODEL, *REC_MODELS)
BOS_BASE = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0"
VIET_BASE = "https://vocr.vn/data/vietocr"


def download(url, path):
    """Commit a complete download atomically; never reuse partial downloads."""
    if path.is_file() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {path.name}", flush=True)
    with requests.get(url, stream=True, timeout=(10, 60)) as response:
        response.raise_for_status()
        with part.open("wb") as handle:
            for block in response.iter_content(1024 * 1024):
                if block:
                    handle.write(block)
        expected = response.headers.get("Content-Length")
        if expected is not None and not response.headers.get("Content-Encoding"):
            if part.stat().st_size != int(expected):
                raise IOError(f"Incomplete download: {path.name}")
    if not part.stat().st_size:
        raise IOError(f"Empty download: {path.name}")
    part.replace(path)


def extract_model(archive, destination):
    if (destination / "inference.yml").is_file():
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary)
        with tarfile.open(archive) as package:
            for member in package.getmembers():
                target = (staging / member.name).resolve()
                if not target.is_relative_to(staging.resolve()) or member.issym() or member.islnk():
                    raise ValueError("Archive contains an unsafe path or link")
            package.extractall(staging, filter="data")
        configs = list(staging.rglob("inference.yml"))
        if len(configs) != 1:
            raise ValueError(f"Expected one inference model in {archive.name}")
        shutil.copytree(configs[0].parent, destination, dirs_exist_ok=True)


def missing_assets(root=MODEL_ROOT, models=PADDLE_MODELS):
    required = [root / model / "inference.yml" for model in models]
    required += [root / "vietocr/config.yml", root / "vietocr/vgg_transformer.pth"]
    missing = [str(path) for path in required if not path.is_file() or not path.stat().st_size]
    for model in models:
        directory = root / model
        if not any(directory.glob("*.pdiparams")):
            missing.append(str(directory / "*.pdiparams"))
        if not ((directory / "inference.json").is_file() or (directory / "inference.pdmodel").is_file()):
            missing.append(str(directory / "inference.json (or inference.pdmodel)"))
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL_ROOT)
    parser.add_argument("--app-only", action="store_true",
                        help="prepare only what the app loads: the detector and VietOCR")
    args = parser.parse_args()
    models = (DET_MODEL,) if args.app_only else PADDLE_MODELS
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    provenance = dict(status="starting", sources={}, errors=[])
    tasks = [(model, f"{BOS_BASE}/{model}_infer.tar") for model in models]
    for name, url in tasks:
        try:
            archive = root / "downloads" / f"{name}.tar"
            download(url, archive)
            extract_model(archive, root / name)
            provenance["sources"][name] = url
        except (requests.RequestException, OSError, ValueError, tarfile.TarError) as error:
            provenance["errors"].append(dict(asset=name, error=str(error)))
            print(f"Failed {name}: {type(error).__name__}", flush=True)
    try:
        base_path = root / "vietocr/base.yml"
        model_path = root / "vietocr/vgg-transformer.yml"
        download(f"{VIET_BASE}/config/base.yml", base_path)
        download(f"{VIET_BASE}/config/vgg-transformer.yml", model_path)
        config = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        config.update(yaml.safe_load(model_path.read_text(encoding="utf-8")))
        url = config["weights"]
        if not url.startswith(VIET_BASE + "/"):
            raise ValueError("Unexpected weight source in official VietOCR config")
        weights = root / "vietocr/vgg_transformer.pth"
        download(url, weights)
        config["weights"] = str(weights)
        config["device"] = "cpu"
        config["cnn"]["pretrained"] = False
        config["predictor"]["beamsearch"] = False
        (root / "vietocr/config.yml").write_text(
            yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        provenance["sources"]["vietocr"] = url
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        provenance["errors"].append(dict(asset="vietocr", error=str(error)))
        print(f"Failed VietOCR: {type(error).__name__}", flush=True)
    missing = missing_assets(root, models)
    provenance.update(status="ready" if not missing else "incomplete", missing=missing)
    provenance["sha256"] = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file() and path.suffix in
        (".yml", ".json", ".pdiparams", ".pdmodel", ".pth") and path.name != "assets.json"
    }
    (root / "assets.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Model assets: {provenance['status']}; details: {root / 'assets.json'}", flush=True)
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
