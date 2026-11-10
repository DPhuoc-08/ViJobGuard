"""Which Vietnamese accented letters can a recognizer output at all?

python -m src.ocr.charset
A recognizer can only emit characters of its own dictionary, so a letter missing
there is a guaranteed error whenever it occurs in an image. Reads the dictionaries
shipped with the downloaded models (see prepare_models.py); no image is opened.
"""

import argparse
from pathlib import Path

import yaml

from src.ocr.prepare_models import MODEL_ROOT, REC_MODELS

# 67 lowercase letters that carry a diacritic (tone and/or vowel mark), plus đ.
VIETNAMESE_LOWER = ("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩị"
                    "òóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")
VIETNAMESE_LETTERS = VIETNAMESE_LOWER + VIETNAMESE_LOWER.upper()


def missing_vietnamese(dictionary) -> dict:
    """Split the accented letters a dictionary lacks into lowercase and uppercase."""
    known = set(dictionary)
    return dict(lower="".join(c for c in VIETNAMESE_LOWER if c not in known),
                upper="".join(c for c in VIETNAMESE_LOWER.upper() if c not in known))


def paddle_dictionary(model_dir: Path) -> list:
    config = yaml.safe_load((Path(model_dir) / "inference.yml").read_text(encoding="utf-8"))
    return config["PostProcess"]["character_dict"]


def vietocr_dictionary(config_path: Path) -> list:
    return list(yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["vocab"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=MODEL_ROOT)
    parser.add_argument("--rec-model", nargs="+", default=list(REC_MODELS))
    args = parser.parse_args()
    dictionaries = {model: paddle_dictionary(args.models_dir / model) for model in args.rec_model}
    dictionaries["vietocr vgg_transformer"] = vietocr_dictionary(args.models_dir / "vietocr/config.yml")
    print("| Recognizer | Dictionary size | Missing lowercase (of 67) | Missing uppercase (of 67) | Missing letters |")
    print("|---|---:|---:|---:|---|")
    for name, dictionary in dictionaries.items():
        missing = missing_vietnamese(dictionary)
        letters = " ".join(missing["lower"] + missing["upper"]) or "none"
        print(f"| {name} | {len(dictionary)} | {len(missing['lower'])} | {len(missing['upper'])} | {letters} |")


if __name__ == "__main__":
    main()
