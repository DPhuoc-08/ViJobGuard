"""One command to prepare weights and run real + synthetic paired OCR evaluation.

python -m src.ocr.pilot
Downloads only model assets. Images remain local. Stop immediately on a failed
stage so incomplete runs cannot be mistaken for a completed evaluation.
"""

import subprocess
import sys

from src.ocr.prepare_models import MODEL_ROOT, ROOT, missing_assets


def main():
    stages = []
    if missing_assets(MODEL_ROOT):
        stages.append(["src.ocr.prepare_models"])
    stages += [
        ["src.ocr.run_ocr", "--dataset", str(ROOT / "data/ocr_pairs/real")],
        ["src.ocr.run_ocr", "--dataset", str(ROOT / "data/ocr_pairs/synthetic")],
        ["src.ocr.summarize_pilot"],
    ]
    for stage in stages:
        print(f"Running {' '.join(stage)}", flush=True)
        result = subprocess.run([sys.executable, "-X", "utf8", "-u", "-m", *stage], cwd=ROOT)
        if result.returncode:
            print("Pilot stopped at the failed stage; no completed comparison is claimed.", flush=True)
            return result.returncode
    print("Both real and synthetic paired OCR evaluations completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
