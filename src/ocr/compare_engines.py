"""Compare recognizers from completed run_ocr runs: CER, diacritic errors, output letters.

python -m src.ocr.compare_engines data/ocr_pairs/runs/<run> [<run> ...]
Prints Markdown tables. Runs with references get the CER table; every run gets
the table of accented letters each recognizer actually wrote.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from src.ocr.charset import VIETNAMESE_LETTERS

COUNTS = ("reference_chars", "edits", "edits_no_diacritics", "accented_reference_chars",
          "diacritic_lost", "diacritic_changed")


def summarize_metrics(rows) -> list:
    """One row per (image_type, pipeline). Corpus CER = total edits / total reference chars."""
    rows = [row for row in rows if row.get("reference_chars")]
    summary = []
    for kind in sorted({row["image_type"] for row in rows}):
        group = [row for row in rows if row["image_type"] == kind]
        best = {}
        for row in group:
            best[row["image_id"]] = min(best.get(row["image_id"], 9e9), float(row["cer"]))
        for pipeline in dict.fromkeys(row["pipeline"] for row in group):
            selected = [row for row in group if row["pipeline"] == pipeline]
            total = {key: sum(int(row[key]) for row in selected) for key in COUNTS}
            summary.append(dict(
                image_type=kind, pipeline=pipeline, images=len(selected), **total,
                corpus_cer=total["edits"] / total["reference_chars"],
                median_cer=median(float(row["cer"]) for row in selected),
                corpus_cer_no_diacritics=total["edits_no_diacritics"] / total["reference_chars"],
                lowest_cer_images=sum(float(row["cer"]) == best[row["image_id"]] for row in selected),
                recognition_s=sum(float(row["recognition_s"]) for row in selected)))
    return summary


def output_inventory(records, image_types) -> list:
    """Per (image_type, pipeline): how many and which accented letters were written."""
    texts = {}
    for record in records:
        key = (image_types[record["image_id"]], record["pipeline"])
        texts[key] = texts.get(key, "") + record["text"]
    return [dict(image_type=kind, pipeline=pipeline, output_chars=len(text),
                 accented_chars=sum(c in VIETNAMESE_LETTERS for c in text),
                 distinct_accented=len(set(text) & set(VIETNAMESE_LETTERS)))
            for (kind, pipeline), text in texts.items()]


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" if i < 2 else "---:" for i in range(len(header))) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    for run in args.runs:
        status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
        if status["status"] != "completed":
            raise RuntimeError(f"Run is not completed: {run.name} ({status['status']})")
        with (run / "ocr_outputs.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        records = json.loads((run / "predictions.json").read_text(encoding="utf-8"))
        print(f"\n## Run {run.name}: {status['config']['dataset']} ({status['image_count']} images)\n")
        summary = summarize_metrics(rows)
        if summary:
            print(table(
                ["Image type", "Pipeline", "Images", "Reference chars", "CER", "Median CER",
                 "CER without diacritics", "Accented reference chars", "Diacritic lost",
                 "Diacritic changed", "Lowest-CER images", "Recognition s"],
                [[r["image_type"], r["pipeline"], r["images"], r["reference_chars"],
                  f"{r['corpus_cer']:.2%}", f"{r['median_cer']:.2%}",
                  f"{r['corpus_cer_no_diacritics']:.2%}", r["accented_reference_chars"],
                  r["diacritic_lost"], r["diacritic_changed"], r["lowest_cer_images"],
                  f"{r['recognition_s']:.1f}"] for r in summary]))
            print()
        image_types = {row["image_id"]: row["image_type"] for row in rows}
        print(table(
            ["Image type", "Pipeline", "Output chars", "Accented letters written",
             "Distinct accented letters (of 134)"],
            [[r["image_type"], r["pipeline"], r["output_chars"], r["accented_chars"],
              r["distinct_accented"]] for r in output_inventory(records, image_types)]))


if __name__ == "__main__":
    main()
