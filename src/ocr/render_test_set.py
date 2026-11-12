"""Render the OCR evaluation images of issue #45 from the frozen test split.

python -m src.ocr.render_test_set --output data/ocr_pairs/synthetic_test_v2
Takes 100 random posts of the current test split (read with load_data, so the
checksum is verified), seed 42, keeps only recruitment_id and text_base, and
renders every page as one clean and one noisy PNG with render.py. Labels are
never used. The reference text of an image is the text_base shown on that page.
These images are for final evaluation only: do not tune OCR settings on them.
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

from src.data.split import VERSION, file_md5, load_data, SPLITS_DIR
from src.ocr.render import discover_fallbacks, discover_fonts, render_dataset

COLUMNS = ["recruitment_id", "text_base"]


def sample_posts(count: int = 100, seed: int = 42, splits_dir: Path | None = None) -> list:
    """(recruitment_id, text_base) of `count` random test posts; no other column is kept."""
    frame = load_data("test", splits_dir=splits_dir)[COLUMNS]
    if not 0 < count <= len(frame):
        raise ValueError(f"count must be between 1 and {len(frame)}")
    sample = frame.sample(n=count, random_state=seed)
    return list(sample.itertuples(index=False, name=None))


def verify_references(items, output: Path) -> dict:
    """Compare each post with the page references written for it, ignoring whitespace.

    Rendering only re-wraps lines, so joining the references of all pages of a post must
    give back its NFC text_base. Returns counts and the IDs of posts where it does not.
    """
    output = Path(output)
    manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    pages = {}
    for row in manifest:
        if row["quality"] == "clean":
            reference = (output/row["ground_truth_path"]).read_text(encoding="utf-8")
            pages.setdefault(row["source_group_id"], {})[row["page_index"]] = reference
    mismatched = []
    for ident, text in items:
        shown = "".join(pages.get(str(ident), {}).get(i, "") for i in sorted(pages.get(str(ident), {})))
        if "".join(shown.split()) != "".join(unicodedata.normalize("NFC", text).split()):
            mismatched.append(str(ident))
    return dict(posts=len(items), pages=sum(len(p) for p in pages.values()), images=len(manifest),
                posts_with_full_text_displayed=len(items) - len(mismatched), mismatched_posts=mismatched)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits-dir", type=Path, help="Folder with test.csv and MD5SUMS; default: frozen v2")
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--fallback-font", action="append", type=Path, default=[],
                        help="Extra font for characters the main fonts lack, e.g. Noto Sans Math")
    args = parser.parse_args(argv)
    items = sample_posts(args.count, args.seed, args.splits_dir)
    fonts = discover_fonts(args.font_dir)
    fallbacks = list(dict.fromkeys([*discover_fallbacks(fonts, args.font_dir), *args.fallback_font]))
    splits_dir = args.splits_dir or SPLITS_DIR/VERSION
    source_info = dict(split="test", data_version=VERSION if args.splits_dir is None else "custom_splits_dir",
                       split_md5=file_md5(Path(splits_dir)/"test.csv"),
                       sample_count=args.count, sample_seed=args.seed)
    records = render_dataset(items, args.output, fonts, args.seed, args.height, None, fallbacks,
                             "frozen_test_split", source_info)
    report = verify_references(items, args.output)
    (args.output/"reference_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n",
                                                    encoding="utf-8")
    print(f"Rendered {len(items)} test posts into {len(records)} PNG files: {args.output}")
    print(f"Posts with full text displayed: {report['posts_with_full_text_displayed']}/{report['posts']}")
    return 0 if not report["mismatched_posts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
