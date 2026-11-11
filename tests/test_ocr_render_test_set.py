"""Checks for the #45 sampler on a self-created split; the frozen splits are never opened."""
import hashlib
import json

import pandas as pd
import pytest

from src.data.split import COLUMNS
from src.ocr.render import discover_fonts
from src.ocr.render_test_set import main, sample_posts, verify_references


@pytest.fixture()
def fake_splits(tmp_path):
    """A tiny test.csv with every frozen-split column plus its MD5SUMS."""
    rows = []
    for i in range(12):
        row = {column: "" for column in COLUMNS}
        row.update(recruitment_id=f"id{i:03}", split="test", label="FORBIDDEN_LABEL",
                   explanation="FORBIDDEN_EXPLANATION", text_orig="FORBIDDEN_ORIGINAL",
                   text="forbidden_p0", text_base=f"Tin {i}: Tuyển dụng nhân viên, không thu phí.\nLương {i+5} triệu.",
                   cluster_id=i, cluster_size=1, max_sim_train=0.1, fold=-1)
        rows.append(row)
    folder = tmp_path/"splits"
    folder.mkdir()
    pd.DataFrame(rows, columns=list(COLUMNS)).to_csv(folder/"test.csv", index=False, encoding="utf-8",
                                                    lineterminator="\n")
    digest = hashlib.md5((folder/"test.csv").read_bytes()).hexdigest()
    (folder/"MD5SUMS").write_text(f"{digest}  test.csv\n")
    return folder


def test_sample_is_seeded_and_keeps_only_id_and_text_base(fake_splits):
    first = sample_posts(5, 42, fake_splits)
    assert first == sample_posts(5, 42, fake_splits)
    assert first != sample_posts(5, 7, fake_splits)
    assert len({ident for ident, _ in first}) == 5
    assert all(len(item) == 2 and text.startswith("Tin ") for item in first for text in item[1:])
    with pytest.raises(ValueError, match="count"):
        sample_posts(13, 42, fake_splits)


def test_changed_split_file_is_rejected(fake_splits):
    with (fake_splits/"test.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        sample_posts(5, 42, fake_splits)


def test_every_post_gets_a_clean_and_a_noisy_image_with_the_displayed_text(fake_splits, tmp_path):
    output = tmp_path/"rendered"
    assert main(["--output", str(output), "--count", "6", "--splits-dir", str(fake_splits)]) == 0
    manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    by_post = {}
    for row in manifest:
        by_post.setdefault(row["source_group_id"], set()).add(row["quality"])
    assert len(by_post) == 6 and all(kinds == {"clean", "noisy"} for kinds in by_post.values())
    written = "".join(path.read_text(encoding="utf-8") for path in output.rglob("*") if path.suffix in {".txt", ".json", ".csv"})
    assert "FORBIDDEN" not in written and "forbidden_p0" not in written
    provenance = json.loads((output/"provenance.json").read_text(encoding="utf-8"))
    assert provenance["input_columns_read"] == ["recruitment_id", "text_base"]
    assert provenance["source_info"]["split"] == "test" and provenance["source_info"]["sample_seed"] == 42
    check = json.loads((output/"reference_check.json").read_text(encoding="utf-8"))
    assert check == dict(posts=6, pages=len(manifest)//2, images=len(manifest),
                         posts_with_full_text_displayed=6, mismatched_posts=[])


def test_reference_check_reports_a_post_whose_text_was_not_fully_displayed(fake_splits, tmp_path):
    items = sample_posts(3, 42, fake_splits)
    output = tmp_path/"rendered"
    from src.ocr.render import render_dataset
    render_dataset(items, output, discover_fonts(), seed=42)
    changed = [(items[0][0], items[0][1] + " thêm chữ"), *items[1:]]
    report = verify_references(changed, output)
    assert report["mismatched_posts"] == [items[0][0]] and report["posts_with_full_text_displayed"] == 2
