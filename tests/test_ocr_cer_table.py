"""B7 table builder on self-created OCR output rows."""
import csv
import json

import pytest

from src.ocr.cer_table import (angle_table, cer_by_image_type, difference_ci, load_references, load_runs, main,
                                order_free_error, resolve_dataset)


def row(image_id, kind, chars, edits, bare, pipeline="vietocr:vgg_transformer"):
    return dict(image_id=image_id, pipeline=pipeline, image_type=kind, reference_chars=str(chars),
                edits=str(edits), cer=str(edits / chars), edits_no_diacritics=str(bare))


ROWS = [row("a", "synthetic_clean", 100, 2, 1), row("b", "synthetic_clean", 300, 30, 9),
        row("a_n", "synthetic_noisy", 100, 10, 5), row("r1", "real", 50, 10, 10),
        dict(image_id="r2", pipeline="vietocr:vgg_transformer", image_type="real", reference_chars="")]


def test_mean_and_median_are_per_image_while_corpus_cer_pools_characters():
    table = cer_by_image_type(ROWS)
    assert list(table.index) == ["synthetic_clean", "synthetic_noisy", "real"]
    clean = table.loc["synthetic_clean"]
    assert clean["images"] == 2 and clean["reference chars"] == 400
    assert clean["mean CER %"] == 6.0 and clean["median CER %"] == 6.0
    assert clean["corpus CER %"] == 8.0 and clean["corpus CER without diacritics %"] == 2.5
    assert table.loc["real", "images"] == 1          # the image without a transcript is not scored


def write_references(folder, rows):
    """Văn bản chuẩn tự tạo có đúng số ký tự đã chấm (reference_chars) của từng dòng."""
    folder.mkdir(parents=True, exist_ok=True)
    for r in rows:
        if r.get("reference_chars"):
            (folder/f"{r['image_id']}.txt").write_text("x" * int(r["reference_chars"]), encoding="utf-8")
    return folder


def write_run(folder, rows, status="completed", dataset=None, **extra):
    folder.mkdir()
    dataset = write_references(folder.parent/f"{folder.name}_refs", rows) if dataset is None else dataset
    (folder/"run_status.json").write_text(json.dumps(dict(
        status=status, image_count=len({r["image_id"] for r in rows}), config=dict(dataset=str(dataset)),
        versions=dict(paddleocr="3.7.0", vietocr="0.3.13"), **extra)), encoding="utf-8")
    fields = list(dict.fromkeys([*(key for r in rows for key in r), "text"]))   # run_ocr luôn ghi cột text
    with (folder/"ocr_outputs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def test_command_merges_completed_runs_and_refuses_unfinished_ones(tmp_path):
    write_run(tmp_path/"synthetic", ROWS[:3])
    write_run(tmp_path/"real", ROWS[3:])
    figures = tmp_path/"figures"
    assert main([str(tmp_path/"synthetic"), str(tmp_path/"real"), "--figures-dir", str(figures)]) == 0
    report = (figures/"B7_cer.md").read_text(encoding="utf-8")
    assert "| synthetic_noisy | vietocr:vgg_transformer | 1 | 100 | 10.0 | 10.0 | 10.0 | 5.0 |" in report
    assert "1 without reference text" in report and "cận dưới" in report
    write_run(tmp_path/"running", ROWS[:1], status="running")
    with pytest.raises(RuntimeError, match="not completed"):
        main([str(tmp_path/"running"), "--figures-dir", str(figures)])


def test_order_free_error_ignores_line_order_but_counts_misread_characters():
    reference = "Cột trái: lương 8 triệu\nCột phải: không thu phí"
    swapped = "Cột phải: không thu phí\nCột trái: lương 8 triệu"
    assert order_free_error(reference, swapped) == 0.0
    misread = swapped.replace("8", "3")
    chars = len(reference.replace(" ", "").replace("\n", ""))
    assert order_free_error(reference, misread) == pytest.approx(1 / chars)
    assert order_free_error(reference, "") == 1.0


def test_references_come_from_the_manifest_or_from_text_files_next_to_images(tmp_path):
    rendered = tmp_path/"rendered"
    (rendered/"ground_truth").mkdir(parents=True)
    (rendered/"ground_truth"/"p1.txt").write_text("Tuyển dụng", encoding="utf-8")
    (rendered/"manifest.json").write_text(json.dumps([dict(
        image_id="p1_noisy", ground_truth_path="ground_truth/p1.txt", noise=dict(angle=-2.7),
        source_group_id="post1")]), encoding="utf-8")
    refs, angles, groups = load_references(dict(config=dict(dataset=str(rendered))))
    assert refs == {"p1_noisy": "Tuyển dụng"} and angles == {"p1_noisy": 2.7} and groups == {"p1_noisy": "post1"}
    plain = tmp_path/"plain"
    plain.mkdir()
    (plain/"real_001.png").write_bytes(b"x")
    (plain/"real_001.txt").write_text("Lương 8 triệu", encoding="utf-8")
    assert load_references(dict(config=dict(dataset=str(plain)))) == ({"real_001": "Lương 8 triệu"}, {}, {})


def test_dataset_recorded_on_another_machine_is_found_under_the_local_data_root(tmp_path):
    local = tmp_path/"repo"/"data"/"ocr_pairs"
    (local/"real"/"originals").mkdir(parents=True)
    (local/"real"/"originals"/"real_001.txt").write_text("Lương 8 triệu", encoding="utf-8")
    recorded = "/home/someone/ViJobGuard/data/ocr_pairs/real/originals"
    assert resolve_dataset(recorded, local) == local/"real"/"originals"
    refs, _, _ = load_references(dict(config=dict(dataset=recorded)), local)
    assert refs == {"real_001": "Lương 8 triệu"}


def test_missing_reference_data_stops_with_a_clear_error_instead_of_a_different_table(tmp_path):
    with pytest.raises(FileNotFoundError, match="--data-root"):
        load_references(dict(config=dict(dataset="/home/someone/data/ocr_pairs/real/originals")), tmp_path)
    with pytest.raises(ValueError, match="config.dataset"):
        load_references(dict(config={}), tmp_path)
    write_run(tmp_path/"run", ROWS[3:], dataset=tmp_path/"missing")
    with pytest.raises(FileNotFoundError, match="reference"):
        main([str(tmp_path/"run"), "--figures-dir", str(tmp_path/"figures"), "--data-root", str(tmp_path)])
    assert not (tmp_path/"figures"/"B7_cer.md").exists()


def test_reference_text_or_manifest_that_differs_from_the_run_is_rejected(tmp_path):
    refs = write_references(tmp_path/"refs", ROWS[3:])
    (refs/"r1.txt").write_text("x" * 49, encoding="utf-8")          # 49 ký tự, lượt chạy đã chấm 50
    write_run(tmp_path/"edited", ROWS[3:], dataset=refs)
    with pytest.raises(ValueError, match="r1"):
        load_runs([tmp_path/"edited"], tmp_path)
    rendered = write_references(tmp_path/"rendered", ROWS[:1])
    (rendered/"manifest.json").write_text(json.dumps([dict(image_id="a", ground_truth_path="a.txt")]),
                                          encoding="utf-8")
    write_run(tmp_path/"rerendered", ROWS[:1], dataset=rendered, manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="manifest"):
        load_runs([tmp_path/"rerendered"], tmp_path)


def test_noisy_pages_are_grouped_by_absolute_rotation_angle():
    rows = [row("n1", "synthetic_noisy", 100, 5, 5), row("n2", "synthetic_noisy", 100, 15, 15),
            row("n3", "synthetic_noisy", 200, 120, 110), row("c1", "synthetic_clean", 100, 1, 1)]
    table = angle_table(rows, {"n1": 1.2, "n2": 1.4, "n3": 2.9, "c1": 0.0})
    assert list(table.index) == ["1.0–1.5°", "2.5–3.0°"]
    assert table.loc["1.0–1.5°", "pages"] == 2 and table.loc["1.0–1.5°", "corpus CER %"] == 10.0
    assert table.loc["2.5–3.0°", "pages with CER > 30%"] == 1
    assert "|" not in table.index.name      # a pipe would break the Markdown table


def test_difference_ci_resamples_shared_posts_together_and_other_sets_independently():
    rows = [row(f"p{i}_{q}", f"synthetic_{q}", 100, e, e) for i in range(20)
            for q, e in (("clean", 5), ("noisy", 15 if i % 2 else 5))]
    rows += [row(f"r{i}", "real", 100, 30, 30) for i in range(10)]
    groups = {f"p{i}_{q}": f"post{i}" for i in range(20) for q in ("clean", "noisy")}
    diff, low, high, paired = difference_ci(rows, "synthetic_clean", "synthetic_noisy", groups, seed=42)
    assert paired and diff == pytest.approx(0.05) and 0 < low < 0.05 < high
    assert difference_ci(rows, "synthetic_clean", "synthetic_noisy", groups, seed=42) == (diff, low, high, paired)
    diff, low, high, paired = difference_ci(rows, "synthetic_clean", "real", groups, seed=42)
    assert not paired and diff == pytest.approx(0.25) and low == pytest.approx(0.25) and high == pytest.approx(0.25)


def test_missing_separate_references_raises_file_not_found_with_data_root_hint(tmp_path):
    data_root = tmp_path / "ocr_pairs"
    dataset = data_root / "real" / "originals"
    dataset.mkdir(parents=True)
    (dataset / "real_001.png").write_bytes(b"img")
    status = dict(config=dict(dataset="/other/ocr_pairs/real/originals",
                              references="/other/ocr_pairs/missing_merged/originals"))
    with pytest.raises(FileNotFoundError, match="--data-root"):
        load_references(status, data_root)


def test_cer_table_checks_reference_sha256_and_reference_provenance(tmp_path):
    import hashlib
    from src.ocr.reference_preflight import inventory

    data_root = tmp_path / "ocr_pairs"
    dataset = data_root / "real" / "originals"
    refs = data_root / "real_300_merged" / "originals"
    dataset.mkdir(parents=True)
    refs.mkdir(parents=True)
    (dataset / "real_001.webp").write_bytes(b"img1")
    (dataset / "real_002.png").write_bytes(b"img2")
    (refs / "real_001.txt").write_bytes(b"A   B\r\n")
    (refs / "real_002.txt").write_bytes(b"C   D\r\n")

    inv = inventory(dataset, refs, 2)
    provenance = refs.parent / "REFERENCE_PROVENANCE.json"
    provenance.write_text(json.dumps({"inventory": inv}), encoding="utf-8")

    r1 = {**row("real_001", "real", 3, 0, 0), "text": "A B",
          "image_sha256": inv[0]["image_sha256"], "reference_sha256": inv[0]["reference_sha256"]}
    r2 = {**row("real_002", "real", 3, 0, 0), "text": "C D",
          "image_sha256": inv[1]["image_sha256"], "reference_sha256": inv[1]["reference_sha256"]}

    def make_run(name, run_rows):
        run = tmp_path / name
        write_run(run, run_rows, dataset=dataset)
        status_path = run / "run_status.json"
        st = json.loads(status_path.read_bytes())
        st["config"].update(dataset="/old/ocr_pairs/real/originals",
                            references="/old/ocr_pairs/real_300_merged/originals")
        status_path.write_text(json.dumps(st), encoding="utf-8")
        return run

    # Complete approved run succeeds with --reference-provenance
    full_run = make_run("full_run", [r1, r2])
    figures = tmp_path / "figures_ok"
    assert main([str(full_run), "--data-root", str(data_root), "--figures-dir", str(figures),
                 "--reference-provenance", str(provenance)]) == 0
    assert (figures / "B7_cer.md").is_file()

    # Partial real run (missing real_002) rejected by --reference-provenance
    partial_run = make_run("partial_run", [r1])
    with pytest.raises(ValueError, match="Approved real inventory incomplete"):
        main([str(partial_run), "--data-root", str(data_root), "--figures-dir", str(tmp_path / "fig_partial"),
              "--reference-provenance", str(provenance)])

    # Unapproved matching on-disk transcript (same length) passes legacy check but rejected by --reference-provenance
    alt_refs = data_root / "alt_refs" / "originals"
    alt_refs.mkdir(parents=True)
    (alt_refs / "real_001.txt").write_bytes(b"B   A\r\n")
    (alt_refs / "real_002.txt").write_bytes(b"C   D\r\n")
    r1_unapproved = {**r1, "reference_sha256": hashlib.sha256(b"B   A\r\n").hexdigest()}
    unapproved_run = tmp_path / "unapproved_run"
    write_run(unapproved_run, [r1_unapproved, r2], dataset=dataset)
    st_path = unapproved_run / "run_status.json"
    st = json.loads(st_path.read_bytes())
    st["config"].update(dataset="/old/ocr_pairs/real/originals",
                        references="/old/ocr_pairs/alt_refs/originals")
    st_path.write_text(json.dumps(st), encoding="utf-8")
    assert main([str(unapproved_run), "--data-root", str(data_root), "--figures-dir", str(tmp_path / "fig_legacy")]) == 0
    with pytest.raises(ValueError, match="run reference_sha256 does not match"):
        main([str(unapproved_run), "--data-root", str(data_root), "--figures-dir", str(tmp_path / "fig_unapproved"),
              "--reference-provenance", str(provenance)])

    # On-disk stale same-length transcript caught by check_references() even without --reference-provenance
    (refs / "real_001.txt").write_bytes(b"B   A\r\n")
    with pytest.raises(ValueError, match="on-disk reference bytes differ from recorded reference_sha256"):
        main([str(full_run), "--data-root", str(data_root), "--figures-dir", str(tmp_path / "fig_stale")])


def test_bc2_notes_profile_and_registration_commit(tmp_path):
    write_run(tmp_path / "synthetic", ROWS[:3])
    write_run(tmp_path / "real", ROWS[3:4])
    figures = tmp_path / "figures"
    assert main([str(tmp_path / "synthetic"), str(tmp_path / "real"),
                 "--figures-dir", str(figures),
                 "--registration-commit", "33efd46",
                 "--notes-profile", "bc2"]) == 0
    report = (figures / "B7_cer.md").read_text(encoding="utf-8")
    assert "Registration commit: `33efd46` (`B7-300`)." in report
    assert "Image types per run:" in report
    assert "- `synthetic`: `synthetic_clean` (2), `synthetic_noisy` (1)" in report
    assert "- `real`: `real` (1)" in report
    assert "cận dưới" in report and "## Ví dụ lỗi tiêu biểu" in report


def test_real_source_and_block_tables_are_computed_from_data(tmp_path, monkeypatch):
    from src.ocr.cer_table import real_block_table, real_source_table, reference_diagnostics_table

    refs = {
        "real_001": "Cột trái lương 10 triệu ₫ – Cột phải tuyển gấp [?]",
        "real_002": "Trang web tuyển nhân viên văn phòng",
        "real_031": "Bài đăng Facebook một cột tuyển nhân viên",
        "real_032": "Nhóm Facebook tuyển cộng tác viên",
        "synth_001": "Tiêu đề | Lương 8 triệu",
    }
    norm_lens = {k: len(k_norm) for k, k_norm in (
        (ident, __import__("src.ocr.cer", fromlist=["normalize_for_cer"]).normalize_for_cer(txt))
        for ident, txt in refs.items()
    )}
    # real_001: swapped columns -> high CER (50%), 0% order-free error
    r1 = {**row("real_001", "real", norm_lens["real_001"], norm_lens["real_001"] // 2, norm_lens["real_001"] // 2 - 1),
          "text": "Cột phải tuyển gấp [?] – Cột trái lương 10 triệu ₫"}
    # real_002: exact match -> 0% CER, 0% order-free error
    r2 = {**row("real_002", "real", norm_lens["real_002"], 0, 0), "text": refs["real_002"]}
    # real_031: 4 edits -> small CER, non-zero order-free
    r31 = {**row("real_031", "real", norm_lens["real_031"], 4, 3),
           "text": refs["real_031"][:-4] + "zzzz"}
    # real_032: exact match -> 0% CER
    r32 = {**row("real_032", "real", norm_lens["real_032"], 0, 0), "text": refs["real_032"]}
    s1 = {**row("synth_001", "synthetic_clean", norm_lens["synth_001"], 1, 1), "text": "Tiêu đề / Lương 8 triệu"}

    source_types = {
        "real_001": "recruitment_website",
        "real_002": "recruitment_website",
        "real_031": "public_facebook_recruitment_page",
        "real_032": "public_facebook_recruitment_group",
    }
    rows = [s1, r1, r2, r31, r32]

    by_src = real_source_table(rows, refs, source_types)
    assert list(by_src.index) == [
        "recruitment_website",
        "public_facebook_recruitment_page",
        "public_facebook_recruitment_group",
        "facebook (all)",
    ]
    web = by_src.loc["recruitment_website"]
    assert web["images"] == 2
    assert web["images with CER > 40%"] == 1
    assert web["order-free char error %"] == 0.0
    expected_web_corpus = round((norm_lens["real_001"] // 2) / (norm_lens["real_001"] + norm_lens["real_002"]) * 100, 2)
    assert web["corpus CER %"] == expected_web_corpus

    fb_all = by_src.loc["facebook (all)"]
    assert fb_all["images"] == 2
    assert fb_all["images with CER > 40%"] == 0
    expected_fb_corpus = round(4 / (norm_lens["real_031"] + norm_lens["real_032"]) * 100, 2)
    assert fb_all["corpus CER %"] == expected_fb_corpus

    by_blk = real_block_table(rows, refs, source_types)
    assert list(by_blk.index) == ["real_001–030", "real_031–300"]
    assert by_blk.loc["real_001–030", "images"] == 2
    assert by_blk.loc["real_001–030", "website images"] == 2
    assert by_blk.loc["real_031–300", "images"] == 2
    assert by_blk.loc["real_031–300", "website images"] == 0

    diag = reference_diagnostics_table(rows, refs)
    total_real_chars = sum(norm_lens[i] for i in ("real_001", "real_002", "real_031", "real_032"))
    assert diag.loc["illegible marker [?] in transcripts", "occurrences"] == 1
    assert diag.loc["illegible marker [?] in transcripts", "item chars"] == 3
    assert diag.loc["illegible marker [?] in transcripts", "total scored chars"] == total_real_chars
    assert diag.isna().loc["illegible marker [?] in transcripts", "CER gap (points)"]

    assert diag.isna().loc["diacritic error contribution", "item chars"]
    assert diag.loc["diacritic error contribution", "total scored chars"] == total_real_chars
    assert not diag.isna().loc["diacritic error contribution", "CER gap (points)"]

    assert diag.loc["out-of-vocabulary currency sign ₫", "occurrences"] == 1
    assert diag.loc["out-of-vocabulary currency sign ₫", "item chars"] == 1
    assert diag.loc["out-of-vocabulary currency sign ₫", "total scored chars"] == total_real_chars
    assert diag.isna().loc["out-of-vocabulary currency sign ₫", "CER gap (points)"]

    assert diag.loc["en-dash before normalization", "occurrences"] == 1
    assert diag.loc["en-dash before normalization", "item chars"] == 1
    assert diag.loc["en-dash before normalization", "total scored chars"] == total_real_chars
    assert diag.isna().loc["en-dash before normalization", "CER gap (points)"]

    assert diag.loc["pipe field separator in text_base", "occurrences"] == 1
    assert diag.loc["pipe field separator in text_base", "item chars"] == 1
    assert diag.loc["pipe field separator in text_base", "total scored chars"] == norm_lens["synth_001"]
    assert diag.isna().loc["pipe field separator in text_base", "CER gap (points)"]

    # End-to-end CLI check with real_meta.csv (including UTF-8 BOM) under --data-root
    data_root = tmp_path / "ocr_pairs"
    real_dir = data_root / "real" / "originals"
    real_dir.mkdir(parents=True)
    for ident in ("real_001", "real_002", "real_031", "real_032"):
        (real_dir / f"{ident}.png").write_bytes(b"img")
        (real_dir / f"{ident}.txt").write_text(refs[ident], encoding="utf-8")
    (data_root / "real" / "real_meta.csv").write_text(
        "\ufeffimage_id,source_type\n"
        + "".join(f"{k},{v}\n" for k, v in source_types.items()),
        encoding="utf-8",
    )
    synth_dir = data_root / "synth"
    synth_dir.mkdir(parents=True)
    (synth_dir / "synth_001.txt").write_text(refs["synth_001"], encoding="utf-8")
    write_run(tmp_path / "run_synth", [s1], dataset=synth_dir)
    write_run(tmp_path / "run_real", [r1, r2, r31, r32], dataset=real_dir)
    figures = tmp_path / "figures_bc2"
    assert main([
        str(tmp_path / "run_synth"),
        str(tmp_path / "run_real"),
        "--data-root", str(data_root),
        "--figures-dir", str(figures),
        "--registration-commit", "33efd46",
        "--notes-profile", "bc2",
    ]) == 0
    md = (figures / "B7_cer.md").read_text(encoding="utf-8")
    assert "Real images by source type (`real_meta.csv`):" in md
    assert "Real images by collection block:" in md
    assert "Reference and vocabulary diagnostics (" in md
    assert "| recruitment_website | 2 |" in md
    assert "nan" not in md and "<NA>" not in md
    assert "42,34%" not in md  # proves numbers come from data, not hardcoded constants

    import qa.scripts.facts as facts_mod
    monkeypatch.setattr(facts_mod, "REPO", tmp_path)
    extracted_keys = [item["key"] for item in facts_mod.facts_from_md(figures / "B7_cer.md")]
    cer_gap_keys = [k for k in extracted_keys if "CER gap" in k]
    assert len(cer_gap_keys) == 1
    assert "diacritic error contribution/CER gap (points)" in cer_gap_keys[0]
    item_char_keys = [k for k in extracted_keys if "item chars" in k]
    assert not any("diacritic error contribution" in k for k in item_char_keys)


def test_bc2_notes_reflect_ci_containing_zero_and_opposite_direction(tmp_path):
    # Case 1: 95% CI of B7-b contains 0 (both groups have identical distribution [5%, 25%])
    clean_rows = [row(f"c{i}", "synthetic_clean", 100, 5 if i % 2 == 0 else 25, 5) for i in range(10)]
    real_rows = [row(f"r{i}", "real", 100, 5 if i % 2 == 0 else 25, 5) for i in range(10)]
    write_run(tmp_path / "synth_tie", clean_rows)
    write_run(tmp_path / "real_tie", real_rows)
    fig_tie = tmp_path / "fig_tie"
    assert main([
        str(tmp_path / "synth_tie"),
        str(tmp_path / "real_tie"),
        "--figures-dir", str(fig_tie),
        "--registration-commit", "33efd46",
        "--notes-profile", "bc2",
    ]) == 0
    md_tie = (fig_tie / "B7_cer.md").read_text(encoding="utf-8")
    assert "khoảng tin cậy chứa 0, chưa đủ bằng chứng giả thuyết đúng" in md_tie
    assert "được xác nhận" not in md_tie
    assert "không chứa `0`" not in md_tie
    assert "không chứa 0" not in md_tie

    # Case 2: 95% CI of B7-b strictly below 0 (real has lower CER than synthetic_clean)
    clean_high = [row(f"ch{i}", "synthetic_clean", 100, 30, 28) for i in range(6)]
    real_low = [row(f"rl{i}", "real", 100, 2, 2) for i in range(6)]
    write_run(tmp_path / "synth_high", clean_high)
    write_run(tmp_path / "real_low", real_low)
    fig_rev = tmp_path / "fig_rev"
    assert main([
        str(tmp_path / "synth_high"),
        str(tmp_path / "real_low"),
        "--figures-dir", str(fig_rev),
        "--registration-commit", "33efd46",
        "--notes-profile", "bc2",
    ]) == 0
    md_rev = (fig_rev / "B7_cer.md").read_text(encoding="utf-8")
    assert "ngược chiều giả thuyết đăng ký trước" in md_rev
    assert "được xác nhận" not in md_rev
    assert "không chứa `0`" not in md_rev
    assert "không chứa 0" not in md_rev

    # Case 3: B7-b CI strictly > 0 (confirmed), while B7-a CI contains 0 (inconclusive);
    # B7-b sentence must NOT mention B7-a, and B7-a sentence must print the inconclusive branch.
    import re
    synth_mixed = (
        [row(f"sc{i}", "synthetic_clean", 100, 5 if i % 2 == 0 else 15, 5) for i in range(10)]
        + [row(f"sn{i}", "synthetic_noisy", 100, 15 if i % 2 == 0 else 5, 5) for i in range(10)]
    )
    real_high = [row(f"rh{i}", "real", 100, 45, 42) for i in range(10)]
    write_run(tmp_path / "synth_b7a_tie", synth_mixed)
    write_run(tmp_path / "real_b7b_pos", real_high)
    fig_split = tmp_path / "fig_split"
    assert main([
        str(tmp_path / "synth_b7a_tie"),
        str(tmp_path / "real_b7b_pos"),
        "--figures-dir", str(fig_split),
        "--registration-commit", "33efd46",
        "--notes-profile", "bc2",
    ]) == 0
    md_split = (fig_split / "B7_cer.md").read_text(encoding="utf-8")
    notes_section = md_split.split("## Nhận xét\n\n", 1)[1]
    second_bullet = notes_section.splitlines()[1].removeprefix("- ")
    sentences = re.split(r"(?<=\.)\s+", second_bullet)
    b7b_sentence = next(s for s in sentences if "B7-b" in s)
    b7a_sentence = next(s for s in sentences if "B7-a" in s)
    assert "được xác nhận" in b7b_sentence
    assert "không chứa `0`" in b7b_sentence
    assert "B7-a" not in b7b_sentence
    assert "ảnh dựng nhiễu" not in b7b_sentence
    assert "chưa đủ bằng chứng ảnh nhiễu khác ảnh sạch" in b7a_sentence
    assert "được xác nhận" not in b7a_sentence
    assert "không chứa `0`" not in b7a_sentence

    # Case 4: B7-a CI strictly < 0 (noisy lower CER than clean)
    synth_rev_a = (
        [row(f"sca{i}", "synthetic_clean", 100, 25, 22) for i in range(6)]
        + [row(f"sna{i}", "synthetic_noisy", 100, 3, 3) for i in range(6)]
    )
    write_run(tmp_path / "synth_b7a_neg", synth_rev_a)
    fig_neg_a = tmp_path / "fig_neg_a"
    assert main([
        str(tmp_path / "synth_b7a_neg"),
        str(tmp_path / "real_b7b_pos"),
        "--figures-dir", str(fig_neg_a),
        "--registration-commit", "33efd46",
        "--notes-profile", "bc2",
    ]) == 0
    md_neg_a = (fig_neg_a / "B7_cer.md").read_text(encoding="utf-8")
    assert "Ảnh dựng nhiễu có CER thấp hơn ảnh dựng sạch" in md_neg_a
    assert "cận trên nhỏ hơn 0" in md_neg_a
