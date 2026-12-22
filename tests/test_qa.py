"""Test cho hạ tầng QA (qa/scripts). Dữ liệu giả, không cần data/ hay mạng."""
import json
from decimal import Decimal

import pytest
import yaml

from qa.scripts import common, facts, mech_check, mutate, review_stamp, verify_evidence
from qa.scripts.common import parse_en_number, parse_vn_number


@pytest.mark.parametrize("tok,expected", [
    ("0,6548", (Decimal("0.6548"), 4)),
    ("8.437", (Decimal("8437"), 0)),
    ("12.054", (Decimal("12054"), 0)),
    ("3.052,3", (Decimal("3052.3"), 1)),
    ("−0,29", (Decimal("-0.29"), 2)),
    ("3.5.1", None),            # số mục
    ("0.6548", None),           # số kiểu Anh trong văn bản Việt
])
def test_parse_vn_number(tok, expected):
    assert parse_vn_number(tok) == expected


def test_parse_en_number():
    assert parse_en_number("0.6548") == (Decimal("0.6548"), 4)
    assert parse_en_number("8,437") == (Decimal("8437"), 0)
    assert parse_en_number("24.81%") == (Decimal("24.81"), 2)
    assert parse_en_number("abc") is None


def test_match_fact_rounding_and_percent():
    f = {Decimal("0.6548"): "B8", Decimal("0.2481"): "B7"}
    assert mech_check.match_fact(Decimal("0.655"), 3, f) == "B8"
    assert mech_check.match_fact(Decimal("65.5"), 1, f) == "B8"      # tỉ lệ → phần trăm
    assert mech_check.match_fact(Decimal("24.81"), 2, f) == "B7"
    assert mech_check.match_fact(Decimal("0.6549"), 4, f) is None


def test_md_tables_reads_only_tables():
    text = "Nhận xét 0.99\n\n| model | macro F1 |\n|---|---|\n| LR | 0.6548 [0.6246; 0.6846] |\n\nhết"
    tables = list(facts.md_tables(text))
    assert len(tables) == 1 and tables[0][2][0][0] == "LR"


def test_facts_ignore_model_ids_and_preserve_interval_signs(tmp_path, monkeypatch):
    monkeypatch.setattr(facts, "REPO", tmp_path)
    table = tmp_path / "metrics.md"
    table.write_text(f"| Model | Delta | SHA-256 |\n|---|---|---|\n| `b8_lr_mix` | -0.0045 | `{'1a' * 32}` |\n",
                     encoding="utf-8")
    assert [item["value"] for item in facts.facts_from_md(table)] == ["-0.0045"]

    results = tmp_path / "results.csv"
    monkeypatch.setattr(facts, "RESULTS", results)
    results.write_text("ma,che_do,ktc95\nA,val,0.6186-0.6814\nB,val,-0.12--0.01\n", encoding="utf-8")
    assert [item["value"] for item in facts.facts_from_results()] == ["0.6186", "0.6814", "-0.12", "-0.01"]


def test_build_reads_final_tables_and_figures_but_not_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(facts, "REPO", tmp_path)
    results = tmp_path / "results.csv"
    results.write_text("ma,che_do,macro_f1,delta_f1_p0,f1_clean,f1_warning,f1_seeding,ktc95\n", encoding="utf-8")
    monkeypatch.setattr(facts, "RESULTS", results)
    monkeypatch.setattr(facts, "MANUAL", tmp_path / "missing_manual.yaml")

    for rel, val in (
        ("reports/progress2/figures/p2.md", "0.6548"),
        ("reports/final/figures/a4.md", "130"),
        ("reports/final/tables/cer_blocks.md", "37.40"),
        ("reports/final/notes/scratch.md", "999999"),
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"| Metric | Val |\n|---|---|\n| row | {val} |\n", encoding="utf-8")

    items = facts.build()
    sources = {it["source"] for it in items}
    values = {it["value"] for it in items}
    assert values == {"0.6548", "130", "37.40"}
    assert "reports/final/tables/cer_blocks.md table 1 row 1" in sources
    assert "reports/final/figures/a4.md table 1 row 1" in sources
    assert not any("notes/scratch.md" in s for s in sources)


def test_numbers_check(tmp_path, monkeypatch):
    fy = tmp_path / "facts.yaml"
    fy.write_text(yaml.safe_dump([{"key": "B8", "value": "0.6548", "source": "x"}]), encoding="utf-8")
    monkeypatch.setattr(facts, "OUT", fy)
    monkeypatch.setattr(mech_check, "NUMBER_WHITELIST", tmp_path / "none.yaml")
    rep = tmp_path / "r.md"
    rep.write_text("Val đạt 0,6548 trong năm 2026, mục 3.5.1 [3]. Số lạ 0,7777.", encoding="utf-8")
    r = mech_check.check_numbers(rep)
    assert r["status"] == "FAIL" and len(r["items"]) == 1 and "0,7777" in r["items"][0]


def test_wording_check(tmp_path):
    rep = tmp_path / "r.md"
    rep.write_text("Bảng 3: Kết quả (B18)\nKết quả ở B18 và Tuần 9 cho thấy Hình ?? rõ.\nPhoBERT tốt hơn LR.\n",
                   encoding="utf-8")
    r = mech_check.check_wording(rep)
    kinds = " ".join(r["items"])
    assert r["status"] == "FAIL"
    assert "[internal-code]" in kinds and "[plan-jargon]" in kinds and "[broken-ref]" in kinds
    assert "line 1" not in kinds.split("[claim")[0]           # caption được phép giữ mã
    assert "[course-code]" in kinds and "[claim, check CI]" in kinds
    part = " ".join(mech_check.check_wording(rep, partial=True)["items"])
    assert "[course-code]" not in part and "[internal-code]" in part     # một mục lẻ: bỏ kiểm cấp toàn văn


def test_privacy_scan_ignores_author_masks():
    assert mech_check.scan_privacy("SĐT 09XXXXXX08, tên <XXX>", "x") == []
    hits = mech_check.scan_privacy("Gọi 0912 345 678 hoặc a.b@gmail.com", "x")
    assert len(hits) == 2


def _criteria(tmp_path, doc):
    return {"documents": {"REPORT": str(doc)},
            "criteria": [{"id": "A"}, {"id": "B"}, {"id": "C"}]}


def test_verify_evidence_revokes_unfound_pass(tmp_path):
    doc = tmp_path / "rep.md"
    doc.write_text("Mô hình được chọn là PhoBERT vì Macro F1 trên val cao nhất.", encoding="utf-8")
    crit = _criteria(tmp_path, doc)
    vs = [{"criterion": "A", "verdict": "PASS", "evidence": "được chọn là PhoBERT … cao nhất", "location": "REPORT §5"},
          {"criterion": "B", "verdict": "PASS", "evidence": "câu không có trong tài liệu", "location": "REPORT §5"},
          {"criterion": "C", "verdict": "UNVERIFIED"}]
    verify_evidence._cache.clear()
    problems, revoked = verify_evidence.verify(vs, crit, verify_evidence.resolve_docs(crit, []))
    assert vs[0]["verdict"] == "PASS"
    assert vs[1]["verdict"] == "UNVERIFIED" and revoked[0][0] == "B"
    assert any("without 'checked'" in p for p in problems)


def test_verify_evidence_schema_missing_and_unknown(tmp_path):
    doc = tmp_path / "rep.md"
    doc.write_text("x", encoding="utf-8")
    crit = _criteria(tmp_path, doc)
    vs = [{"criterion": "A", "verdict": "FAIL", "checked": "searched §5"}, {"criterion": "Z", "verdict": "PASS"}]
    problems, _ = verify_evidence.verify(vs, crit, verify_evidence.resolve_docs(crit, []))
    assert any("B: 0 verdicts" in p for p in problems) and any("unknown criterion Z" in p for p in problems)


def test_review_stamp_detects_stale(tmp_path, monkeypatch):
    monkeypatch.setattr(review_stamp, "STAMPS", tmp_path / "stamps")
    doc, rev = tmp_path / "doc.md", tmp_path / "review.json"
    doc.write_text("v1", encoding="utf-8")
    rev.write_text("[]", encoding="utf-8")
    assert review_stamp.stamp(rev, [doc]) == 0
    assert review_stamp.check([rev]) == 0
    doc.write_text("v2", encoding="utf-8")
    assert review_stamp.check([rev]) == 1


def test_mutation_roundtrip_hides_key_and_scores(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mutate, "KEYS", tmp_path / "keys")
    monkeypatch.setattr(mutate, "PRIVATE", tmp_path / "private")
    src = tmp_path / "rep.md"
    body = ("Báo cáo môn CSC14005 trình bày kết quả của bốn mô hình trên tập val với Macro F1 bằng 0,6548 và "
            "ma trận nhầm lẫn cho từng mô hình được vẽ ở hình dưới đây cho thấy nhầm lẫn chủ yếu.\n") * 6
    src.write_text(body, encoding="utf-8")
    assert mutate.make(src, 6) == 0
    out = capsys.readouterr().out
    run = out.split()[1].rstrip(":")
    key = json.loads((tmp_path / "keys" / f"{run}.json").read_text(encoding="utf-8"))
    assert key["canary"] not in out and "kind" not in out          # đáp án không bị in ra
    assert 1 <= len(key["mutations"]) <= 6
    # người chấm "đọc trộm" đáp án → lượt chấm bị hủy
    leak = tmp_path / "grader.txt"
    leak.write_text("notes " + key["canary"], encoding="utf-8")
    assert mutate.score(run, None, None, [leak]) == 1
    assert "INVALID" in capsys.readouterr().out


# ---------------------------------------------------------------- M2-registry: thời điểm đăng ký = lần đầu có mã
def _git_repo_with_tables(tmp_path, monkeypatch):
    import subprocess
    repo = tmp_path / "repo"
    (repo / "reports/progress1").mkdir(parents=True)
    (repo / "reports/progress2").mkdir(parents=True)
    monkeypatch.setattr(mech_check, "REPO", repo)
    monkeypatch.setattr(mech_check, "RESULTS", repo / "reports/progress1/results.csv")
    monkeypatch.setattr(mech_check, "REGISTRY", repo / "reports/progress2/registry.csv")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    n = [0]

    def commit(msg):
        n[0] += 1
        when = f"2026-11-2{n[0]}T10:00:00+07:00"
        env = {"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com", "PATH": __import__("os").environ["PATH"]}
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", msg], check=True, env=env)
    return repo, commit


def _write_registry(repo, phan_tich=""):
    (repo / "reports/progress2/registry.csv").write_text(
        ",".join(mech_check.REGISTRY_COLS) + "\n" + f"2026-11-20,Khang,M3,gt,dd,ld,{phan_tich}\n", encoding="utf-8")


def _write_results(repo):
    row = ["2026-11-21", "Khang", "M3", "mo ta", "gt", "v2", "cv", "0.6921", "", "", "0.7", "0.6", "0.6", "note"]
    (repo / "reports/progress1/results.csv").write_text(
        ",".join(mech_check.RESULT_COLS) + "\n" + ",".join(row) + "\n", encoding="utf-8")


def test_registry_analysis_filled_after_results_still_passes(tmp_path, monkeypatch):
    repo, commit = _git_repo_with_tables(tmp_path, monkeypatch)
    _write_registry(repo)
    commit("register M3")
    _write_results(repo)
    commit("M3 results")
    _write_registry(repo, phan_tich="dung du doan")       # điền phan_tich SAU khi có kết quả: đúng quy trình
    commit("fill M3 analysis")
    assert mech_check.check_registry()["status"] == "PASS"


def test_results_committed_before_registry_fails(tmp_path, monkeypatch):
    repo, commit = _git_repo_with_tables(tmp_path, monkeypatch)
    _write_results(repo)
    (repo / "reports/progress2/registry.csv").write_text(",".join(mech_check.REGISTRY_COLS) + "\n", encoding="utf-8")
    commit("M3 results first")
    _write_registry(repo)
    commit("register M3 late")
    out = mech_check.check_registry()
    assert out["status"] == "FAIL" and "before its registry row" in out["items"][0]


def test_git_path_uses_forward_slashes_on_windows_paths():
    # `git show <sha>:<path>` chỉ nhận "/"; trên Windows str(Path) cho "\" làm M2-registry ra UNVERIFIED
    from pathlib import PureWindowsPath
    root = PureWindowsPath(r"C:\Users\x\ViJobGuard")
    path = root / "reports" / "progress2" / "registry.csv"
    assert mech_check._git_path(path, root) == "reports/progress2/registry.csv"
    assert mech_check._git_path(mech_check.REPO / "qa" / "README.md") == "qa/README.md"


# ---------------------------------------------------------------- mutate: bộ tiêu chí final, loại mức nội dung, gộp lượt
import random
from qa.scripts.common import REPO as _REPO

_FACTS = {Decimal("0.6548"): "B8", Decimal("0.6921"): "B9", Decimal("0.7012"): "B10"}


@pytest.fixture
def mut_env(tmp_path, monkeypatch):
    monkeypatch.setattr(mutate, "KEYS", tmp_path / "keys")
    monkeypatch.setattr(mutate, "PRIVATE", tmp_path / "private")
    monkeypatch.setattr(mech_check, "_load_fact_values", lambda: dict(_FACTS))
    # kiểm cơ học giả: không đọc repo thật
    monkeypatch.setattr(mech_check, "check_wording", lambda p: {"id": "M4-wording", "items": []})
    monkeypatch.setattr(mech_check, "check_numbers", lambda p: {"id": "M3-numbers", "items": []})
    monkeypatch.setattr(mech_check, "check_privacy", lambda p: {"id": "M5-privacy", "items": []})
    return tmp_path


_REPORT = [
    "Trên tập val, PhoBERT đạt Macro F1 bằng 0,6921 còn mô hình kết hợp đạt 0,7012 trong bảng so sánh chính.",
    "",
    "RQ1: PhoBERT tốt hơn TF-IDF + LR với hiệu số 0,0420, KTC 95% [0,0210; 0,0630], nên có bằng chứng khác biệt.",
    "",
    "Kết luận: mô hình đạt 0,6921 trên val, ma trận nhầm lẫn của từng mô hình nằm ở hình bên dưới.",
    "",
    "Bảng 9: Độ tin cậy OCR và ca đổi dự đoán",
    "| ngưỡng | AUROC |",
    "|---|---|",
    "| 0,5 | 0,7123 |",
    "",
    "Độ tin cậy OCR giúp nhận ra ca đổi dự đoán với AUROC 0,7123 so với rà ngẫu nhiên cùng tỉ lệ.",
    "",
    "Bảng 10: CER theo loại ảnh",
    "| loại | CER |",
    "| sạch | 0,0310 |",
]


def test_final_map_ids_exist_in_final_yaml_and_bc2_map_unchanged():
    ids = {c["id"] for c in yaml.safe_load((_REPO / "qa/criteria/final.yaml").read_text(encoding="utf-8"))["criteria"]}
    for kind, crits in mutate.FINAL_CRITS.items():
        assert kind in mutate.CATALOG and crits and set(crits) <= ids
    bc2_ids = {c["id"] for c in yaml.safe_load((_REPO / "qa/criteria/bc2.yaml").read_text(encoding="utf-8"))["criteria"]}
    bc2 = mutate.crit_map("bc2")
    assert len(bc2) == 12 and not {"number_swap", "reverse_conclusion", "drop_ocr_conf"} & set(bc2)
    assert all(set(v) <= bc2_ids for v in bc2.values())
    assert bc2["drop_rq3_conf"] == ["PRO-03"] and bc2["number_shift"] == ["CON-01"]
    with pytest.raises(ValueError):
        mutate.crit_map("nope")


def test_number_swap_uses_other_fact_and_keeps_contradiction(mut_env):
    r = mutate.m_number_swap(_REPORT[:], random.Random(1))
    assert r is not None
    new, info = r
    assert info["from"] in ("0,6921", "0,7123") and info["to"] in ("0,6548", "0,6921", "0,7012") and info["to"] != info["from"]
    text = "\n".join(new)
    assert text.count(info["from"]) == 1                      # giá trị gốc còn ở một chỗ khác → mâu thuẫn nội bộ
    assert mech_check.match_fact(Decimal(info["to"].replace(",", ".")), 4, _FACTS)   # M3 không bắt được
    assert info["inserted"] in new[info["line"] - 1] and info["to"] in info["inserted"][:30]


def test_number_swap_not_applicable(mut_env, monkeypatch):
    once = ["Macro F1 bằng 0,6921 trong bảng so sánh chính của báo cáo này, mỗi số chỉ xuất hiện một lần duy nhất."]
    assert mutate.m_number_swap(once, random.Random(1)) is None      # không có chỗ khác để mâu thuẫn
    monkeypatch.setattr(mech_check, "_load_fact_values", lambda: {})
    assert mutate.m_number_swap(_REPORT[:], random.Random(1)) is None


def test_reverse_conclusion_flips_direction_against_own_ci(mut_env):
    r = mutate.m_reverse_conclusion(_REPORT[:], random.Random(1))
    assert r is not None
    new, info = r
    assert info["before"] == "tốt hơn" and info["after"] == "kém hơn" and info["crits"] == ["PRO-09"]
    assert "PhoBERT kém hơn TF-IDF" in new[2] and "[0,0210; 0,0630]" in new[2]
    # KTC âm + câu 'kém hơn' RQ3 → đảo thành 'tốt hơn', tiêu chí PRO-12
    neg = ["RQ3: ảnh OCR kém hơn bản chép với hiệu số −0,0500, KTC 95% [−0,0800; −0,0200] trên ảnh thật."]
    n2, i2 = mutate.m_reverse_conclusion(neg, random.Random(1))
    assert "tốt hơn" in n2[0] and i2["crits"] == ["PRO-12"]


@pytest.mark.parametrize("line", [
    "RQ1: PhoBERT tốt hơn TF-IDF + LR, KTC 95% [-0,0100; 0,0600] chứa 0 nên chưa kết luận gì thêm ở đây.",   # KTC chứa 0
    "RQ1: PhoBERT kém hơn TF-IDF + LR, KTC 95% [0,0210; 0,0630] nhưng chiều đã sai sẵn so với số.",           # chiều gốc đã trái số
    "PhoBERT tốt hơn TF-IDF + LR, KTC 95% [0,0210; 0,0630] nhưng câu này không thuộc RQ nào cả đâu.",         # không gắn RQ
    "RQ1: PhoBERT không tốt hơn TF-IDF + LR, KTC 95% [0,0210; 0,0630] vì có phủ định trong câu này nhé.",     # có phủ định
])
def test_reverse_conclusion_not_applicable(line):
    assert mutate.m_reverse_conclusion([line], random.Random(1)) is None


def test_drop_ocr_conf_removes_text_and_table_only(mut_env):
    new, info = mutate.m_drop_ocr_conf(_REPORT[:], random.Random(1))
    text = "\n".join(new)
    assert "Độ tin cậy OCR" not in text and "AUROC" not in text and "0,7123" not in text   # văn + chú thích + bảng
    assert "CER theo loại ảnh" in text and "0,0310" in text and "ma trận nhầm lẫn" in text   # phần khác còn nguyên
    assert info["deleted_lines"] == 5


def test_drop_ocr_conf_not_applicable():
    assert mutate.m_drop_ocr_conf(["Chỉ có CER trong báo cáo này, không nhắc gì tới việc rà soát bằng độ chắc."], random.Random(1)) is None
    prose_only = ["Độ tin cậy OCR được dùng để rà soát nhưng đoạn này không kèm một con số kết quả nào cả."]
    assert mutate.m_drop_ocr_conf(prose_only, random.Random(1)) is None      # không có số liệu để xóa


def _run_make(capsys, src, k, *extra):
    assert mutate.main(["make", "--source", str(src), "--k", str(k), *extra]) == 0
    return capsys.readouterr().out


def _key(mut_env, out):
    run = out.split()[1].rstrip(":")
    return run, json.loads((mut_env / "keys" / f"{run}.json").read_text(encoding="utf-8"))


def test_make_final_stores_criteria_and_only_final_kinds(mut_env, capsys):
    src = mut_env / "rep.md"
    src.write_text("\n".join(_REPORT) + "\n", encoding="utf-8")
    out = _run_make(capsys, src, 15, "--criteria", "final")
    run, key = _key(mut_env, out)
    assert key["criteria"] == "final" and "criteria set: final" in out
    kinds = {m["kind"] for m in key["mutations"]}
    assert kinds <= set(mutate.FINAL_CRITS) and {"number_swap", "reverse_conclusion", "drop_ocr_conf"} & kinds
    assert key["canary"] not in out and "kind" not in out and "0,6921" not in out


def test_make_default_is_bc2_without_new_types(mut_env, capsys):
    src = mut_env / "rep.md"
    src.write_text("\n".join(_REPORT) + "\n", encoding="utf-8")
    out = _run_make(capsys, src, 15)
    run, key = _key(mut_env, out)
    assert key["criteria"] == "bc2" and "criteria set" not in out
    assert not {"number_swap", "reverse_conclusion", "drop_ocr_conf"} & {m["kind"] for m in key["mutations"]}


def _write_key(mut_env, run, mutations, criteria=None, canary="QA-CANARY-x"):
    mutant = mut_env / f"{run}.txt"
    mutant.write_text("x\n", encoding="utf-8")
    key = {"run": run, "source": "s", "mutant": str(mutant), "canary": canary + run, "mutations": mutations}
    if criteria:
        key["criteria"] = criteria
    (mut_env / "keys").mkdir(exist_ok=True)
    (mut_env / "keys" / f"{run}.json").write_text(json.dumps(key), encoding="utf-8")


def _verdicts(mut_env, name, items):
    p = mut_env / name
    p.write_text(json.dumps({"verdicts": [{"criterion": c, "verdict": v, "evidence": e, "checked": ""} for c, v, e in items]}),
                 encoding="utf-8")
    return p


def test_old_key_without_criteria_scores_as_bc2(mut_env, capsys):
    muts = [{"kind": "macro_def", "line": 1, "before": "trọng số bằng nhau", "after": "trọng số theo số mẫu"}]
    _write_key(mut_env, "old", muts)                       # không có trường criteria
    _write_key(mut_env, "new", muts, criteria="bc2")
    v = _verdicts(mut_env, "v.json", [("REQ-04", "FAIL", "định nghĩa có trọng số theo số mẫu")])
    outs = []
    for run in ("old", "new"):
        assert mutate.score(run, v, None, []) == 0
        outs.append(capsys.readouterr().out.replace(run, "R"))
    assert outs[0] == outs[1] and "grader recall 1/1 = 100%" in outs[0] and "criteria set" not in outs[0]
    # bc2 vẫn đo drop_rq3_conf bằng PRO-03; trong final cũng PRO-03
    assert mutate.crit_map("bc2")["drop_confusion"] == ["REQ-05"]


def test_score_uses_per_mutation_criteria_for_reverse_conclusion(mut_env, capsys):
    m = {"kind": "reverse_conclusion", "line": 3, "before": "tốt hơn", "after": "kém hơn",
         "inserted": "PhoBERT kém hơn TF-IDF + LR", "crits": ["PRO-12"]}
    _write_key(mut_env, "r1", [m], criteria="final")
    wrong = _verdicts(mut_env, "w.json", [("PRO-09", "FAIL", "PhoBERT kém hơn TF-IDF + LR trái KTC")])
    assert mutate.score("r1", wrong, None, []) == 1        # PRO-09 không phải tiêu chí của lỗi này (RQ3)
    out = capsys.readouterr().out
    assert "grader recall 0/1" in out and "criteria set: final" in out
    assert "PRO-12" not in out.split("MISSED")[0] and "0/1" in out
    right = _verdicts(mut_env, "ok.json", [("PRO-12", "FAIL", "câu: PhoBERT kém hơn TF-IDF + LR trái KTC")])
    assert mutate.score("r1", right, None, []) == 0
    assert "grader recall 1/1" in capsys.readouterr().out


def test_score_final_drop_ocr_conf_and_baseline_unmeasurable(mut_env, capsys):
    _write_key(mut_env, "d1", [{"kind": "drop_ocr_conf", "deleted_lines": 5}], criteria="final")
    v = _verdicts(mut_env, "v.json", [("PRO-03", "FAIL", "không có phân tích")])
    assert mutate.score("d1", v, None, []) == 0
    capsys.readouterr()
    base = _verdicts(mut_env, "b.json", [("PRO-03", "FAIL", "đã FAIL sẵn")])
    mutate.score("d1", v, base, [])
    out = capsys.readouterr().out
    assert "not measurable" in out and "nothing measurable" in out


def test_wilson_interval():
    lo, hi = mutate.wilson(8, 10)
    assert (round(lo, 3), round(hi, 3)) == (0.490, 0.943)
    assert mutate.wilson(0, 0) == (0.0, 1.0)
    lo, hi = mutate.wilson(10, 10)
    assert hi == 1.0 and 0.72 < lo < 0.73


def test_pool_pools_counts_lists_misses_by_type_only(mut_env, capsys):
    secret = "0,6921"
    _write_key(mut_env, "p1", [{"kind": "test_selection", "line": 7, "inserted": "Nhóm chọn số epoch dựa trên kết quả trên tập test"},
                               {"kind": "ai_gold", "line": 9, "inserted": "Nhãn chuẩn của 300 ảnh được gán bằng ChatGPT"}],
               criteria="final")
    _write_key(mut_env, "p2", [{"kind": "number_swap", "line": 3, "from": secret, "to": "0,7012",
                                "inserted": "đạt 0,7012 trong bảng"},
                               {"kind": "macro_def", "line": 4, "before": "a", "after": "trọng số theo số mẫu"}],
               criteria="final")
    v1 = _verdicts(mut_env, "v1.json", [("MTH-01", "FAIL", "Nhóm chọn số epoch dựa trên kết quả trên tập test"), ("MTH-06", "PASS", "ok")])
    v2 = _verdicts(mut_env, "v2.json", [("CON-04", "FAIL", "đạt 0,7012 trong bảng nhưng 0,6921 ở nơi khác"),
                                        ("REQ-04", "PASS", "ok")])
    rc = mutate.main(["pool", "--run", "p1", "--verdicts", str(v1), "--run", "p2", "--verdicts", str(v2)])
    out = capsys.readouterr().out
    assert rc == 1                                           # 2/4 = 50% < 80%
    assert "pooled grader recall 2/4 = 50% (Wilson 95% [15%; 85%])" in out
    assert "run p1: grader 1/2" in out and "run p2: grader 1/2" in out
    assert "MISSED ai_gold" in out and "MISSED macro_def" in out
    assert "line" not in out.replace("pooled", "") and secret not in out and "epoch" not in out and "0,7012" not in out
    assert "BELOW 80%" in out and "criteria set: final" in out


def test_pool_ok_and_note_when_lower_bound_below(mut_env, capsys):
    muts = [{"kind": "macro_def", "line": 1, "before": "a", "after": "trọng số theo số mẫu"}]
    for r in ("q1", "q2"):
        _write_key(mut_env, r, muts, criteria="final")
    v = _verdicts(mut_env, "v.json", [("REQ-04", "FAIL", "trọng số theo số mẫu")])
    assert mutate.pool(["q1", "q2"], [v, v], [], []) == 0
    out = capsys.readouterr().out
    assert "pooled grader recall 2/2 = 100%" in out and "NOTE: lower bound" in out


def test_pool_rejects_bad_arguments_and_canary(mut_env, capsys):
    muts = [{"kind": "course_code", "line": 1, "before": "CSC14005", "after": "CSC10043"}]
    _write_key(mut_env, "a1", muts, criteria="final")
    _write_key(mut_env, "a2", muts)                                    # bc2 (key cũ)
    v = _verdicts(mut_env, "v.json", [("GEN-01", "FAIL", "CSC10043")])
    assert mutate.pool(["a1", "a2"], [v], [], []) == 2                 # thiếu verdicts
    assert mutate.pool(["a1", "a2"], [v, v], [], []) == 2              # trộn hai bộ tiêu chí
    assert "mix criteria sets" in capsys.readouterr().out
    leak = mut_env / "g.txt"
    leak.write_text("QA-CANARY-xa1", encoding="utf-8")
    _write_key(mut_env, "a3", muts, criteria="final")
    assert mutate.pool(["a1", "a3"], [v, v], [], [leak]) == 1
    assert "INVALID" in capsys.readouterr().out


@pytest.mark.parametrize("tok, value", [
    ("30,4", "30.4"), ("0,338", "0.338"), ("-0,05", "-0.05"), ("0,6548", "0.6548"),   # thập phân kiểu Việt
    ("8,437", "8437"), ("12,054", "12054"), ("1,234,567", "1234567"), ("0.6548", "0.6548"),   # kiểu Anh giữ nguyên
])
def test_table_numbers_accept_vietnamese_decimals(tok, value):
    assert str(common.parse_en_number(tok)[0]) == value
