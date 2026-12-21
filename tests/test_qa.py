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
