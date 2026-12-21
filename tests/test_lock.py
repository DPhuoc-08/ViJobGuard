import ast
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.load import LABELS
from src.data.text import DEFAULT_ORDER, INPUT_FORMATS
from src.eval import lock
from src.eval.lock import LockError, run_test, sha256_file, verify

HEADER = ("ngay,nguoi,ma,mo_ta,gia_thuyet,phien_ban_du_lieu,che_do,macro_f1,ktc95,delta_f1_p0,"
          "f1_clean,f1_warning,f1_seeding,ghi_chu\n")
N = 120


def fake_test():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"recruitment_id": [str(9000 + i) for i in range(N)], "text": ["x"] * N,
                       "label": rng.choice(LABELS, N), "title_aspect": "positive", "fold": -1})
    for f in DEFAULT_ORDER:
        df[f] = f"{f}-value"
    df["body"] = ""
    return df


def good_predictor(weights, features, config):
    assert "label" not in features.columns and "title_aspect" not in features.columns   # không có nhãn
    p = np.full((len(features), 3), 0.1)
    p[:, 0] = 0.8
    return p


@pytest.fixture
def env(tmp_path, monkeypatch):
    weights = tmp_path / "w.bin"
    weights.write_bytes(b"frozen weights")
    manifest = tmp_path / "freeze_manifest.yaml"
    manifest.write_text(yaml.safe_dump({"models": [{
        "model_id": "m1", "commit": "abc1234", "sha256": hashlib.sha256(b"frozen weights").hexdigest(),
        "weights": "w.bin", "predictor": "src.models.fake:predict", "config": {"C": 1}}]}), encoding="utf-8")
    results = tmp_path / "results.csv"
    results.write_text(HEADER, encoding="utf-8")
    opened = []
    monkeypatch.setattr(lock, "load_data", lambda *a, **k: opened.append(a) or fake_test())
    kw = dict(preds_dir=tmp_path / "preds", manifest_path=manifest, results_path=results, marker_path=tmp_path / "test_lock.yaml", root=tmp_path,
              commit_ok=lambda c: True, predictor_of=lambda spec: good_predictor, n_boot=50)
    return dict(tmp=tmp_path, manifest=manifest, results=results, kw=kw, opened=opened, weights=weights)


def run(env, **over):
    return run_test("Hiệp", "G4", "Test không thấp hơn val quá 0,05", **{**env["kw"], **over})


def test_no_manifest_refuses_and_reads_nothing(env):
    env["manifest"].unlink()
    with pytest.raises(LockError, match="no freeze manifest"):
        run(env)
    assert env["opened"] == []
    assert env["results"].read_text(encoding="utf-8") == HEADER


@pytest.mark.parametrize("drop", ["model_id", "commit", "sha256", "config", "weights", "predictor"])
def test_manifest_missing_field_refuses(env, drop):
    man = yaml.safe_load(env["manifest"].read_text(encoding="utf-8"))
    del man["models"][0][drop]
    env["manifest"].write_text(yaml.safe_dump(man), encoding="utf-8")
    with pytest.raises(LockError, match=drop):
        run(env)
    assert env["opened"] == []


def test_hash_mismatch_refuses_before_reading_test(env):
    env["weights"].write_bytes(b"tampered weights")
    with pytest.raises(LockError, match="sha256"):
        run(env)
    assert env["opened"] == []
    assert not (env["tmp"] / "test_lock.yaml").exists()


def test_commit_not_in_history_refuses(env):
    with pytest.raises(LockError, match="commit"):
        run(env, commit_ok=lambda c: False)
    assert env["opened"] == []


def test_run_once_writes_rows_and_marker_then_second_run_refused(env):
    rows = run(env)
    assert len(rows) == 3 and rows[0]["che_do"] == "test" and rows[0]["ma"] == "G4"
    got = pd.read_csv(env["results"], dtype=str, keep_default_na=False)
    assert list(got["che_do"]) == ["test"] * 3 and got["ktc95"].iloc[0] and got["f1_warning"].iloc[0]
    marker = yaml.safe_load((env["tmp"] / "test_lock.yaml").read_text(encoding="utf-8"))
    assert marker["models"] == ["m1"] and marker["n_test"] == N
    n_open = len(env["opened"])
    with pytest.raises(LockError, match="already opened"):
        run(env)
    assert len(env["opened"]) == n_open                     # lần hai không đọc test nữa
    assert len(pd.read_csv(env["results"])) == 3


def test_nothing_readable_before_the_test_is_opened(env):
    marker = env["tmp"] / "test_lock.yaml"
    with pytest.raises(LockError, match="not been opened"):
        lock.read_test_labels(marker_path=marker)
    with pytest.raises(LockError, match="not been opened"):
        lock.read_test_preds("m1", preds_dir=env["tmp"] / "preds", marker_path=marker)
    assert env["opened"] == []                              # đường đọc sau G4 cũng không đụng test khi khóa còn đóng
    assert not (env["tmp"] / "preds").exists()


def test_after_the_run_labels_and_probabilities_stay_available_via_lock(env):
    run(env)
    marker = env["tmp"] / "test_lock.yaml"
    n_open = len(env["opened"])
    labels = lock.read_test_labels(marker_path=marker)
    probs = lock.read_test_preds("m1", preds_dir=env["tmp"] / "preds", marker_path=marker)
    assert list(labels.columns) == ["recruitment_id", "label"] and len(labels) == N
    assert list(probs.columns) == ["recruitment_id", "p_clean", "p_warning", "p_seeding"] and len(probs) == N
    assert set(probs["recruitment_id"]) == set(labels["recruitment_id"])
    assert np.allclose(probs[["p_clean", "p_warning", "p_seeding"]].sum(axis=1), 1, atol=1e-3)
    assert len(env["opened"]) == n_open + 1                  # đọc nhãn qua lock.py, không mở lần chạy thứ hai
    with pytest.raises(LockError, match="no test predictions"):
        lock.read_test_preds("nope", preds_dir=env["tmp"] / "preds", marker_path=marker)


def test_probability_files_carry_no_label_or_text(env):
    run(env)
    head = (env["tmp"] / "preds" / "m1" / "test.csv").read_text(encoding="utf-8").splitlines()[0]
    assert head == "recruitment_id,p_clean,p_warning,p_seeding"


def test_one_run_predicts_all_three_input_formats(env):
    seen = []
    def spy(weights, features, config):
        seen.append((features.attrs["input_format"], features["text"].iloc[0]))
        return good_predictor(weights, features, config)
    run(env, predictor_of=lambda spec: spy)
    assert [f for f, _ in seen] == list(INPUT_FORMATS)               # đúng một lần mỗi dạng, trong cùng lần mở khóa
    assert seen[0][1] == "x"                                          # structured giữ nguyên cột text của file split
    assert len({t for _, t in seen}) == 3                             # page và post thật sự khác nhau
    marker = env["tmp"] / "test_lock.yaml"
    for name, fmt in (("test.csv", "structured"), ("test_page.csv", "page"), ("test_post.csv", "post")):
        assert (env["tmp"] / "preds" / "m1" / name).exists()
        p = lock.read_test_preds("m1", fmt, preds_dir=env["tmp"] / "preds", marker_path=marker)
        assert list(p.columns) == ["recruitment_id", "p_clean", "p_warning", "p_seeding"] and len(p) == N
    rows = pd.read_csv(env["results"], dtype=str)
    assert len(rows) == 3 and (rows["che_do"] == "test").all()
    assert sum("input_format=" in m for m in rows["mo_ta"]) == 2
    with pytest.raises(ValueError, match="unknown input_format"):
        lock.read_test_preds("m1", "nope", preds_dir=env["tmp"] / "preds", marker_path=marker)


def test_failing_format_writes_nothing_and_keeps_lock_open(env):
    def flaky(weights, features, config):
        if features.attrs["input_format"] == "post":
            raise RuntimeError("model crashed on post")
        return good_predictor(weights, features, config)
    with pytest.raises(RuntimeError):
        run(env, predictor_of=lambda spec: flaky)
    assert not (env["tmp"] / "preds").exists() and not (env["tmp"] / "test_lock.yaml").exists()


def test_failing_predictor_writes_no_probability_file(env):
    def boom(weights, features, config):
        raise RuntimeError("model crashed")
    with pytest.raises(RuntimeError):
        run(env, predictor_of=lambda spec: boom)
    assert not (env["tmp"] / "preds").exists()


def test_evaluate_failure_writes_no_partial_results(env, monkeypatch):
    man = yaml.safe_load(env["manifest"].read_text(encoding="utf-8"))
    man["models"].append({**man["models"][0], "model_id": "m2"})
    env["manifest"].write_text(yaml.safe_dump(man), encoding="utf-8")
    real, calls = lock.evaluate, []
    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("evaluate crashed")
        return real(*a, **k)
    monkeypatch.setattr(lock, "evaluate", flaky)
    with pytest.raises(RuntimeError):
        run(env)
    assert env["results"].read_text(encoding="utf-8") == HEADER     # không có dòng ghi dở


def test_main_reminds_to_commit_the_lock_files(env, monkeypatch, capsys):
    monkeypatch.setattr(lock, "ROOT", env["tmp"])
    monkeypatch.setattr(lock, "MARKER_PATH", env["tmp"] / "test_lock.yaml")
    monkeypatch.setattr(lock, "RESULTS_CSV", env["results"])
    monkeypatch.setattr(lock, "run_test", lambda *a, **k: run(env))
    lock.main(["--nguoi", "H", "--ma", "G4", "--gia-thuyet", "h"])
    out = capsys.readouterr().out
    assert "NEXT: commit and push" in out and "test_lock.yaml" in out and "results.csv" in out and "preds/m1/test.csv" in out
    assert "preds/m1/test_page.csv" in out and "preds/m1/test_post.csv" in out


def test_second_run_refused_by_results_rows_alone(env):
    env["results"].write_text(HEADER + "2026-12-01,A,G4,m,h,v2,test,0.5,0.4-0.6,,0.5,0.5,0.5,\n", encoding="utf-8")
    with pytest.raises(LockError, match="already"):
        run(env)


def test_failing_predictor_keeps_lock_open(env):
    def boom(weights, features, config):
        raise RuntimeError("model crashed")
    with pytest.raises(RuntimeError):
        run(env, predictor_of=lambda spec: boom)
    assert not (env["tmp"] / "test_lock.yaml").exists()
    assert env["results"].read_text(encoding="utf-8") == HEADER
    assert len(run(env)) == 3                                # sau khi sửa lỗi vẫn chạy được


def test_bad_predictor_output_refused(env):
    with pytest.raises(LockError, match="shape"):
        run(env, predictor_of=lambda spec: (lambda w, f, c: np.ones((3, 3)) / 3))
    with pytest.raises(LockError, match="sum to 1"):
        run(env, predictor_of=lambda spec: (lambda w, f, c: np.full((N, 3), 0.9)))
    assert not (env["tmp"] / "test_lock.yaml").exists()


def test_requires_who_code_hypothesis(env):
    with pytest.raises(LockError, match="gia_thuyet"):
        run_test("Hiệp", "G4", " ", **env["kw"])


def test_verify_only_checks_and_opens_nothing(env):
    assert verify(env["manifest"], env["results"], env["tmp"] / "test_lock.yaml", env["tmp"], lambda c: True)
    assert env["opened"] == []


def test_duplicate_model_ids_and_bad_sha_refused(env):
    man = yaml.safe_load(env["manifest"].read_text(encoding="utf-8"))
    man["models"].append(dict(man["models"][0]))
    env["manifest"].write_text(yaml.safe_dump(man), encoding="utf-8")
    with pytest.raises(LockError, match="duplicate"):
        run(env)
    man["models"] = man["models"][:1]
    man["models"][0]["sha256"] = "abc"
    env["manifest"].write_text(yaml.safe_dump(man), encoding="utf-8")
    with pytest.raises(LockError, match="64"):
        run(env)


def test_append_result_rejects_test_rows_without_the_lock(tmp_path):
    from src.eval.evaluate import append_result
    p = tmp_path / "r.csv"
    p.write_text(HEADER, encoding="utf-8")
    with pytest.raises(ValueError, match="che_do"):
        append_result(path=p, nguoi="a", ma="x", mo_ta="m", phien_ban_du_lieu="v2", che_do="test", macro_f1="0.5",
                      ktc95="0.4-0.6", f1_clean="0.5", f1_warning="0.5", f1_seeding="0.5")


def test_example_manifest_is_valid_in_shape():
    ex = Path(lock.PROGRESS2 / "freeze_manifest.example.yaml")
    man = yaml.safe_load(ex.read_text(encoding="utf-8"))
    assert set(lock.MODEL_FIELDS) <= set(man["models"][0])


def test_real_manifest_lists_the_models_frozen_for_g4():
    """Sau G2 (#125, D19) manifest thật có đúng ba mô hình; predictor phải import được (không đọc test)."""
    man = lock.load_manifest()
    assert [m["model_id"] for m in man["models"]] == ["b8_lr", "svm", "phobert"]
    for m in man["models"]:
        module, func = m["predictor"].split(":")
        assert callable(getattr(__import__(module, fromlist=[func]), func))


def test_only_lock_py_reads_test_labels():
    """Không module nào khác trong src/ hay scripts/ được đọc tập test (kể cả qua vòng lặp hay load_all).

    Ngoại lệ đã ghi nhận (không dùng để chọn hay đánh giá mô hình):
    - Đọc tập test trực tiếp: `src/eval/lock.py` (khóa test chính thức), `src/data/load.py`, `src/data/split.py`,
      `src/eda/label_dist.py` (phân bố nhãn H8), `scripts/review/build_review_page.py` (rà tin gần trùng),
      `src/ocr/render_test_set.py` và `src/prep/segment.py` (chỉ đọc văn bản, không dùng nhãn).
    - Chuẩn bị dữ liệu thô qua `load_all()`: `src/data/{clean,dedup,load,review,split,text}.py`,
      `src/eda/text_noise.py`, `scripts/review/sample_blind.py`.
    """
    allowed_split_test = {
        "src/eval/lock.py",
        "src/data/load.py",
        "src/data/split.py",
        "src/eda/label_dist.py",
        "src/ocr/render_test_set.py",
        "src/prep/segment.py",
        "scripts/review/build_review_page.py",
    }
    allowed_load_all = {
        "src/data/clean.py",
        "src/data/dedup.py",
        "src/data/load.py",
        "src/data/review.py",
        "src/data/split.py",
        "src/data/text.py",
        "src/eda/text_noise.py",
        "scripts/review/sample_blind.py",
    }
    direct_pat = re.compile(r"""\b(?:load_data|load_split|load_v1)\(\s*['"]test['"]""")
    # Bắt cả các vòng lặp hoặc hàm gọi load_data(var) khi file có nhắc tới "test" hoặc SPLITS (bỏ qua chú thích)
    dynamic_pat = re.compile(r"""\b(?:load_data|load_split|load_v1)\(\s*(?!['"](?:train|val|removed)['"])[A-Za-z_]""")
    mentions_test = re.compile(r"""['"]test['"]|\bSPLITS\b""")
    bad = []
    for root in ("src", "scripts"):
        for p in sorted(Path(root).rglob("*.py")):
            rel = p.as_posix()
            raw = p.read_text(encoding="utf-8")
            code = "\n".join(line.split("#", 1)[0] for line in raw.splitlines())
            if rel not in allowed_split_test:
                if direct_pat.search(code) or (dynamic_pat.search(code) and mentions_test.search(code)):
                    bad.append(rel)
            if rel not in allowed_load_all:
                tree = ast.parse(raw, filename=rel)
                uses_load_all = any(
                    (isinstance(n, ast.Name) and n.id == "load_all")
                    or (isinstance(n, ast.Attribute) and n.attr == "load_all")
                    or (isinstance(n, ast.ImportFrom) and any(a.name == "load_all" for a in n.names))
                    for n in ast.walk(tree)
                )
                if uses_load_all:
                    bad.append(rel)
    assert bad == []


def test_sha256_file(tmp_path):
    f = tmp_path / "a"
    f.write_bytes(b"abc")
    assert sha256_file(f) == hashlib.sha256(b"abc").hexdigest()
