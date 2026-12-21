"""Test #125: huấn luyện, dự đoán val, báo cáo B20 và script Kaggle của mô hình kết hợp.

Chạy trên CPU với tin giả và encoder RoBERTa 1 lớp (không tải PhoBERT, không đọc data/). Phần thuần chạy được khi không có torch.
"""
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from src.data.load import LABELS
from src.eval.preds import read_preds, write_preds
from src.features.build_matrix import GROUPS
from src.models import hybrid, hybrid_report as hr, hybrid_train as ht
from src.models import train_phobert as tp
from tests.test_build_matrix import fake_posts

RESULTS_HEADER = ("ngay,nguoi,ma,mo_ta,gia_thuyet,phien_ban_du_lieu,che_do,macro_f1,ktc95,delta_f1_p0,"
                  "f1_clean,f1_warning,f1_seeding,ghi_chu\n")


# ---------------------------------------------------------------- cấu hình

def test_config_is_the_phobert_choice_from_m3():
    cfg = ht.make_config()
    m3 = tp.load_config("configs/phobert_cv_lr3e5.json")
    for key in ("lr", "epochs", "batch_size", "max_len", "seed", "fp16", "single_gpu", "weight_decay", "warmup_ratio"):
        assert getattr(cfg, key) == getattr(m3, key), key
    assert (cfg.hidden, cfg.dropout, cfg.ma, cfg.log_results, cfg.debug_rows) == (256, 0.1, "M4", False, 0)


def test_variants_derive_groups_formats_and_ids():
    full = ht.fold_config(ht.DEFAULT_CONFIG, "full", 2)
    assert (full.model_id, full.groups, full.formats, full.fold) == ("hybrid_f2", GROUPS, ("structured",), 2)
    nm = ht.fold_config(ht.DEFAULT_CONFIG, "nomissing", 0)
    assert "missing" not in nm.groups and nm.formats == ("structured", "page", "post")
    assert nm.model_id == "hybrid_nomissing_f0" and nm.out_dir.endswith("hybrid_nomissing_f0")
    for variant, (_, groups, dropped) in ht.VARIANTS.items():
        assert set(groups) == set(GROUPS) - ({dropped} if dropped else set()), variant
    seed = ht.seed_config(ht.DEFAULT_CONFIG, 43)
    assert (seed.model_id, seed.seed, seed.groups) == ("hybrid_s43", 43, GROUPS)
    with pytest.raises(ValueError, match="variant"):
        ht.fold_config(ht.DEFAULT_CONFIG, "nope", 0)


def test_derived_keys_cannot_be_set_in_the_config_file(tmp_path):
    raw = json.loads(ht.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    path = tmp_path / "c.json"
    path.write_text(json.dumps({**raw, "groups": ["salary"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="derived"):
        ht.make_config(path)


# ---------------------------------------------------------------- luật kết luận

def _cv(positive):
    return {"folds": [], "mean": 0.01, "std": 0.01, "positive": positive}


def _val(low, high):
    return {"paired": {"delta": (low + high) / 2, "ci_low": low, "ci_high": high}}


@pytest.mark.parametrize("cv, val, text", [
    (_cv(4), _val(0.001, 0.05), "Đạt cả hai điều kiện"),
    (_cv(4), _val(-0.001, 0.05), "Không đạt đủ hai điều kiện"),
    (_cv(3), _val(0.001, 0.05), "Không đạt đủ hai điều kiện"),
    (_cv(5), None, "Chưa kết luận"),
    (_cv(3), None, "Điều kiện CV không đạt"),
    (None, None, "Chưa kết luận"),
])
def test_verdict_needs_both_cv_and_val(cv, val, text):
    assert hr.verdict(cv, val).startswith(text)


@pytest.mark.parametrize("control, credited", [(_cv(4), True), (_cv(3), False), (None, False)])
def test_gain_is_credited_to_the_features_only_with_the_control(control, credited):
    text = hr.verdict(_cv(5), _val(0.001, 0.05), control)
    assert text.startswith("Đạt cả hai điều kiện") and ("đặc trưng rủi ro bổ sung giá trị cho PhoBERT" in text) is credited
    failed = hr.verdict(_cv(3), _val(0.001, 0.05), control)           # đối chứng không cứu được luật M4 đã trượt
    assert failed.startswith("Không đạt") and failed == hr.verdict(_cv(3), _val(0.001, 0.05))


def test_fold_diff_counts_positive_folds_and_rejects_other_folds():
    base = pd.DataFrame({"macro_f1": [0.5] * 5, "n": [10] * 5})
    new = pd.DataFrame({"macro_f1": [0.6, 0.6, 0.5, 0.4, 0.55], "n": [10] * 5})
    d = hr.fold_diff(new, base)
    assert d["positive"] == 3 and d["mean"] == pytest.approx(0.03) and len(d["folds"]) == 5
    with pytest.raises(ValueError, match="same folds"):
        hr.fold_diff(new.assign(n=11), base)


def test_run_must_match_the_registered_config():
    cfg = ht.make_config(variant="full")
    run = {k: getattr(cfg, k) for k in hr.REGISTERED_KEYS} | {"groups": list(cfg.groups), "variant": "full"}
    hr.check_registered(run, "full", "x")
    with pytest.raises(ValueError, match="epochs"):
        hr.check_registered(run | {"epochs": 2}, "full", "x")
    with pytest.raises(ValueError, match="debug_rows"):
        hr.check_registered(run | {"debug_rows": 24}, "full", "x")
    with pytest.raises(ValueError, match="groups"):
        hr.check_registered(run, "nomissing", "x")
    with pytest.raises(ValueError, match="variant"):                  # cùng nhóm đặc trưng, nhầm thư mục
        hr.check_registered(run, "control", "x")


def test_rerun_config_differs_from_m3_only_in_outputs():
    m3, again = (tp.load_config(p) for p in (hr.M3_CONFIG, "configs/phobert_cv_lr3e5_rerun.json"))
    same = [k for k in hr.REGISTERED_KEYS if hasattr(m3, k)]
    assert len(same) >= 9 and [getattr(again, k) for k in same] == [getattr(m3, k) for k in same]
    assert again.model_id == hr.RERUN_ID and again.out_dir != m3.out_dir and tuple(again.formats) == ("structured",)


# ---------------------------------------------------------------- script Kaggle

def _kernel():
    spec = importlib.util.spec_from_file_location("rq2_kernel", "scripts/kaggle_rq2_kernel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kernel_runs_the_key_stages_first_and_survives_an_ablation_failure(tmp_path):
    k = _kernel()
    plan = k.stages(tmp_path, tmp_path)
    assert [n for n, _, _ in plan][:3] == ["cv_key", "final", "phobert_rerun"]
    assert set(k.KEY_VARIANTS + k.ABLATIONS) == set(ht.VARIANTS)

    def run_with(bad):
        return lambda cmd, cwd: type("R", (), {"returncode": int(bad in cmd)})()

    s = k.run_stages(plan, tmp_path, tmp_path, run_with("nosalary"))
    assert s["cv_nosalary"].startswith("failed") and [v for n, v in s.items() if n != "cv_nosalary"] == ["ok"] * 7
    s = k.run_stages(plan, tmp_path, tmp_path, run_with("control"))
    assert s["final"].startswith("skipped") and s["phobert_rerun"] == "ok"     # thiếu CV thì không đọc val
    assert json.loads((tmp_path / "status.json").read_text()) == s


def test_kernel_restores_the_previous_output(tmp_path):
    k, prev, out = _kernel(), tmp_path / "input" / "old" / "out", tmp_path / "out"
    out.mkdir()
    assert k.restore_previous(out, tmp_path / "input") is False
    (prev / "preds" / "hybrid_s42").mkdir(parents=True)
    (prev / "preds" / "hybrid_s42" / "val.csv").write_text("x")
    (prev / "status.json").write_text("{}")
    assert k.restore_previous(out, tmp_path / "input") and (out / "preds" / "hybrid_s42" / "val.csv").exists()


def _script():
    spec = importlib.util.spec_from_file_location("run_hybrid", "scripts/run_hybrid_kaggle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kaggle_script_commands_and_skip_markers(tmp_path):
    mod = _script()
    cmd = mod.build_command("fold", "/in/data", "/in/seg", variant="nomissing", fold=3)
    assert cmd[2:] == ["src.models.hybrid_train", "fold", "--variant", "nomissing", "--fold", "3",
                       "--splits-dir", "/in/data", "--segmented-dir", "/in/seg"]
    assert mod.build_command("predict-val", None, None, seeds=[42, 43, 44])[3:] == ["predict-val", "--seeds", "42", "43", "44"]
    assert not mod.fold_done("full", 0, tmp_path) and not mod.seed_done(42, tmp_path)
    d = tmp_path / "checkpoints" / "hybrid_s42"
    (d / "model").mkdir(parents=True)
    (d / "metrics.json").write_text("{}")
    assert not mod.seed_done(42, tmp_path)                           # metrics without weights is not enough
    (d / "model" / "model.safetensors").write_text("x")
    assert mod.seed_done(42, tmp_path)
    assert not mod.val_done((42, 43), tmp_path)
    (tmp_path / "preds" / "hybrid_s42").mkdir(parents=True)
    (tmp_path / "preds" / "hybrid_s42" / "val.csv").write_text("x")
    with pytest.raises(SystemExit, match="only once"):
        mod.val_done((42, 43), tmp_path)


def _stages(mod, monkeypatch, done_seeds=(), done_val=False):
    steps = []
    monkeypatch.setattr(mod, "run_step", lambda name, cmd, batch_size=None: steps.append((name, batch_size)))
    monkeypatch.setattr(mod, "fold_done", lambda v, k: k == 0)
    monkeypatch.setattr(mod, "seed_done", lambda s: s in done_seeds)
    monkeypatch.setattr(mod, "val_done", lambda seeds: done_val)
    return steps


def test_kaggle_stages_train_all_seeds_before_val(monkeypatch):
    mod = _script()
    steps = _stages(mod, monkeypatch, done_seeds=(42,))
    mod.main(["--stage", "all", "--skip-cache-check"])
    names = [n for n, _ in steps]
    assert names == [f"{v} fold {k}" for v in ("full", "nomissing") for k in (1, 2, 3, 4)] + ["seed 43", "seed 44", "predict-val"]
    assert all(b == 16 for _, b in steps[:-1]) and steps[-1][1] is None
    with pytest.raises(SystemExit):
        mod.main(["--stage", "final", "--seeds", "42", "--skip-cache-check"])      # val needs all registered seeds


def test_kaggle_never_reads_val_twice(monkeypatch):
    mod = _script()
    steps = _stages(mod, monkeypatch, done_seeds=(42, 43, 44), done_val=True)
    mod.main(["--stage", "final", "--skip-cache-check"])
    assert steps == []
    _stages(mod, monkeypatch, done_seeds=(42, 43), done_val=True)
    with pytest.raises(SystemExit, match="do not retrain"):
        mod.main(["--stage", "final", "--skip-cache-check"])


# ---------------------------------------------------------------- đầu-cuối trên CPU (cần torch)

def _posts(n: int, seed: int, prefix: str) -> pd.DataFrame:
    df = fake_posts(n, seed)
    df["recruitment_id"] = [f"{prefix}{i}" for i in range(n)]
    return df


def _proba(labels, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(len(LABELS)), size=len(labels))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Tin giả thay data/, encoder nhỏ thay PhoBERT, token giả thay VnCoreNLP + tokenizer, dự đoán PhoBERT giả."""
    pytest.importorskip("torch", reason="torch not installed")
    pytest.importorskip("transformers", reason="transformers not installed")
    pytest.importorskip("accelerate", reason="accelerate not installed")
    from tests.test_hybrid import tiny_encoder

    train, val = _posts(60, 0, "t"), _posts(30, 1, "v")
    reads = []

    def load_data(split, **kw):
        reads.append(split)
        return {"train": train, "val": val}[split].copy()

    def encodings_of(df, input_format, max_len):
        ids = [[0, 5 + LABELS.index(y), 10 + len(input_format), 2] for y in df["label"]]
        return {"input_ids": ids, "attention_mask": [[1] * 4 for _ in ids]}, 1

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr("src.data.split.load_data", load_data)
    monkeypatch.setattr(ht, "encodings_of", encodings_of)
    monkeypatch.setattr(ht, "save_tokenizer", lambda model_dir: None)
    monkeypatch.setattr(hybrid, "from_pretrained",
                        lambda n_features, **kw: hybrid.HybridClassifier(tiny_encoder(), n_features, **kw))

    preds, ck = tmp_path / "preds", tmp_path / "ck"
    for kind in ("oof", "oof_page", "oof_post"):
        write_preds("phobert_lr3e5", kind, train["recruitment_id"], _proba(train["label"], 1), fold=train["fold"], preds_dir=preds)
    for model_id, seed in (("phobert", 2), ("phobert_ens", 3)):
        write_preds(model_id, "val", val["recruitment_id"], _proba(val["label"], seed), preds_dir=preds)
    results = tmp_path / "results.csv"
    results.write_text(RESULTS_HEADER, encoding="utf-8")
    return {"train": train, "val": val, "reads": reads, "preds": preds, "ck": ck, "fig": tmp_path / "fig",
            "results": results}


def _run_cv(world, variant):
    for k in range(5):
        cfg = ht.fold_config(ht.DEFAULT_CONFIG, variant, k, preds_dir=str(world["preds"]),
                             out_dir=str(world["ck"] / f"{ht.VARIANTS[variant][0]}_f{k}"))
        ht.run_fold(cfg)


def _build(world, **kw):
    return hr.build(preds_dir=world["preds"], checkpoints_dir=world["ck"], figures_dir=world["fig"],
                    results=world["results"], **kw)


def _rows(world):
    return pd.read_csv(world["results"], dtype=str, keep_default_na=False)


def test_cv_folds_to_report_end_to_end(world):
    _run_cv(world, "full")
    _run_cv(world, "nomissing")
    assert set(world["reads"]) == {"train"}                          # CV never reads val or test
    assert not (world["preds"] / "hybrid_f0" / "oof_page.csv").exists()
    assert (world["preds"] / "hybrid_nomissing_f0" / "oof_post.csv").exists()

    out = _build(world, log=["full", "nomissing"])
    assert set(out["runs"]) == {"full", "nomissing"} and out["val"] is None
    train = world["train"]
    folds = pd.Series(train["fold"].to_numpy(), index=train["recruitment_id"])
    read_preds("hybrid", "oof", train["recruitment_id"], folds, world["preds"])
    read_preds("hybrid_nomissing", "oof_page", train["recruitment_id"], folds, world["preds"])
    md = (world["fig"] / hr.B20_NAME).read_text(encoding="utf-8")
    assert "Chưa chạy: bỏ nhóm salary" in md and "thăm dò" in md and "## Nhận xét" in md and "## Hạn chế" in md
    assert "chưa có dự đoán val" in md or "Điều kiện CV không đạt" in md

    rows = _rows(world)
    assert list(rows["ma"]) == ["M4", "M4"] and list(rows["che_do"]) == ["cv", "cv"] and set(rows["ktc95"]) == {""}
    assert "delta vs PhoBERT" in rows["ghi_chu"][0] and "delta vs bản đủ" in rows["ghi_chu"][1]
    _build(world, log=["full", "nomissing"])                         # rows already there are not written again
    assert len(_rows(world)) == 2
    with pytest.raises(SystemExit, match="not finished"):
        _build(world, log=["nosalary"])
    with pytest.raises(SystemExit, match="not finished"):
        _build(world, log=["val"])
    assert "val" not in world["reads"]


def test_control_has_the_same_model_but_no_feature_signal(world, monkeypatch):
    seen = []
    real = hybrid.HybridDataset
    monkeypatch.setattr(hybrid, "HybridDataset", lambda enc, x, y=None: seen.append(np.asarray(x)) or real(enc, x, y))
    _run_cv(world, "control")
    assert seen and all((x == 0).all() for x in seen)
    widths = {x.shape[1] for x in seen}
    seen.clear()
    _run_cv(world, "full")
    assert any((x != 0).any() for x in seen) and {x.shape[1] for x in seen} == widths
    out = _build(world, log=["full", "control"])
    md = (world["fig"] / hr.B20_NAME).read_text(encoding="utf-8")
    assert "Đối chứng cùng kiến trúc" in md and "Ablation: bỏ từng nhóm" not in md      # đối chứng không phải ablation
    rows = _rows(world)
    assert list(rows["ma"]) == ["M4", "M4-ctl"] and list(rows["nguoi"]) == ["Khang", "Phước"]
    assert set(out["runs"]) == {"full", "control"} and "M4-ctl, bản đủ − đối chứng" in md and "M3r, PhoBERT chạy lại" in md


def test_rerun_of_phobert_is_reported_but_never_the_baseline(world):
    _run_cv(world, "full")
    before = _build(world)["base"]["oof"]["macro_f1"].tolist()
    cfg = tp.load_config("configs/phobert_cv_lr3e5_rerun.json")
    train = world["train"]
    proba = _proba(train["label"], 9)
    for k in range(5):
        held = (train["fold"] == k).to_numpy()
        write_preds(f"{hr.RERUN_ID}_f{k}", "oof", train["recruitment_id"][held], proba[held], fold=train["fold"][held],
                    preds_dir=world["preds"])
        d = world["ck"] / f"{hr.RERUN_ID}_f{k}"
        d.mkdir(parents=True)
        (d / "train_log.json").write_text(json.dumps({"config": {**vars(cfg), "fold": k}, "log_history": []}))
    out = _build(world)
    assert out["base"]["oof"]["macro_f1"].tolist() == before
    md = (world["fig"] / hr.B20_NAME).read_text(encoding="utf-8")
    assert "M3r − M3 (cùng cấu hình, cùng seed)" in md and "đủ 4 nhóm − M3r" in md


def test_full_nomissing_saves_rq3_checkpoint_without_reading_val_or_test(world, monkeypatch):
    monkeypatch.setattr(ht, "CHECKPOINTS_DIR", world["ck"])

    ht.main(["full", "--variant", "nomissing", "--seed", "42"])

    model_dir = world["ck"] / "hybrid_nomissing_s42" / "model"
    _, feature_matrix = hybrid.load_model(model_dir)
    assert feature_matrix.groups == ht.VARIANTS["nomissing"][1]
    assert not (world["ck"] / "hybrid_s42").exists()
    assert world["reads"] == ["train"]


def test_full_train_then_val_once_then_report(world):
    _run_cv(world, "full")
    for s in (42, 43):
        ht.train_full(ht.seed_config(ht.DEFAULT_CONFIG, s, out_dir=str(world["ck"] / ht.seed_id(s))))
    kw = dict(checkpoints_dir=world["ck"], preds_dir=world["preds"])
    with pytest.raises(RuntimeError, match=r"\[44\] are not trained"):
        ht.predict_val(**kw)
    ht.train_full(ht.seed_config(ht.DEFAULT_CONFIG, 44, out_dir=str(world["ck"] / ht.seed_id(44))))
    assert "val" not in world["reads"]                               # nothing has read val before all seeds are trained

    scores = ht.predict_val(**kw)
    assert set(scores) == {42, 43, 44} and world["reads"].count("val") == 1
    with pytest.raises(RuntimeError, match="only once"):
        ht.predict_val(**kw)
    assert world["reads"].count("val") == 1

    out = _build(world, log=["val"])
    val = world["val"]
    ens = read_preds("hybrid_ens", "val", val["recruitment_id"], preds_dir=world["preds"])
    seeds = [read_preds(ht.seed_id(s), "val", preds_dir=world["preds"]) for s in (42, 43, 44)]
    cols = ["p_clean", "p_warning", "p_seeding"]
    np.testing.assert_allclose(ens[cols].to_numpy(), sum(d[cols].to_numpy() for d in seeds) / 3, atol=1e-6)
    rep = read_preds("hybrid", "val", val["recruitment_id"], preds_dir=world["preds"])
    np.testing.assert_allclose(rep[cols].to_numpy(), seeds[0][cols].to_numpy(), atol=1e-6)
    assert out["val"]["summary"]["n_seeds"] == 3
    md = (world["fig"] / hr.B20_NAME).read_text(encoding="utf-8")
    assert "phobert_ens" in md and out["val"]["hashes"][43] in md
    mean_row, ens_row = _rows(world).to_dict("records")
    assert mean_row["ktc95"] == "n/a" and "-" in ens_row["ktc95"] and "delta vs phobert_ens" in ens_row["ghi_chu"]


def test_predict_val_rejects_changed_weights(world):
    for s in (42, 43, 44):
        ht.train_full(ht.seed_config(ht.DEFAULT_CONFIG, s, out_dir=str(world["ck"] / ht.seed_id(s))))
    path = world["ck"] / ht.seed_id(43) / "model" / hybrid.WEIGHTS_FILE
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="sha256"):
        ht.predict_val(checkpoints_dir=world["ck"], preds_dir=world["preds"])
    assert "val" not in world["reads"]


def test_save_and_load_model_round_trip(tmp_path):
    pytest.importorskip("torch", reason="torch not installed")
    pytest.importorskip("transformers", reason="transformers not installed")
    from tests.test_hybrid import fake_dataset, tiny_encoder

    df = fake_posts()
    fm, X, _ = hybrid.fold_features(df[df.fold != 0], df[df.fold == 0], GROUPS)
    model = hybrid.HybridClassifier(tiny_encoder(), fm.n_features_, hidden=8, dropout=0.2).eval()
    hybrid.save_model(model, fm, tmp_path)
    loaded, fm2 = hybrid.load_model(tmp_path)
    ds = fake_dataset(fm.n_features_)
    np.testing.assert_allclose(hybrid.predict_proba(loaded, ds), hybrid.predict_proba(model, ds), atol=1e-6)
    np.testing.assert_array_equal(fm2.transform(df), fm.transform(df))
    assert loaded.dropout.p == 0.2 and not loaded.training

    spec = json.loads((tmp_path / hybrid.SPEC_FILE).read_text(encoding="utf-8"))
    spec["feature_names"] = spec["feature_names"][::-1]
    (tmp_path / hybrid.SPEC_FILE).write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        hybrid.load_model(tmp_path)
