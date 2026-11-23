"""Test phần thuần của phobert_final.py (hash, tổng hợp ba seed, F1 val từ file dự đoán, B19 phần val, dòng results),
cấu hình full-train và script Kaggle. Dữ liệu giả; không cần torch, GPU hay dữ liệu thật."""
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from src.data.load import LABELS
from src.eval.preds import write_preds
from src.models import phobert_final as pf
from src.models import train_phobert as tp

RESULTS_HEADER = ("ngay,nguoi,ma,mo_ta,gia_thuyet,phien_ban_du_lieu,che_do,macro_f1,ktc95,delta_f1_p0,"
                  "f1_clean,f1_warning,f1_seeding,ghi_chu\n")


def _val(n=60):
    return pd.DataFrame({"recruitment_id": [f"v{i}" for i in range(n)], "label": [LABELS[i % 3] for i in range(n)]})


def _proba(labels):
    p = np.full((len(labels), 3), 0.1)
    for i, label in enumerate(labels):
        p[i, LABELS.index(label)] = 0.8
    return p


def test_seed_id_and_sha256(tmp_path):
    assert pf.seed_id(42) == "phobert_s42"
    f = tmp_path / "w.bin"
    f.write_bytes(b"abc")
    assert pf.sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_disable_eval_handles_both_parameter_names():
    assert pf.disable_eval({"eval_strategy": "epoch", "lr": 1})["eval_strategy"] == "no"
    assert pf.disable_eval({"evaluation_strategy": "epoch"})["evaluation_strategy"] == "no"
    kw = tp.training_kwargs(tp.Config(), "out", False, {"eval_strategy", "warmup_ratio"})
    assert pf.disable_eval(kw)["eval_strategy"] == "no" and kw["eval_strategy"] == "epoch"


def test_val_scores_from_predictions_and_order_check(tmp_path):
    val = _val()
    write_preds("phobert_s42", "val", val["recruitment_id"], _proba(list(val["label"])), preds_dir=tmp_path)
    from src.eval.preds import read_preds
    preds = read_preds("phobert_s42", "val", preds_dir=tmp_path)
    assert pf.val_scores(val["recruitment_id"], val["label"], preds)["macro_f1"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="order"):
        pf.val_scores(val["recruitment_id"][::-1].reset_index(drop=True), val["label"], preds)


def test_summarize_seeds_uses_ddof_1():
    sc = {s: {"macro_f1": f, **{f"f1_{k}": f for k in LABELS}} for s, f in zip((42, 43, 44), (0.6, 0.7, 0.8))}
    out = pf.summarize_seeds(sc)
    assert out["macro_f1"] == pytest.approx(0.7) and out["macro_f1_std"] == pytest.approx(0.1) and out["n_seeds"] == 3


def _setup(tmp_path, monkeypatch, modes=("perfect", "perfect", "clean")):
    val = _val()
    monkeypatch.setattr("src.data.split.load_data", lambda split, **kw: val if split == "val" else pytest.fail(f"read {split}"))
    preds_dir, ck = tmp_path / "preds", tmp_path / "ck"
    for seed, mode in zip(pf.DEFAULT_SEEDS, modes):
        labels = list(val["label"]) if mode == "perfect" else ["clean"] * len(val)
        write_preds(pf.seed_id(seed), "val", val["recruitment_id"], _proba(labels), preds_dir=preds_dir)
        sc = pf.val_scores(val["recruitment_id"], val["label"],
                           pd.read_csv(preds_dir / pf.seed_id(seed) / "val.csv", dtype=str, keep_default_na=False))
        d = ck / pf.seed_id(seed)
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"macro_f1": sc["macro_f1"], "sha256": "ab" * 32, "train_seconds": 360.0}))
        cfg = tp.load_config("configs/phobert_final.json")
        (d / "train_log.json").write_text(json.dumps({"config": cfg.__dict__ | {"formats": list(cfg.formats)}, "log_history": []}))
    write_preds("b8_lr", "val", val["recruitment_id"], _proba(["clean"] * len(val)), preds_dir=preds_dir)
    results = tmp_path / "results.csv"
    results.write_text(RESULTS_HEADER + "2026-11-07,Phước,B8,TF-IDF syllable 1-2gram + LR,,v2,val,0.6548,0.6246-0.6846,,0.7,0.6,0.6,\n",
                       encoding="utf-8")
    return val, preds_dir, ck, results


def test_summarize_writes_ensemble_val_preds_b19_and_logs_only_with_flag(tmp_path, monkeypatch):
    _, preds_dir, ck, results = _setup(tmp_path, monkeypatch)
    out = pf.summarize(pf.DEFAULT_SEEDS, False, "Khang", "M3v", None, preds_dir, ck, tmp_path / "fig", results)
    assert out["summary"]["macro_f1"] == pytest.approx((1 + 1 + out["scores"][44]["macro_f1"]) / 3)
    ens_df = pd.read_csv(preds_dir / "phobert_ens" / "val.csv")
    seeds_df = [pd.read_csv(preds_dir / pf.seed_id(s) / "val.csv") for s in pf.DEFAULT_SEEDS]
    mean = sum(d[list(pf.PROB_COLS)].to_numpy() for d in seeds_df) / 3
    assert np.allclose(ens_df[list(pf.PROB_COLS)].to_numpy(), mean, atol=1e-5)
    assert out["ens"]["macro_f1"] == pytest.approx(1.0)
    assert (preds_dir / "phobert" / "val.csv").read_text() == (preds_dir / "phobert_s42" / "val.csv").read_text()
    md = (tmp_path / "fig" / pf.B19_FINAL_NAME).read_text(encoding="utf-8")
    assert "0.6548" in md and "ab" * 32 in md and "Hiệp" in md
    assert results.read_text(encoding="utf-8").count("M3v") == 0
    pf.summarize(pf.DEFAULT_SEEDS, True, "Khang", "M3v", None, preds_dir, ck, tmp_path / "fig", results)
    last = results.read_text(encoding="utf-8").splitlines()[-1]
    assert ",M3v," in last and ",val," in last and "ensemble" in last and "phobert_ens" in last


def test_summarize_stops_when_metrics_json_disagrees_with_val_csv(tmp_path, monkeypatch):
    _, preds_dir, ck, results = _setup(tmp_path, monkeypatch)
    p = ck / "phobert_s43" / "metrics.json"
    m = json.loads(p.read_text())
    m["macro_f1"] = 0.1
    p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="metrics.json"):
        pf.summarize(pf.DEFAULT_SEEDS, False, "Khang", "M3v", None, preds_dir, ck, tmp_path / "fig", results)


def test_final_config_is_the_cv_choice_and_full_train_is_safe():
    cfg = tp.load_config("configs/phobert_final.json")
    cv = tp.load_config("configs/phobert_cv_lr3e5.json")
    assert (cfg.lr, cfg.epochs, cfg.batch_size, cfg.max_len, cfg.fp16) == (cv.lr, cv.epochs, cv.batch_size, cv.max_len, cv.fp16)
    assert cfg.save_model and not cfg.log_results and cfg.single_gpu and cfg.ma == "M3v"
    over = tp.load_config("configs/phobert_final.json", model_id=pf.seed_id(43), seed=43)
    assert over.out_dir == "checkpoints/phobert_s43" and over.seed == 43


def test_kaggle_final_script_command_and_gpu_guard():
    spec = importlib.util.spec_from_file_location("run_final", "scripts/run_phobert_final_kaggle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cmd = mod.build_command(43, "/in/data", "/in/seg")
    assert cmd[-8:] == ["--config", "configs/phobert_final.json", "--seed", "43", "--splits-dir", "/in/data",
                        "--segmented-dir", "/in/seg"][-8:]
    assert "phobert_final" in cmd[2] and "train" in cmd
    assert mod.gpu_line_ok("n_gpu=1, effective batch 16, fp16=True", 16) is True
    assert mod.gpu_line_ok("n_gpu=2, effective batch 32, fp16=True", 16) is False


def test_summarize_reports_paired_vs_b8_and_ktc_caveats(tmp_path, monkeypatch):
    _, preds_dir, ck, results = _setup(tmp_path, monkeypatch)
    out = pf.summarize(pf.DEFAULT_SEEDS, True, "Khang", "M3v", None, preds_dir, ck, tmp_path / "fig", results)
    assert set(out["paired"]) == set(pf.DEFAULT_SEEDS) and out["paired"][42]["delta"] > 0
    md = (tmp_path / "fig" / pf.B19_FINAL_NAME).read_text(encoding="utf-8")
    assert "paired bootstrap" in md and "sau khi đã có số val" in md and "biên của lưới" in md
    assert "Ensemble ba seed" in md and "Hiệp" in md and "Không dùng KTC của riêng một seed" in md
    mean_row, ens_row = results.read_text(encoding="utf-8").splitlines()[-2:]
    assert ",n/a," in mean_row and "std giữa seed" in mean_row
    assert "KTC 95% bootstrap theo tin của ensemble" in ens_row and "delta vs B8" in ens_row


def test_publish_oof_puts_all_oof_files_next_to_val_in_one_model_dir(tmp_path):
    from src.eval.preds import OOF_KINDS, read_preds
    train = pd.DataFrame({"recruitment_id": [f"t{i}" for i in range(10)], "label": [LABELS[i % 3] for i in range(10)],
                          "fold": [i % 5 for i in range(10)]})
    for kind in OOF_KINDS:
        write_preds("phobert_lr3e5", kind, train["recruitment_id"], _proba(list(train["label"])), fold=train["fold"], preds_dir=tmp_path)
    pf.publish_oof(train, "phobert_lr3e5", "phobert", tmp_path)
    ids, folds = train["recruitment_id"], pd.Series(train["fold"].to_numpy(), index=train["recruitment_id"])
    for kind in OOF_KINDS:
        read_preds("phobert", kind, ids, folds, tmp_path)
