"""Test phần thuần của phobert_cv.py (gộp 5 fold, F1 từng fold, đường epoch, luật chọn, B19, dòng results) và cấu hình CV.
Dữ liệu giả; không cần torch, GPU, Java hay dữ liệu thật."""
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from src.data.load import LABELS
from src.eval.evaluate import append_result
from src.eval.preds import OOF_KINDS, path_of, read_preds, write_preds
from src.models import phobert_cv as cv
from src.models import train_phobert as tp

RESULTS_HEADER = ("ngay,nguoi,ma,mo_ta,gia_thuyet,phien_ban_du_lieu,che_do,macro_f1,ktc95,delta_f1_p0,"
                  "f1_clean,f1_warning,f1_seeding,ghi_chu\n")


def _train(n=30):
    """30 tin: fold = i % 5, nhãn = LABELS[i % 3]. Mỗi fold có 6 tin, đúng 2 tin mỗi nhãn."""
    return pd.DataFrame({"recruitment_id": [f"r{i}" for i in range(n)], "fold": [i % 5 for i in range(n)],
                         "label": [LABELS[i % 3] for i in range(n)]})


def _proba(labels):
    p = np.full((len(labels), 3), 0.1)
    for i, label in enumerate(labels):
        p[i, LABELS.index(label)] = 0.8
    return p


def _write_fold(model_id, train, k, mode, preds_dir, kinds=OOF_KINDS):
    """Fold k giữ lại: mode "perfect" đoán đúng nhãn, "clean" đoán mọi tin là clean."""
    held = train[train["fold"] == k]
    labels = held["label"] if mode == "perfect" else ["clean"] * len(held)
    for kind in kinds:
        write_preds(cv.fold_id(model_id, k), kind, held["recruitment_id"], _proba(list(labels)),
                    fold=held["fold"], preds_dir=preds_dir)


def _write_all_folds(model_id, train, preds_dir, **kw):
    for k in range(5):
        _write_fold(model_id, train, k, "perfect" if k == 0 else "clean", preds_dir, **kw)


# ---------------------------------------------------------------- gộp và F1 từng fold

def test_merge_folds_writes_valid_oof_in_three_formats(tmp_path):
    train = _train()
    _write_all_folds("phobert_x", train, tmp_path)
    merged = cv.merge_folds("phobert_x", train, preds_dir=tmp_path)
    assert set(merged) == set(OOF_KINDS)
    for kind in OOF_KINDS:
        assert path_of("phobert_x", kind, tmp_path).exists()
        df = read_preds("phobert_x", kind, train["recruitment_id"], train.set_index("recruitment_id")["fold"], tmp_path)
        assert len(df) == len(train) and sorted(df["fold"].unique()) == [0, 1, 2, 3, 4]


def test_merge_folds_rejects_a_fold_file_with_the_wrong_rows(tmp_path):
    train = _train()
    _write_all_folds("phobert_x", train, tmp_path)
    other = train[train["fold"] == 3]                       # chép tin của fold 3 vào chỗ của fold 2
    write_preds(cv.fold_id("phobert_x", 2), "oof", other["recruitment_id"], _proba(["clean"] * len(other)),
                fold=other["fold"], preds_dir=tmp_path)
    with pytest.raises(ValueError):
        cv.merge_folds("phobert_x", train, kinds=("oof",), preds_dir=tmp_path)
    assert not path_of("phobert_x", "oof", tmp_path).exists()      # lỗi thì không để lại file gộp


def test_merge_folds_rejects_a_missing_fold_or_format(tmp_path):
    train = _train()
    for k in range(4):                                       # thiếu fold 4
        _write_fold("phobert_x", train, k, "clean", tmp_path)
    with pytest.raises(FileNotFoundError):
        cv.merge_folds("phobert_x", train, preds_dir=tmp_path)
    _write_all_folds("phobert_y", train, tmp_path, kinds=("oof",))     # thiếu oof_page, oof_post
    with pytest.raises(FileNotFoundError):
        cv.merge_folds("phobert_y", train, preds_dir=tmp_path)


def test_fold_scores_match_hand_calculation(tmp_path):
    train = _train()
    _write_all_folds("phobert_x", train, tmp_path)
    oof = cv.merge_folds("phobert_x", train, kinds=("oof",), preds_dir=tmp_path)["oof"]
    scores = cv.fold_scores(oof, train)
    assert list(scores.index) == [0, 1, 2, 3, 4] and (scores["n"] == 6).all()
    assert scores.loc[0, "macro_f1"] == pytest.approx(1.0)
    # fold 1-4: 2 tin mỗi nhãn, đoán hết clean: clean F1 = 2*2/(2*2+4+0) = 0.5, hai lớp kia 0 → Macro 1/6
    for k in range(1, 5):
        assert scores.loc[k, "macro_f1"] == pytest.approx(1 / 6)
        assert scores.loc[k, "f1_clean"] == pytest.approx(0.5) and scores.loc[k, "f1_seeding"] == 0
    s = cv.summarize(scores)
    assert s["mean"] == pytest.approx((1 + 4 / 6) / 5)
    assert s["std"] == pytest.approx(np.std([1, *[1 / 6] * 4], ddof=1))
    assert s["f1_clean"] == pytest.approx((1 + 4 * 0.5) / 5)


def test_fold_scores_needs_all_five_folds():
    train = _train()
    part = train[train["fold"] < 4]
    oof = part[["recruitment_id", "fold"]].assign(p_clean=0.8, p_warning=0.1, p_seeding=0.1)
    with pytest.raises(ValueError, match="expected folds"):
        cv.fold_scores(oof, train)


# ---------------------------------------------------------------- đường epoch và luật chọn

def test_epoch_curve_rounds_epochs_and_ignores_other_entries():
    hist = [{"loss": 1.0, "epoch": 0.5}, {"eval_macro_f1": 0.5, "eval_loss": 1, "epoch": 1.0},
            {"eval_macro_f1": 0.6, "epoch": 1.9999999}, {"train_runtime": 5.0, "epoch": 2.0}]
    assert cv.epoch_curve(hist) == {1: 0.5, 2: 0.6}


def test_epoch_curve_rejects_odd_logs():
    with pytest.raises(ValueError, match="non-integer"):
        cv.epoch_curve([{"eval_macro_f1": 0.5, "epoch": 1.5}])
    with pytest.raises(ValueError, match="no eval_macro_f1"):
        cv.epoch_curve([{"loss": 1.0, "epoch": 1.0}])


def _curves(per_fold):
    return {k: dict(enumerate(v, start=1)) for k, v in enumerate(per_fold)}


def test_mean_curve_mean_and_sample_std():
    df = cv.mean_curve(_curves([[0.5, 0.6], [0.6, 0.7], [0.7, 0.8], [0.5, 0.6], [0.7, 0.8]]))
    assert list(df.index) == [1, 2]
    assert df.loc[1, "mean"] == pytest.approx(0.6)
    assert df.loc[1, "std"] == pytest.approx(np.std([0.5, 0.6, 0.7, 0.5, 0.7], ddof=1))
    assert df.loc[2, "f2"] == pytest.approx(0.8)


def test_mean_curve_rejects_mismatched_epochs_or_missing_folds():
    good = _curves([[0.5, 0.6]] * 5)
    with pytest.raises(ValueError, match="different epochs"):
        cv.mean_curve({**good, 3: {1: 0.5, 2: 0.6, 3: 0.7}})
    with pytest.raises(ValueError, match="need curves"):
        cv.mean_curve({k: v for k, v in good.items() if k != 4})


def _cand(lr, means):
    return {"lr": lr, "curve": pd.DataFrame({"mean": means, "std": 0.01}, index=pd.Index(range(1, len(means) + 1), name="epoch"))}


def test_choose_config_picks_the_highest_mean_when_clear():
    c = cv.choose_config({"a": _cand(2e-5, [0.60, 0.66, 0.68, 0.69]), "b": _cand(3e-5, [0.62, 0.68, 0.70, 0.71])})
    assert (c["model_id"], c["epoch"]) == ("b", 4) and c["mean"] == pytest.approx(0.71) and c["tied"] == 1


def test_choose_config_tie_prefers_lower_lr_then_fewer_epochs():
    # cao nhất 0.7005 (lr 3e-5, epoch 3); ba cặp trong 0.002: (2e-5, 3) = 0.70, (2e-5, 4) = 0.699, (3e-5, 3)
    c = cv.choose_config({"a": _cand(2e-5, [0.60, 0.66, 0.70, 0.699]), "b": _cand(3e-5, [0.62, 0.68, 0.7005, 0.69])})
    assert (c["model_id"], c["lr"], c["epoch"]) == ("a", 2e-5, 3)
    assert c["best_mean"] == pytest.approx(0.7005) and c["tied"] == 3
    # cùng lr: chọn epoch nhỏ hơn
    c = cv.choose_config({"a": _cand(2e-5, [0.69, 0.70, 0.7005, 0.70])})
    assert c["epoch"] == 2


def test_choose_config_tolerance_is_inclusive_but_not_wider():
    just_out = cv.choose_config({"a": _cand(2e-5, [0.6979, 0.70]), "b": _cand(3e-5, [0.5, 0.7])})
    assert just_out["model_id"] == "a" and just_out["epoch"] == 2          # 0.70 = cao nhất, 0.6979 cách 0.0021 > 0.002
    on_edge = cv.choose_config({"a": _cand(2e-5, [0.698, 0.70])})
    assert on_edge["epoch"] == 1                                            # cách đúng 0.002 vẫn tính là hòa


def test_fmt_lr():
    assert cv.fmt_lr(2e-5) == "2e-5" and cv.fmt_lr(3e-5) == "3e-5" and cv.fmt_lr(1e-4) == "0.0001"


def test_needs_rerun_when_chosen_epoch_differs_from_run_length():
    assert cv.needs_rerun({"epoch": 3}, 4) and not cv.needs_rerun({"epoch": 4}, 4)


# ---------------------------------------------------------------- log, B19, results

def _log(k, **cfg):
    config = {"model_id": f"m_f{k}", "fold": k, "lr": 2e-5, "epochs": 2, "batch_size": 16, "max_len": 256, "seed": 42,
              "fp16": True, "weight_decay": 0.0, "warmup_ratio": 0.0, "formats": ["structured", "page", "post"],
              "out_dir": f"checkpoints/m_f{k}", "nguoi": "Khang", "ma": "M3", "gia_thuyet": "g", **cfg}
    return {"config": config, "log_history": [
        {"eval_macro_f1": 0.5 + 0.01 * k, "epoch": 1.0}, {"eval_macro_f1": 1.0 if k == 0 else 1 / 6, "epoch": 2.0},
        {"train_runtime": 600.0 + k, "epoch": 2.0}]}


def _write_logs(ckpt, model_id, **cfg):
    for k in range(5):
        d = ckpt / cv.fold_id(model_id, k)
        d.mkdir(parents=True)
        (d / "train_log.json").write_text(json.dumps(_log(k, **cfg)), encoding="utf-8")


def test_load_fold_logs_reads_five_folds(tmp_path):
    _write_logs(tmp_path, "m")
    logs = cv.load_fold_logs("m", tmp_path)
    assert sorted(logs) == [0, 1, 2, 3, 4]
    assert cv.train_seconds(logs[3]["log_history"]) == 603.0


def test_load_fold_logs_rejects_a_fold_run_with_another_config(tmp_path):
    _write_logs(tmp_path, "m")
    path = tmp_path / "m_f2" / "train_log.json"
    bad = _log(2, lr=3e-5)
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="different config"):
        cv.load_fold_logs("m", tmp_path)


def test_load_fold_logs_rejects_missing_fold_and_wrong_fold_label(tmp_path):
    _write_logs(tmp_path, "m")
    (tmp_path / "m_f4" / "train_log.json").unlink()
    with pytest.raises(FileNotFoundError):
        cv.load_fold_logs("m", tmp_path)
    (tmp_path / "m_f4" / "train_log.json").write_text(json.dumps(_log(1)), encoding="utf-8")   # log của fold 1 trong thư mục fold 4
    with pytest.raises(ValueError, match="not 4"):
        cv.load_fold_logs("m", tmp_path)


def test_train_seconds_needs_exactly_one_summary_entry():
    with pytest.raises(ValueError):
        cv.train_seconds([{"loss": 1.0, "epoch": 1.0}])


def test_check_last_epoch():
    assert cv.check_last_epoch({1: 0.5, 2: 0.7001}, 0.7)
    assert not cv.check_last_epoch({1: 0.5, 2: 0.71}, 0.7)


def test_baseline_cv_reads_the_selected_b8_row(tmp_path):
    p = tmp_path / "results.csv"
    p.write_text(RESULTS_HEADER + "2026-11-07,P,B8,x,,v2,cv,0.5539,,,0.7,0.5,0.4,B8 grid 1/12; std 0.01\n"
                 "2026-11-07,P,B8,y,,v2,cv,0.6336,,,0.7,0.6,0.5,B8 grid 10/12; selected; std 0.0157\n", encoding="utf-8")
    assert cv.baseline_cv(p)[0] == 0.6336
    p.write_text(RESULTS_HEADER, encoding="utf-8")
    assert cv.baseline_cv(p) is None


def _models(train_seconds_=600.0):
    out = {}
    for mid, lr, means in (("a", 2e-5, [0.60, 0.66]), ("b", 3e-5, [0.62, 0.70])):
        scores = pd.DataFrame({"macro_f1": [0.69, 0.70, 0.71, 0.72, 0.73], "f1_clean": 0.8, "f1_warning": 0.6, "f1_seeding": 0.5,
                               "n": 6}, index=pd.Index(range(5), name="fold"))
        out[mid] = {"cfg": _log(0, lr=lr)["config"], "scores": scores, "summary": cv.summarize(scores),
                    "curve": _cand(lr, means)["curve"], "seconds": {k: train_seconds_ for k in range(5)}}
    return out


def test_b19_markdown_numbers_come_from_the_data():
    models = _models()
    choice = cv.choose_config({m: {"lr": v["cfg"]["lr"], "curve": v["curve"]} for m, v in models.items()})
    md = cv.b19_markdown(models, choice, (0.6336, "x"), "Kaggle T4, 1 GPU")
    assert "# B19" in md and "Kaggle T4, 1 GPU" in md
    assert "| `a` | 2e-5 | 2 | 16 | 256 | 42 |" in md
    assert "0.6600 ± 0.0100" in md             # đường epoch
    assert "10.0" in md and "50.0" in md                                       # 600 s = 10 phút mỗi fold, tổng 50
    assert "`b` (lr 3e-5), epoch 2" in md
    assert "cao hơn 0.0664" in md                                              # 0.7000 - 0.6336
    assert "Hạn chế" in md and "chạy lại 5 fold" not in md                                                # epoch chọn = 2 = số epoch đã chạy
    choice["epoch"] = 1
    assert "chạy lại 5 fold" in cv.b19_markdown(models, choice, None, "gpu")


def test_result_fields_make_a_valid_cv_row_like_b8(tmp_path):
    results = tmp_path / "results.csv"
    results.write_text(RESULTS_HEADER, encoding="utf-8")
    scores = _models()["a"]["scores"]
    row = append_result(None, path=results, **cv.result_fields(_log(0)["config"], scores, "v2", "Khang", "M3"))
    assert row["che_do"] == "cv" and row["ma"] == "M3" and row["ktc95"] == "" and row["phien_ban_du_lieu"] == "v2"
    assert float(row["macro_f1"]) == pytest.approx(0.71) and row["f1_clean"] == "0.8000"
    s = scores["macro_f1"].std(ddof=1)
    assert f"std {s:.4f}" in row["ghi_chu"] and "folds 0.6900 0.7000 0.7100 0.7200 0.7300" in row["ghi_chu"]
    assert "lr 2e-5" in row["mo_ta"] and "lr 2e-5, 2 epoch" in row["ghi_chu"]


# ---------------------------------------------------------------- dòng lệnh từ đầu đến cuối (dữ liệu giả)

def test_main_end_to_end_writes_b19_and_logs_only_with_flag(tmp_path, monkeypatch):
    train = _train()
    monkeypatch.setattr("src.data.split.load_data", lambda split, **kw: train if split == "train" else pytest.fail(f"read {split}"))
    preds, ckpt, figs = tmp_path / "preds", tmp_path / "ckpt", tmp_path / "figs"
    results = tmp_path / "results.csv"
    results.write_text(RESULTS_HEADER + "2026-11-07,P,B8,y,,v2,cv,0.6336,,,0.7,0.6,0.5,B8 grid 10/12; selected; std 0.0157\n",
                       encoding="utf-8")
    for mid, lr in (("m_a", 2e-5), ("m_b", 3e-5)):
        _write_all_folds(mid, train, preds)
        _write_logs(ckpt, mid, lr=lr)
    argv = ["--models", "m_a", "m_b", "--preds-dir", str(preds), "--checkpoints-dir", str(ckpt),
            "--figures-dir", str(figs), "--results", str(results)]
    cv.main(argv)
    md = (figs / cv.B19_NAME).read_text(encoding="utf-8")
    assert "m_a" in md and "m_b" in md and "## Cấu hình chọn" in md
    assert len(results.read_text(encoding="utf-8").splitlines()) == 2          # chưa --log: results.csv không đổi
    assert path_of("m_a", "oof_page", preds).exists()
    cv.main([*argv, "--log"])
    rows = results.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 4 and all(",M3," in r for r in rows[2:]) and all(",cv," in r for r in rows[2:])


def test_main_stops_when_the_log_disagrees_with_oof(tmp_path, monkeypatch):
    train = _train()
    monkeypatch.setattr("src.data.split.load_data", lambda split, **kw: train)
    preds, ckpt = tmp_path / "preds", tmp_path / "ckpt"
    _write_all_folds("m_a", train, preds)
    _write_logs(ckpt, "m_a")
    bad = _log(1)
    bad["log_history"][1]["eval_macro_f1"] = 0.9                  # log nói 0.9, file OOF cho 1/6
    (ckpt / "m_a_f1" / "train_log.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="oof.csv gives"):
        cv.main(["--models", "m_a", "--preds-dir", str(preds), "--checkpoints-dir", str(ckpt), "--figures-dir", str(tmp_path)])


# ---------------------------------------------------------------- cấu hình và script Kaggle

CV_CONFIGS = {"phobert_lr2e5": (2e-5, "configs/phobert_cv_lr2e5.json"), "phobert_lr3e5": (3e-5, "configs/phobert_cv_lr3e5.json")}


@pytest.mark.parametrize("model_id,lr_and_path", CV_CONFIGS.items())
def test_shipped_cv_configs_load(model_id, lr_and_path):
    lr, path = lr_and_path
    cfg = tp.load_config(tp.ROOT / path)
    assert (cfg.model_id, cfg.lr, cfg.epochs, cfg.batch_size, cfg.max_len, cfg.seed) == (model_id, lr, 4, 16, 256, 42)
    assert cfg.formats == ("structured", "page", "post") and cfg.single_gpu
    assert not cfg.save_model and not cfg.log_results and (cfg.nguoi, cfg.ma) == ("Khang", "M3")
    path_of(cv.fold_id(cfg.model_id, 4), "oof")                      # model_id của fold hợp lệ với src.eval.preds


def test_cv_configs_differ_only_in_lr_and_ids():
    a, b = (tp.load_config(tp.ROOT / p) for _, p in CV_CONFIGS.values())
    keys = {"model_id", "lr", "out_dir", "mo_ta"}
    assert {k: v for k, v in vars(a).items() if k not in keys} == {k: v for k, v in vars(b).items() if k not in keys}


def _script():
    spec = importlib.util.spec_from_file_location("run_phobert_cv_kaggle", tp.ROOT / "scripts" / "run_phobert_cv_kaggle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kaggle_script_builds_one_command_per_fold():
    s = _script()
    cmd = s.build_command("configs/phobert_cv_lr2e5.json", 3, "phobert_lr2e5", "/in/data", "/in/seg")
    j = " ".join(cmd)
    assert "-m src.models.train_phobert" in j and "--fold 3" in j and "--model-id phobert_lr2e5_f3" in j
    assert "--out-dir checkpoints/phobert_lr2e5_f3" in j and "--no-log" in j
    assert "--splits-dir /in/data" in j and "--segmented-dir /in/seg" in j
    assert "--splits-dir" not in " ".join(s.build_command("c.json", 0, "m", None, None))


def test_kaggle_script_gpu_line_check():
    s = _script()
    assert s.gpu_line_ok("n_gpu=1, effective batch 16, fp16=True", 16) is True
    assert s.gpu_line_ok("n_gpu=2, effective batch 32, fp16=True", 16) is False
    assert s.gpu_line_ok("n_gpu=1, effective batch 8, fp16=True", 16) is False
    assert s.gpu_line_ok("something else", 16) is None


def test_kaggle_script_finds_texts_missing_from_the_segmentation_cache(tmp_path, monkeypatch):
    """Cache thiếu dạng page/post thì báo thiếu trước khi chạy GPU; đủ cache thì không thiếu gì."""
    import json

    from src.prep import segment
    s = _script()
    monkeypatch.setattr(segment, "CACHE_DIR", segment.CACHE_DIR)          # trả lại sau test
    monkeypatch.setattr("src.data.text.build_texts", lambda df, fmt, sep: df["recruitment_id"] + "-" + fmt)
    train = _train(4)
    assert len(s.uncached_texts(train, ["structured"], tmp_path)) == 4
    for fmt in ("structured", "page"):                                      # ghi cache của hai dạng, thiếu "post"
        for text in train["recruitment_id"] + "-" + fmt:
            p = segment.cache_path(segment.protect_sep(text))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps([]), encoding="utf-8")
    assert s.uncached_texts(train, ["structured", "page"], tmp_path) == []
    assert len(s.uncached_texts(train, ["structured", "page", "post"], tmp_path)) == 4
