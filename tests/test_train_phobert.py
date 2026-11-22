"""Test phần thuần của train_phobert.py (cấu hình, tách fold, đường loss, dòng results.csv, file dự đoán).
Không cần torch, GPU hay Java: việc huấn luyện thật chạy trên Kaggle."""
import json

import numpy as np
import pandas as pd
import pytest

from src.eval.evaluate import append_result
from src.eval.preds import read_preds, write_preds
from src.models import train_phobert as tp


def _cfg(**kw):
    return tp.make_config({"nguoi": "Khang", "ma": "H6", "mo_ta": "test", **kw})


def test_default_config_matches_issue_31():
    cfg = _cfg()
    assert (cfg.lr, cfg.epochs, cfg.max_len, cfg.batch_size, cfg.seed) == (2e-5, 3, 256, 16, 42)
    assert cfg.fold == 0 and cfg.formats == ("structured",)


def test_single_gpu_default_and_restriction():
    assert _cfg().single_gpu is True
    env = {}
    tp.restrict_to_one_gpu(env)
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    env = {"CUDA_VISIBLE_DEVICES": "1,0"}
    tp.restrict_to_one_gpu(env)
    assert env["CUDA_VISIBLE_DEVICES"] == "1"


def test_shipped_config_file_loads():
    cfg = tp.load_config(tp.ROOT / "configs" / "phobert_fold0.json")
    assert cfg.model_id == "phobert_f0" and cfg.fold == 0 and cfg.log_results


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="unknown config keys"):
        _cfg(learning_rate=1e-4)          # gõ sai tên khóa (đúng là lr) không được bỏ qua


@pytest.mark.parametrize("bad", [{"fold": 5}, {"fold": -1}, {"max_len": 512}, {"formats": ["page"]},
                                 {"formats": ["structured", "tweet"]}])
def test_invalid_config_is_rejected(bad):
    with pytest.raises(ValueError):
        _cfg(**bad)


def test_training_kwargs_follow_installed_transformers_names():
    old = {"evaluation_strategy", "warmup_ratio"}        # transformers < 4.41
    new = {"eval_strategy", "warmup_steps"}              # transformers 5.x
    k_old = tp.training_kwargs(_cfg(), "out", False, old)
    k_new = tp.training_kwargs(_cfg(), "out", False, new)
    assert k_old["evaluation_strategy"] == k_new["eval_strategy"] == "epoch"
    assert k_old["warmup_ratio"] == k_new["warmup_steps"] == 0.0
    assert "warmup_steps" not in k_old and "warmup_ratio" not in k_new


def test_training_kwargs_accepted_by_installed_transformers(tmp_path):
    import inspect
    transformers = pytest.importorskip("transformers")
    accepted = inspect.signature(transformers.TrainingArguments.__init__).parameters
    kw = tp.training_kwargs(_cfg(), tmp_path, False, accepted)
    assert set(kw) <= set(accepted)                      # mọi tên đều là tham số có thật ở bản đang cài
    transformers.TrainingArguments(**kw)


def test_log_results_needs_author_columns():
    with pytest.raises(ValueError, match="log_results needs"):
        tp.make_config({"nguoi": "Khang"})
    assert tp.make_config({"log_results": False}).log_results is False


def test_cli_override_does_not_clobber_with_none(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"nguoi": "Khang", "ma": "H6", "mo_ta": "x", "fold": 2}), encoding="utf-8")
    assert tp.load_config(p, fold=None).fold == 2
    assert tp.load_config(p, fold=4).fold == 4
    assert tp.load_config(p, log_results=False).log_results is False


def test_split_fold_is_disjoint_and_complete():
    train = pd.DataFrame({"recruitment_id": list("abcdefghij"), "fold": [0, 1, 2, 3, 4] * 2})
    fit, held = tp.split_fold(train, 3)
    assert set(held["recruitment_id"]) == {"d", "i"}
    assert set(fit["recruitment_id"]).isdisjoint(held["recruitment_id"])
    assert len(fit) + len(held) == len(train)
    with pytest.raises(ValueError):
        tp.split_fold(train.assign(fold=1), 0)            # fold 0 rỗng
    with pytest.raises(ValueError):
        tp.split_fold(train.assign(fold=0), 0)            # fold 0 là tất cả: không còn gì để huấn luyện


def test_softmax_rows_sum_to_one_and_survive_large_logits():
    p = tp.softmax(np.array([[1000.0, 0.0, -1000.0], [0.0, 0.0, 0.0]]))
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1)
    assert np.allclose(p[1], 1 / 3)


def test_labels_follow_labels_order():
    assert list(tp.labels_from_proba([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])) == ["seeding", "clean", "warning"]


HISTORY = [
    {"loss": 1.0, "epoch": 0.25, "step": 50},
    {"loss": 0.6, "epoch": 0.75, "step": 150},
    {"eval_loss": 0.7, "eval_macro_f1": 0.55, "epoch": 1.0, "step": 211},
    {"loss": 0.4, "epoch": 1.5, "step": 320},
    {"eval_loss": 0.65, "eval_macro_f1": 0.62, "epoch": 2.0, "step": 422},
    {"train_runtime": 99.0, "epoch": 2.0},
]


def test_curves_split_train_and_held_out_entries():
    c = tp.curves(HISTORY)
    assert c["train"] == [(0.25, 1.0), (0.75, 0.6), (1.5, 0.4)]
    assert c["held"] == [(1.0, 0.7, 0.55), (2.0, 0.65, 0.62)]


def test_plot_and_table_use_log_numbers(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz.style import save_fig
    fig = tp.plot_loss(HISTORY, fold=0)
    assert save_fig(fig, tp.FIGURE_NAME, figures_dir=tmp_path, close=True).stat().st_size > 0
    table = tp.epoch_table_md(HISTORY, 0)
    assert "| 1 | 0.7000 | 0.5500 |" in table and "| 2 | 0.6500 | 0.6200 |" in table


def test_plot_survives_empty_history():
    import matplotlib
    matplotlib.use("Agg")
    tp.plot_loss([], fold=0)


def _report():
    y = np.array(["clean", "warning", "seeding"] * 4, dtype=object)
    p = y.copy()
    p[0] = "warning"
    from src.eval.evaluate import evaluate
    return evaluate(y, p, n=50), len(y)


def test_result_row_is_a_valid_cv_row(tmp_path):
    results = tmp_path / "results.csv"
    results.write_text("ngay,nguoi,ma,mo_ta,gia_thuyet,phien_ban_du_lieu,che_do,macro_f1,ktc95,delta_f1_p0,"
                       "f1_clean,f1_warning,f1_seeding,ghi_chu\n", encoding="utf-8")
    report, n = _report()
    row = append_result(None, path=results, **tp.result_fields(_cfg(), report, "v2"))
    assert row["che_do"] == "cv" and row["ma"] == "H6" and row["ktc95"] == ""
    assert float(row["macro_f1"]) == pytest.approx(report["macro_f1"], abs=5e-5)
    assert f"n={n}" in row["ghi_chu"] and "fold 0" in row["ghi_chu"]


def test_fold_predictions_follow_pred_format(tmp_path):
    """File dự đoán của một fold ghi/đọc được bằng src.eval.preds (#112), có đúng cột fold."""
    ids = ["r1", "r2", "r3"]
    proba = tp.softmax(np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]))
    for fmt, kind in tp.KIND_OF_FORMAT.items():
        write_preds("phobert_f0", kind, ids, proba, fold=[0, 0, 0], preds_dir=tmp_path)
    df = read_preds("phobert_f0", "oof", preds_dir=tmp_path)
    assert list(df["fold"]) == [0, 0, 0]
    assert set(tp.KIND_OF_FORMAT.values()) == {"oof", "oof_page", "oof_post"}


def test_cluster_bootstrap_ci_is_reproducible_and_wider_than_per_post():
    from src.eval.evaluate import bootstrap_ci, macro_f1
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(60), 5)                     # 60 cụm, mỗi cụm 5 tin cùng nhãn và cùng dự đoán
    base = rng.choice(["clean", "warning", "seeding"], 60)
    y = np.repeat(base, 5)
    pred = np.repeat(np.where(rng.random(60) < 0.7, base, "clean"), 5)
    lo, hi, n_cl = tp.cluster_bootstrap_ci(y, pred, clusters, n=300)
    assert n_cl == 60 and (lo, hi, n_cl) == tp.cluster_bootstrap_ci(y, pred, clusters, n=300)
    assert lo <= macro_f1(y, pred) <= hi
    plo, phi = bootstrap_ci(y, pred, n=300)
    assert hi - lo > phi - plo                                 # tin cùng cụm lặp lại nên khoảng theo cụm rộng hơn


def test_result_row_fills_ktc95_from_cluster_ci(tmp_path):
    results = tmp_path / "results.csv"
    results.write_text("ngay,nguoi,ma,mo_ta,gia_thuyet,phien_ban_du_lieu,che_do,macro_f1,ktc95,delta_f1_p0,"
                       "f1_clean,f1_warning,f1_seeding,ghi_chu\n", encoding="utf-8")
    report, _ = _report()
    row = append_result(None, path=results, **tp.result_fields(_cfg(), report, "v2", (0.6706, 0.7230, 1466)))
    assert row["ktc95"] == "0.6706-0.7230" and "theo cụm" in row["ghi_chu"] and "1466 cụm" in row["ghi_chu"]


def test_other_model_id_gets_own_out_dir_and_figure(tmp_path):
    cfg_file = tmp_path / "c.json"
    cfg_file.write_text(json.dumps({"model_id": "phobert_f0", "out_dir": "checkpoints/phobert_f0",
                                    "log_results": False}), encoding="utf-8")
    cfg = tp.load_config(cfg_file, fold=2, model_id="phobert_f2")
    assert cfg.out_dir == "checkpoints/phobert_f2"
    assert tp.load_config(cfg_file, out_dir="x").out_dir == "x"
    assert tp.figure_name("phobert_f0") == "H6_phobert_loss.png"
    assert tp.figure_name("phobert_f2") == "H6_phobert_loss_phobert_f2.png"


def test_epoch_md_keeps_handwritten_notes(tmp_path):
    f = tmp_path / "H6.md"
    f.write_text("old table\n\n## Nhận xét\n\nviết tay\n", encoding="utf-8")
    tp.write_epoch_md(f, "new table")
    out = f.read_text(encoding="utf-8")
    assert out.startswith("new table\n") and "viết tay" in out and "old table" not in out
    fresh = tmp_path / "x.md"
    tp.write_epoch_md(fresh, "t")
    assert fresh.read_text(encoding="utf-8") == "t\n"


def test_fold_files_are_gitignored_but_merged_ones_are_not():
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    def ignored(p):
        return subprocess.run(["git", "check-ignore", "-q", p], cwd=root).returncode == 0
    assert ignored("preds/phobert_lr2e5_f3/oof.csv") and not ignored("preds/phobert_lr2e5/oof.csv")


def test_other_fold_needs_new_model_id_and_no_log():
    tp.check_fold_override(0, "phobert_f0", None, None, False)                  # không đổi fold: bình thường
    tp.check_fold_override(0, "phobert_f0", 0, None, False)
    tp.check_fold_override(0, "phobert_f0", 2, "phobert_f2", True)              # đủ cả hai điều kiện
    with pytest.raises(ValueError, match="new --model-id"):
        tp.check_fold_override(0, "phobert_f0", 2, None, True)                  # quên --model-id: sẽ ghi đè fold 0
    with pytest.raises(ValueError, match="new --model-id"):
        tp.check_fold_override(0, "phobert_f0", 2, "phobert_f0", True)
    with pytest.raises(ValueError, match="--no-log"):
        tp.check_fold_override(0, "phobert_f0", 2, "phobert_f2", False)
