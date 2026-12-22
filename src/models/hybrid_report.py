"""Gộp kết quả mô hình kết hợp PhoBERT + đặc trưng rủi ro, so với PhoBERT và ghi B20 (#125, M4). Không cần torch hay GPU.

Đầu vào do `hybrid_train.py` để lại (chép từ Kaggle về): preds/<id>_f<k>/, checkpoints/<id>_f<k>/, preds/hybrid_s<seed>/val.csv,
checkpoints/hybrid_s<seed>/. Biến thể nào đủ log 5 fold thì được gộp thành preds/<id>/ và đưa vào bảng; thiếu thì ghi "chưa chạy".
Val chỉ được đọc khi đã có dự đoán val của đủ ba seed; không đọc test.

Cách so và luật kết luận theo dòng M4 của reports/progress2/registry.csv:
- CV: hiệu từng fold so với preds/phobert_lr3e5 (trung bình ± độ lệch chuẩn, không tính KTC trên CV);
- val: trung bình ± độ lệch chuẩn giữa seed, và ensemble so preds/phobert_ens bằng paired bootstrap (seed 42 so preds/phobert là phụ);
- đối chứng (M4-ctl) và PhoBERT chạy lại (M3r) chỉ để diễn giải: không đổi luật, nhưng mức tăng không được quy cho đặc
  trưng khi bản đủ − đối chứng không dương ở ít nhất 4/5 fold;
- chỉ viết "bổ sung giá trị" khi hiệu CV dương ở ít nhất 4/5 fold VÀ KTC 95% của hiệu ensemble trên val nằm hoàn toàn trên 0.

    python -m src.models.hybrid_report                             # gộp, ghi B20_hybrid.md (không ghi results.csv)
    python -m src.models.hybrid_report --log full nomissing val    # thêm dòng results.csv; dòng đã có thì bỏ qua
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import LABELS
from src.eval.evaluate import append_result, evaluate, paired_bootstrap
from src.eval.preds import FORMAT_OF, N_FOLDS, PREDS_DIR, PROB_COLS, predicted_labels, read_preds, write_preds
from src.models import hybrid
from src.models.hybrid_train import (ABLATIONS, CONTROL, DEFAULT_CONFIG, DEFAULT_SEEDS, ENSEMBLE_ID, FINAL_ID, VARIANTS,
                                     make_config, seed_id)
from src.models.phobert_cv import (check_last_epoch, epoch_curve, fmt_lr, fold_id, fold_scores, load_fold_logs,
                                   mean_curve, merge_folds, summarize, train_seconds)
from src.models.phobert_final import CV_CONFIG_ID, summarize_seeds, val_scores
from src.models.phobert_final import ENSEMBLE_ID as BASE_ENSEMBLE_ID
from src.models.phobert_final import FINAL_ID as BASE_SEED_ID

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS_DIR = ROOT / "checkpoints"
M3_CONFIG = ROOT / "configs" / "phobert_cv_lr3e5.json"
FIGURES_DIR = ROOT / "reports" / "progress2" / "figures"
RESULTS_CSV = ROOT / "reports" / "progress1" / "results.csv"
B20_NAME = "B20_hybrid.md"
RERUN_ID = "phobert_lr3e5_rerun"              # PhoBERT M3 chạy lại cùng phiên với mô hình kết hợp (registry M3r)
REPRESENTATIVE_SEED = 42                     # preds/hybrid/val.csv, cùng seed với oof.csv (như PhoBERT)
MIN_POSITIVE_FOLDS = 4                       # luật kết luận (registry M4)
CV_PREDICTION = (-0.01, 0.015)               # dự đoán đã đăng ký cho hiệu CV (bản đủ − PhoBERT)
ABLATION_PREDICTION = 0.01                   # dự đoán: bỏ một nhóm đổi Macro F1 CV dưới mức này
CONTROL_PREDICTION = 0.01                    # dự đoán M4-ctl: đối chứng lệch PhoBERT không quá mức này
RERUN_PREDICTION = (0.01, 0.02)              # dự đoán M3r: trung bình lệch lần gốc, từng fold lệch lần gốc
REGISTERED_KEYS = ("lr", "epochs", "batch_size", "max_len", "seed", "fp16", "hidden", "dropout", "weight_decay",
                   "warmup_ratio", "single_gpu", "debug_rows")


def variant_label(variant: str) -> str:
    if variant == CONTROL:
        return "đối chứng, mọi đặc trưng bằng 0"
    dropped = VARIANTS[variant][2]
    return "đủ 4 nhóm" if dropped is None else f"bỏ nhóm {dropped}"


def check_registered(cfg: dict, variant: str, where: str, config_path: Path = DEFAULT_CONFIG, skip=()) -> None:
    """Lần chạy phải đúng cấu hình đã đăng ký (configs/hybrid.json) và đúng nhóm đặc trưng của biến thể."""
    ref = make_config(config_path, variant)
    bad = [k for k in REGISTERED_KEYS if k not in skip and cfg.get(k) != getattr(ref, k)]
    if cfg.get("variant") != variant:            # bản đủ và đối chứng có cùng nhóm, chỉ khác ở đây
        bad.append("variant")
    if tuple(cfg.get("groups", ())) != ref.groups:
        bad.append("groups")
    if bad:
        raise ValueError(f"{where}: run differs from the registered config in {bad}")


# ---------------------------------------------------------------- CV

def finished_folds(model_id: str, checkpoints_dir: Path) -> list[int]:
    return [k for k in range(N_FOLDS) if (Path(checkpoints_dir) / fold_id(model_id, k) / "train_log.json").exists()]


def load_variant(variant: str, train: pd.DataFrame, preds_dir: Path = PREDS_DIR,
                 checkpoints_dir: Path = CHECKPOINTS_DIR, config_path: Path = DEFAULT_CONFIG) -> dict:
    """Gộp 5 fold của một biến thể; trả điểm từng fold ở mọi dạng đầu vào, đường epoch, thời gian, số đặc trưng."""
    model_id, groups, _ = VARIANTS[variant]
    logs = load_fold_logs(model_id, checkpoints_dir)
    cfg = logs[0]["config"]
    check_registered(cfg, variant, model_id, config_path)
    kinds = hybrid.kinds_for(groups)
    oof = merge_folds(model_id, train, kinds=kinds, preds_dir=preds_dir)
    scores = {kind: fold_scores(oof[kind], train) for kind in kinds}
    curves = {k: epoch_curve(logs[k]["log_history"]) for k in range(N_FOLDS)}
    metrics = {}
    for k in range(N_FOLDS):
        f1 = scores["oof"].loc[k, "macro_f1"]
        if not check_last_epoch(curves[k], f1):
            raise ValueError(f"{model_id} fold {k}: log says {curves[k][max(curves[k])]:.4f} at the last epoch "
                             f"but oof.csv gives {f1:.4f}")
        path = Path(checkpoints_dir) / fold_id(model_id, k) / "metrics.json"
        metrics[k] = json.loads(path.read_text(encoding="utf-8"))
        if abs(metrics[k]["macro_f1"] - f1) > 2e-3:
            raise ValueError(f"{model_id} fold {k}: metrics.json F1 {metrics[k]['macro_f1']:.4f} != oof.csv {f1:.4f}")
    n_features = {m["n_features"] for m in metrics.values()}
    if len(n_features) != 1:
        raise ValueError(f"{model_id}: folds have different feature counts {sorted(n_features)}")
    return {"variant": variant, "model_id": model_id, "cfg": cfg, "scores": scores,
            "summary": summarize(scores["oof"]), "curve": mean_curve(curves), "n_features": n_features.pop(),
            "seconds": {k: train_seconds(logs[k]["log_history"]) for k in range(N_FOLDS)}}


def base_scores(train: pd.DataFrame, kinds, preds_dir: Path = PREDS_DIR) -> dict[str, pd.DataFrame]:
    """Điểm từng fold của PhoBERT đã chọn (M3), đọc từ preds/phobert_lr3e5/."""
    ids = train["recruitment_id"].astype(str)
    folds = pd.Series(train["fold"].to_numpy(), index=ids)
    return {k: fold_scores(read_preds(CV_CONFIG_ID, k, ids, folds, preds_dir), train) for k in kinds}


def load_rerun(train: pd.DataFrame, preds_dir: Path = PREDS_DIR, checkpoints_dir: Path = CHECKPOINTS_DIR) -> pd.DataFrame | None:
    """Điểm từng fold của PhoBERT chạy lại (M3r); None nếu chưa đủ 5 fold. Cấu hình phải trùng M3."""
    if len(finished_folds(RERUN_ID, checkpoints_dir)) != N_FOLDS:
        return None
    from src.models.train_phobert import load_config

    ref, cfg = load_config(M3_CONFIG), load_fold_logs(RERUN_ID, checkpoints_dir)[0]["config"]
    keys = [k for k in REGISTERED_KEYS if hasattr(ref, k)]
    bad = [k for k in keys if cfg.get(k) != getattr(ref, k)]
    if bad:
        raise ValueError(f"{RERUN_ID}: run differs from the M3 config in {bad}")
    return fold_scores(merge_folds(RERUN_ID, train, kinds=("oof",), preds_dir=preds_dir)["oof"], train)


def fold_diff(new: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Hiệu Macro F1 từng fold (new − base): giá trị, trung bình, độ lệch chuẩn (ddof = 1), số fold dương."""
    if list(new.index) != list(base.index) or list(new["n"]) != list(base["n"]):
        raise ValueError("the two models were not scored on the same folds")
    d = new["macro_f1"] - base["macro_f1"]
    return {"folds": [float(v) for v in d], "mean": float(d.mean()), "std": float(d.std(ddof=1)),
            "positive": int((d > 0).sum())}


# ---------------------------------------------------------------- val

def val_report(seeds, preds_dir: Path = PREDS_DIR, checkpoints_dir: Path = CHECKPOINTS_DIR,
               splits_dir: str | None = None, config_path: Path = DEFAULT_CONFIG) -> dict | None:
    """Điểm val từ file dự đoán đã ghi. None nếu chưa seed nào có val.csv (khi đó không đọc val).

    Ghi preds/hybrid_ens/val.csv (trung bình xác suất) và preds/hybrid/val.csv (seed 42).
    """
    have = [s for s in seeds if (Path(preds_dir) / seed_id(s) / "val.csv").exists()]
    if not have:
        return None
    if len(have) != len(seeds):
        raise ValueError(f"val predictions exist only for seeds {have}; need all of {list(seeds)}")
    from src.data.split import load_data

    val = load_data("val", splits_dir=splits_dir)
    ids, y = val["recruitment_id"], val["label"].to_numpy()
    preds, scores, hashes, seconds = {}, {}, {}, {}
    for s in seeds:
        preds[s] = read_preds(seed_id(s), "val", expected_ids=ids, preds_dir=preds_dir)
        scores[s] = val_scores(ids, val["label"], preds[s])
        d = Path(checkpoints_dir) / seed_id(s)
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        cfg = json.loads((d / "train_log.json").read_text(encoding="utf-8"))["config"]
        check_registered(cfg, "full", seed_id(s), config_path, skip=("seed",))
        if cfg["seed"] != s:
            raise ValueError(f"{seed_id(s)}: trained with seed {cfg['seed']}")
        if "val_macro_f1" in m and abs(m["val_macro_f1"] - scores[s]["macro_f1"]) > 2e-3:
            raise ValueError(f"seed {s}: metrics.json F1 {m['val_macro_f1']:.4f} != F1 from val.csv "
                             f"{scores[s]['macro_f1']:.4f}")
        hashes[s], seconds[s] = m["sha256"], m["train_seconds"]

    proba = np.mean([preds[s].set_index("recruitment_id").loc[ids.astype(str), list(PROB_COLS)].to_numpy(dtype=float)
                     for s in seeds], axis=0)
    write_preds(ENSEMBLE_ID, "val", ids, proba, preds_dir=preds_dir)
    ens = read_preds(ENSEMBLE_ID, "val", expected_ids=ids, preds_dir=preds_dir)
    rep = preds[REPRESENTATIVE_SEED]
    write_preds(FINAL_ID, "val", rep["recruitment_id"], rep[list(PROB_COLS)].to_numpy(dtype=float), preds_dir=preds_dir)

    def labels_of(model_id):
        return predicted_labels(read_preds(model_id, "val", expected_ids=ids, preds_dir=preds_dir)
                                .set_index("recruitment_id").loc[ids.astype(str)].reset_index())

    ens_pred, base_ens, base_seed = predicted_labels(ens), labels_of(BASE_ENSEMBLE_ID), labels_of(BASE_SEED_ID)
    return {"scores": scores, "summary": summarize_seeds(scores), "hashes": hashes, "seconds": seconds,
            "ens": evaluate(y, ens_pred), "base_ens": evaluate(y, base_ens), "base_seed": evaluate(y, base_seed),
            "paired": paired_bootstrap(y, base_ens, ens_pred),
            "paired_seed": paired_bootstrap(y, base_seed, labels_of(seed_id(REPRESENTATIVE_SEED)))}


# ---------------------------------------------------------------- kết luận theo luật đã đăng ký

def verdict(cv: dict | None, val: dict | None, control: dict | None = None) -> str:
    """Câu kết luận RQ2. cv = fold_diff(bản đủ, PhoBERT); val = val_report(...); control = fold_diff(bản đủ, đối chứng).

    Luật M4 chỉ dùng cv và val. Đối chứng quyết định mức tăng (nếu có) có được quy cho đặc trưng hay không (M4-ctl).
    """
    if cv is None:
        return "Chưa kết luận: bản đủ đặc trưng chưa chạy CV."
    cv_ok = cv["positive"] >= MIN_POSITIVE_FOLDS
    cv_text = f"hiệu CV dương ở {cv['positive']}/{N_FOLDS} fold (cần ít nhất {MIN_POSITIVE_FOLDS})"
    if val is None:
        return (f"Chưa kết luận: {cv_text}; chưa có dự đoán val." if cv_ok else
                f"Điều kiện CV không đạt ({cv_text}) nên không viết đặc trưng rủi ro bổ sung giá trị; val chưa có.")
    val_ok = val["paired"]["ci_low"] > 0
    val_text = (f"KTC 95% của hiệu ensemble trên val [{val['paired']['ci_low']:+.4f}; {val['paired']['ci_high']:+.4f}] "
                + ("nằm hoàn toàn trên 0" if val_ok else "không nằm hoàn toàn trên 0"))
    if cv_ok and val_ok:
        head = f"Đạt cả hai điều kiện ({cv_text}; {val_text})"
        if control is None:
            return f"{head}: mô hình kết hợp tốt hơn PhoBERT, nhưng chưa có đối chứng nên chưa quy mức tăng cho đặc trưng rủi ro."
        ctl = f"bản đủ − đối chứng {control['mean']:+.4f}, dương {control['positive']}/{N_FOLDS} fold"
        if control["positive"] < MIN_POSITIVE_FOLDS:
            return (f"{head}: mô hình kết hợp tốt hơn PhoBERT, nhưng không quy mức tăng cho đặc trưng rủi ro ({ctl}); "
                    "đầu phân loại khác nhau có thể giải thích chênh lệch này.")
        return f"{head}, và đối chứng ủng hộ ({ctl}): đặc trưng rủi ro bổ sung giá trị cho PhoBERT."
    return f"Không đạt đủ hai điều kiện ({cv_text}; {val_text}) nên không viết đặc trưng rủi ro bổ sung giá trị."


def _yes(ok: bool) -> str:
    return "đúng" if ok else "sai"


def prediction_lines(cv: dict | None, val: dict | None, ablations: dict[str, dict], control: dict | None = None,
                     control_base: dict | None = None, rerun: dict | None = None) -> list[str]:
    """Đối chiếu các dự đoán đã đăng ký (M4, M4-ctl, M3r); phần chưa chạy ghi rõ."""
    lo, hi = CV_PREDICTION
    out = [f"- Hiệu CV trong [{lo:+.3f}; {hi:+.3f}]: " +
           (f"{_yes(lo <= cv['mean'] <= hi)} ({cv['mean']:+.4f})." if cv else "chưa có.")]
    if val:
        d = val["paired"]
        out.append(f"- KTC val của hiệu ensemble chứa 0: {_yes(d['ci_low'] <= 0 <= d['ci_high'])} "
                   f"([{d['ci_low']:+.4f}; {d['ci_high']:+.4f}]).")
    else:
        out.append("- KTC val của hiệu ensemble chứa 0: chưa có.")
    for variant in ABLATIONS:
        d = ablations.get(variant)
        out.append(f"- {variant_label(variant).capitalize()} đổi Macro F1 CV dưới {ABLATION_PREDICTION:g}: " +
                   (f"{_yes(abs(d['mean']) < ABLATION_PREDICTION)} ({d['mean']:+.4f})." if d else "chưa chạy."))
    out.append(f"- M4-ctl, bản đủ − đối chứng trong [{lo:+.3f}; {hi:+.3f}]: " +
               (f"{_yes(lo <= control['mean'] <= hi)} ({control['mean']:+.4f})." if control else "chưa chạy."))
    out.append(f"- M4-ctl, đối chứng lệch PhoBERT (M3) không quá {CONTROL_PREDICTION:g}: " +
               (f"{_yes(abs(control_base['mean']) <= CONTROL_PREDICTION)} ({control_base['mean']:+.4f})."
                if control_base else "chưa chạy."))
    mean_max, fold_max = RERUN_PREDICTION
    out.append(f"- M3r, PhoBERT chạy lại lệch lần gốc không quá {mean_max:g} (trung bình) và {fold_max:g} (từng fold): " +
               (f"{_yes(abs(rerun['mean']) <= mean_max and max(map(abs, rerun['folds'])) <= fold_max)} "
                f"({rerun['mean']:+.4f}; lớn nhất {max(map(abs, rerun['folds'])):.4f})." if rerun else "chưa chạy."))
    return out


# ---------------------------------------------------------------- B20

def _fold_header(first: str, extra: list[str]) -> list[str]:
    cols = [first] + [f"Fold {k}" for k in range(N_FOLDS)] + extra
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]


def _score_row(name: str, scores: pd.DataFrame) -> str:
    s = summarize(scores)
    return (f"| {name} | " + " | ".join(f"{v:.4f}" for v in scores["macro_f1"]) + f" | {s['mean']:.4f} ± {s['std']:.4f} | "
            + " | ".join(f"{s[f'f1_{c}']:.4f}" for c in LABELS) + " |")


def _diff_row(name: str, d: dict) -> str:
    return (f"| {name} | " + " | ".join(f"{v:+.4f}" for v in d["folds"]) +
            f" | {d['mean']:+.4f} ± {d['std']:.4f} | {d['positive']}/{N_FOLDS} |")


def notes(runs: dict, base: dict, cv: dict | None, ablations: dict, val: dict | None) -> list[str]:
    """2-3 câu nhận xét, mọi con số lấy từ dữ liệu."""
    out = []
    if cv:
        full = runs["full"]["summary"]
        base_s = summarize(base["oof"])
        out.append(f"- CV: bản đủ đặc trưng {full['mean']:.4f} so với PhoBERT {base_s['mean']:.4f}, hiệu từng fold "
                   f"{cv['mean']:+.4f} ± {cv['std']:.4f}, dương {cv['positive']}/{N_FOLDS} fold; độ lệch chuẩn giữa fold của "
                   f"PhoBERT là {base_s['std']:.4f}, "
                   + ("lớn hơn độ lớn của hiệu." if base_s["std"] > abs(cv["mean"]) else "không lớn hơn độ lớn của hiệu."))
    if val:
        d, sm = val["paired"], val["summary"]
        out.append(f"- Val: ensemble kết hợp {val['ens']['macro_f1']:.4f}, ensemble PhoBERT "
                   f"{val['base_ens']['macro_f1']:.4f}, Δ {d['delta']:+.4f} [{d['ci_low']:+.4f}; {d['ci_high']:+.4f}]; "
                   f"ba seed {sm['macro_f1']:.4f} ± {sm['macro_f1_std']:.4f}.")
    if ablations:
        worst = max(ablations, key=lambda v: abs(ablations[v]["mean"]))
        out.append(f"- Ablation ({len(ablations)}/{len(ABLATIONS)} biến thể đã chạy): thay đổi lớn nhất là "
                   f"{variant_label(worst)}, {ablations[worst]['mean']:+.4f} ± {ablations[worst]['std']:.4f} so với bản đủ. "
                   "Khi chọn mô hình ở G2, hiệu cỡ này phải đọc cùng độ lệch giữa fold.")
    elif cv:
        out.append("- Ablation chưa chạy.")
    return out


def b20_markdown(runs: dict, base: dict, val: dict | None, gpu: str, rerun: pd.DataFrame | None = None) -> str:
    """runs = {variant: load_variant(...)}; base = base_scores(...). Số đều tính từ dữ liệu truyền vào."""
    cv = fold_diff(runs["full"]["scores"]["oof"], base["oof"]) if "full" in runs else None
    ablations = ({v: fold_diff(r["scores"]["oof"], runs["full"]["scores"]["oof"])
                  for v, r in runs.items() if v in ABLATIONS} if "full" in runs else {})
    oof = {v: r["scores"]["oof"] for v, r in runs.items()}
    control = fold_diff(oof["full"], oof[CONTROL]) if "full" in oof and CONTROL in oof else None
    control_base = fold_diff(oof[CONTROL], base["oof"]) if CONTROL in oof else None
    rerun_base = fold_diff(rerun, base["oof"]) if rerun is not None else None
    lines = ["# B20: PhoBERT + đặc trưng rủi ro (#125, M4)", "",
             "Vector ẩn của token `<s>` ghép với đặc trưng rủi ro rồi qua MLP; encoder fine-tune cùng đầu phân loại. "
             "Đặc trưng fit trong phần train của từng fold. CV trên train (5 fold theo cụm, cùng fold với PhoBERT M3); "
             "val đọc một lần sau khi huấn luyện xong cả ba seed; không đọc test. Giả thuyết và luật kết luận: dòng M4 "
             "của `reports/progress2/registry.csv`.", "",
             "## Tham số", "",
             "| Biến thể | model_id | Số đặc trưng | lr | Epoch | Batch | `max_len` | Seed | fp16 | MLP | Dropout |",
             "|" + "---|" * 11]
    for v, r in runs.items():
        c = r["cfg"]
        lines.append(f"| {variant_label(v)} | `{r['model_id']}` | {r['n_features']} | {fmt_lr(c['lr'])} | {c['epochs']} | "
                     f"{c['batch_size']} | {c['max_len']} | {c['seed']} | {c['fp16']} | {c['hidden']} | {c['dropout']:g} |")
    missing = [variant_label(v) for v in VARIANTS if v not in runs]
    lines += ["", f"Encoder `vinai/phobert-base`, GPU: {gpu}. Phiên bản thư viện: `docs/reproduce.md`, bước 4." + (f" Chưa chạy: {', '.join(missing)}." if missing else ""),
              "", "## Thời gian huấn luyện (phút, mỗi fold)", "", *_fold_header("Biến thể", ["Tổng"])]
    for v, r in runs.items():
        s = [r["seconds"][k] / 60 for k in range(N_FOLDS)]
        lines.append(f"| {variant_label(v)} | " + " | ".join(f"{x:.1f}" for x in s) + f" | {sum(s):.1f} |")
    epochs = sorted({e for r in runs.values() for e in r["curve"].index})
    lines += ["", "## Macro F1 theo epoch (trung bình 5 fold)", "",
              "| Biến thể | " + " | ".join(f"Epoch {e}" for e in epochs) + " |", "|" + "---|" * (len(epochs) + 1)]
    for v, r in runs.items():
        lines.append(f"| {variant_label(v)} | " + " | ".join(f"{r['curve'].loc[e, 'mean']:.4f}" for e in epochs) + " |")

    header = _fold_header("Mô hình", ["Trung bình ± std", "F1 clean", "F1 warning", "F1 seeding"])
    lines += ["", "## CV: Macro F1 từng fold (dạng structured, tính từ `oof.csv`)", "", *header,
              _score_row("PhoBERT (M3)", base["oof"])]
    lines += [_score_row(f"Kết hợp, {variant_label(v)}", r["scores"]["oof"]) for v, r in runs.items()]
    lines += ["", "## CV: hiệu từng fold so với PhoBERT (không tính KTC trên CV)", "",
              *_fold_header("Kết hợp − PhoBERT", ["Trung bình ± std", "Fold dương"])]
    lines += [_diff_row(variant_label(v), fold_diff(r["scores"]["oof"], base["oof"])) for v, r in runs.items()]
    if ablations:
        lines += ["", "## Ablation: bỏ từng nhóm so với bản đủ", "",
                  *_fold_header("Biến thể − bản đủ", ["Trung bình ± std", "Fold dương"])]
        lines += [_diff_row(variant_label(v), d) for v, d in ablations.items()]
    if control:
        lines += ["", "## Đối chứng cùng kiến trúc: bản đủ − bản có mọi đặc trưng bằng 0 (registry M4-ctl)", "",
                  *_fold_header("Hiệu", ["Trung bình ± std", "Fold dương"]),
                  _diff_row("bản đủ − đối chứng", control)]
    if rerun is not None:
        lines += ["", "## PhoBERT chạy lại cùng phiên (registry M3r; chỉ để đo nhiễu, không thay mốc so sánh)", "",
                  *header, _score_row("PhoBERT (M3r)", rerun), "", *_fold_header("Hiệu", ["Trung bình ± std", "Fold dương"]),
                  _diff_row("M3r − M3 (cùng cấu hình, cùng seed)", rerun_base)]
        lines += [_diff_row(f"{variant_label(v)} − M3r", fold_diff(oof[v], rerun)) for v in ("full", CONTROL) if v in oof]
        if cv and (cv["positive"] >= MIN_POSITIVE_FOLDS) != (fold_diff(oof["full"], rerun)["positive"] >= MIN_POSITIVE_FOLDS):
            lines += ["", "Số fold dương qua mốc 4/5 với một lần chạy PhoBERT nhưng không qua với lần kia: kết quả CV nhạy với "
                          "việc chạy lại."]
    secondary = [k for k in runs.get("nomissing", {}).get("scores", {}) if k != "oof" and k in base]
    if secondary:
        lines += ["", "## Dạng page và post (bản bỏ cờ thiếu trường; thăm dò, ngoài luật kết luận)", "",
                  *_fold_header("Dạng: mô hình", ["Trung bình ± std", "F1 clean", "F1 warning", "F1 seeding"])]
        for k in secondary:
            lines.append(_score_row(f"{FORMAT_OF[k]}: PhoBERT", base[k]))
            lines.append(_score_row(f"{FORMAT_OF[k]}: kết hợp", runs["nomissing"]["scores"][k]))
        lines += ["", *_fold_header("Kết hợp − PhoBERT", ["Trung bình ± std", "Fold dương"])]
        lines += [_diff_row(FORMAT_OF[k], fold_diff(runs["nomissing"]["scores"][k], base[k])) for k in secondary]

    lines += ["", "## Val (ba seed, đọc một lần)", ""]
    if val:
        sm, e, d, d42 = val["summary"], val["ens"], val["paired"], val["paired_seed"]
        lines += ["| Seed | Macro F1 val | F1 clean | F1 warning | F1 seeding | Huấn luyện (phút) | SHA-256 trọng số |",
                  "|" + "---|" * 7]
        lines += [f"| {s} | {sc['macro_f1']:.4f} | {sc['f1_clean']:.4f} | {sc['f1_warning']:.4f} | "
                  f"{sc['f1_seeding']:.4f} | {val['seconds'][s] / 60:.1f} | `{val['hashes'][s]}` |"
                  for s, sc in val["scores"].items()]
        lines += ["", f"Trung bình ba seed: **{sm['macro_f1']:.4f} ± {sm['macro_f1_std']:.4f}** (ddof = 1).", "",
                  "| So sánh trên val | Macro F1 kết hợp (KTC 95%) | Macro F1 PhoBERT (KTC 95%) | Δ | KTC 95% của Δ |",
                  "|---|---|---|---|---|",
                  f"| Ensemble ba seed (`{ENSEMBLE_ID}` − `{BASE_ENSEMBLE_ID}`), số chính | {e['macro_f1']:.4f} "
                  f"[{e['ci_low']:.4f}; {e['ci_high']:.4f}] | {val['base_ens']['macro_f1']:.4f} "
                  f"[{val['base_ens']['ci_low']:.4f}; {val['base_ens']['ci_high']:.4f}] | {d['delta']:+.4f} | "
                  f"[{d['ci_low']:+.4f}; {d['ci_high']:+.4f}] |",
                  f"| Seed {REPRESENTATIVE_SEED} (`{FINAL_ID}` − `{BASE_SEED_ID}`), phụ | "
                  f"{val['scores'][REPRESENTATIVE_SEED]['macro_f1']:.4f} | {val['base_seed']['macro_f1']:.4f} "
                  f"[{val['base_seed']['ci_low']:.4f}; {val['base_seed']['ci_high']:.4f}] | {d42['delta']:+.4f} | "
                  f"[{d42['ci_low']:+.4f}; {d42['ci_high']:+.4f}] |", "",
                  f"F1 từng lớp của ensemble: clean {e['f1_clean']:.4f}, warning {e['f1_warning']:.4f}, "
                  f"seeding {e['f1_seeding']:.4f}."]
    else:
        lines.append("Chưa chạy.")

    lines += ["", "## Kết luận", "", verdict(cv, val, control), "", "## Đối chiếu dự đoán đã đăng ký", "",
              *prediction_lines(cv, val, ablations, control, control_base, rerun_base), "", "## Hạn chế", "",
              "- Đầu phân loại là MLP một lớp ẩn, khác đầu phân loại của PhoBERT, nên hiệu số không chỉ do đặc trưng.",
              "- Bản bỏ nhóm cờ thiếu trường vẫn còn `salary_unreadable`, và PhoBERT vẫn đọc \"(trống)\" trong văn bản: "
              "tín hiệu thiếu trường không bị bỏ hoàn toàn.",
              "- Ở dạng post không có trường lương nên nhóm lương lệch xa phân phối lúc huấn luyện (mọi tin coi như "
              "không ghi lương).",
              "- Nếu hiệu thật bằng 0, xác suất có ít nhất 4/5 fold dương chỉ do ngẫu nhiên vẫn là 6/32 (18,8%), nên điều kiện CV "
              "tự nó là bằng chứng yếu. KTC trên val lấy mẫu lại theo tin, không gồm nhiễu do huấn luyện; đối chứng không có số val.",
              "- Các mẫu từ khóa rủi ro được soạn sau khi xem toàn bộ train, không soạn lại theo fold: có thể làm CV của các "
              "bản dùng đặc trưng cao hơn một chút; val không bị ảnh hưởng.",
              "- CV chỉ có 5 fold và không có KTC; val 1.000 tin có nhiễu lớn; số epoch cố định theo M3, không dò lại.",
              "", "## Nhận xét", "", *notes(runs, base, cv, ablations, val)]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- results.csv

def cv_row(run: dict, base: dict, full: dict | None, data_version: str) -> dict:
    cfg, scores, s = run["cfg"], run["scores"]["oof"], run["summary"]
    d = fold_diff(scores, base["oof"])
    note = (f"OOF 5 fold theo cột fold của {data_version}, epoch cuối; lr {fmt_lr(cfg['lr'])}, {cfg['epochs']} epoch, "
            f"batch {cfg['batch_size']}, max_len {cfg['max_len']}, seed {cfg['seed']}; {run['n_features']} đặc trưng; "
            f"std {s['std']:.4f}; folds " + " ".join(f"{v:.4f}" for v in scores["macro_f1"]) +
            f"; delta vs PhoBERT ({CV_CONFIG_ID}) theo fold {d['mean']:+.4f} ± {d['std']:.4f}, dương {d['positive']}/5")
    if full and run["variant"] != "full":
        a = fold_diff(scores, full["scores"]["oof"])
        note += f"; delta vs bản đủ {a['mean']:+.4f} ± {a['std']:.4f}"
    nguoi, ma, gia_thuyet = cfg["nguoi"], cfg["ma"], cfg["gia_thuyet"]
    if run["variant"] == CONTROL:
        nguoi, ma = "Phước", "M4-ctl"
        gia_thuyet = "Bản đủ đặc trưng và đối chứng có mọi đặc trưng bằng 0 cho Macro F1 CV gần nhau (registry M4-ctl)"
    return dict(nguoi=nguoi, ma=ma, gia_thuyet=gia_thuyet, phien_ban_du_lieu=data_version,
                che_do="cv", mo_ta=f"PhoBERT + đặc trưng rủi ro ({variant_label(run['variant'])}), lr {fmt_lr(cfg['lr'])}, "
                                   f"{cfg['epochs']} epoch, CV 5 fold",
                macro_f1=f"{s['mean']:.4f}", **{f"f1_{c}": f"{s[f'f1_{c}']:.4f}" for c in LABELS}, ghi_chu=note)


def val_rows(val: dict, data_version: str, config_path: Path = DEFAULT_CONFIG) -> list[dict]:
    """Hai dòng val như M3v: trung bình ba seed (ktc95 n/a) và ensemble (KTC bootstrap, Δ so ensemble PhoBERT)."""
    cfg = make_config(config_path, "full")
    sm, e, d, d42 = val["summary"], val["ens"], val["paired"], val["paired_seed"]
    common = dict(nguoi=cfg.nguoi, ma=cfg.ma, gia_thuyet=cfg.gia_thuyet, phien_ban_du_lieu=data_version, che_do="val")
    head = f"PhoBERT + đặc trưng rủi ro, lr {fmt_lr(cfg.lr)}, {cfg.epochs} epoch, train toàn bộ"
    mean_row = dict(**common, mo_ta=f"{head}, {sm['n_seeds']} seed (trung bình)",
                    macro_f1=f"{sm['macro_f1']:.4f}", ktc95="n/a",
                    **{f"f1_{c}": f"{sm[f'f1_{c}']:.4f}" for c in LABELS},
                    ghi_chu=(f"std giữa seed {sm['macro_f1_std']:.4f}; ktc95 n/a: KTC tính cho ensemble (dòng kế); "
                             f"seed {REPRESENTATIVE_SEED} vs {BASE_SEED_ID} (phụ): delta {d42['delta']:+.4f}, "
                             f"95% CI [{d42['ci_low']:+.4f}, {d42['ci_high']:+.4f}]"))
    ens_row = dict(**common, mo_ta=f"{head}, ensemble {sm['n_seeds']} seed (trung bình xác suất; model_id {ENSEMBLE_ID})",
                   macro_f1=f"{e['macro_f1']:.4f}", ktc95=f"{e['ci_low']:.4f}-{e['ci_high']:.4f}",
                   **{f"f1_{c}": f"{e[f'f1_{c}']:.4f}" for c in LABELS},
                   ghi_chu=(f"ktc95 là KTC 95% bootstrap theo tin của ensemble; delta vs {BASE_ENSEMBLE_ID} "
                            f"{d['delta']:+.4f}, 95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"))
    return [mean_row, ens_row]


def log_rows(rows: list[dict], results: Path = RESULTS_CSV) -> list[dict]:
    """Ghi các dòng chưa có (khóa: ma, che_do, mo_ta); trả về các dòng đã ghi."""
    with open(results, encoding="utf-8") as f:
        seen = {(r["ma"], r["che_do"], r["mo_ta"]) for r in csv.DictReader(f)}
    written = []
    for row in rows:
        if (row["ma"], row["che_do"], row["mo_ta"]) in seen:
            print(f"results.csv already has: {row['che_do']} {row['mo_ta']} (not written again)", flush=True)
            continue
        written.append(append_result(None, path=results, **row))
    return written


# ---------------------------------------------------------------- dòng lệnh

def build(log=(), seeds=DEFAULT_SEEDS, gpu: str = "Kaggle T4, 1 GPU", splits_dir: str | None = None,
          preds_dir: Path = PREDS_DIR, checkpoints_dir: Path = CHECKPOINTS_DIR, figures_dir: Path = FIGURES_DIR,
          results: Path = RESULTS_CSV) -> dict:
    from src.data.split import VERSION, load_data

    train = load_data("train", splits_dir=splits_dir)
    runs = {}
    for variant, (model_id, _, _) in VARIANTS.items():
        done = finished_folds(model_id, checkpoints_dir)
        if len(done) == N_FOLDS:
            runs[variant] = load_variant(variant, train, preds_dir, checkpoints_dir)
        elif done:
            print(f"{variant}: only folds {done} finished; left out", flush=True)
    if not runs:
        raise SystemExit(f"no variant has all {N_FOLDS} folds under {checkpoints_dir}")
    kinds = sorted({k for r in runs.values() for k in r["scores"]})
    base = base_scores(train, kinds, preds_dir)
    rerun = load_rerun(train, preds_dir, checkpoints_dir)
    val = val_report(seeds, preds_dir, checkpoints_dir, splits_dir)

    unavailable = [x for x in log if (x == "val" and val is None) or (x != "val" and x not in runs)]
    if unavailable:
        raise SystemExit(f"cannot log {unavailable}: those runs are not finished")

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    (figures_dir / B20_NAME).write_text(b20_markdown(runs, base, val, gpu, rerun), encoding="utf-8")
    print(f"wrote {figures_dir / B20_NAME}", flush=True)

    rows = [cv_row(runs[v], base, runs.get("full"), VERSION) for v in runs if v in log]
    if "val" in log:
        rows += val_rows(val, VERSION)
    for row in log_rows(rows, results) if rows else []:
        print("results.csv:", row, flush=True)
    return {"runs": runs, "base": base, "val": val}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Merge hybrid folds, compare with PhoBERT and write B20 (#125).")
    ap.add_argument("--log", nargs="+", default=[], choices=[*VARIANTS, "val"],
                    help="append results.csv rows for these CV variants and/or val; existing rows are skipped")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    ap.add_argument("--gpu", default="Kaggle T4, 1 GPU")
    ap.add_argument("--splits-dir", default=None)
    ap.add_argument("--preds-dir", type=Path, default=PREDS_DIR)
    ap.add_argument("--checkpoints-dir", type=Path, default=CHECKPOINTS_DIR)
    ap.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    ap.add_argument("--results", type=Path, default=RESULTS_CSV)
    a = ap.parse_args(argv)
    out = build(a.log, tuple(a.seeds), a.gpu, a.splits_dir, a.preds_dir, a.checkpoints_dir, a.figures_dir, a.results)
    for v, r in out["runs"].items():
        d = fold_diff(r["scores"]["oof"], out["base"]["oof"])
        print(f"{v}: CV {r['summary']['mean']:.4f} ± {r['summary']['std']:.4f}; vs PhoBERT {d['mean']:+.4f} "
              f"± {d['std']:.4f} ({d['positive']}/{N_FOLDS} folds positive)")
    if out["val"]:
        d = out["val"]["paired"]
        print(f"val ensemble {out['val']['ens']['macro_f1']:.4f}; vs PhoBERT ensemble {d['delta']:+.4f} "
              f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
