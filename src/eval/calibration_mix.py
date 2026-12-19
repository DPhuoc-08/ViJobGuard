"""P1-mix (#217): nhiệt độ T và ngưỡng rà soát τ cho mô hình của app `b8_lr_mix`.

Cùng phương pháp với P1 (src.eval.calibration), khác ở dữ liệu chọn: app nhận văn bản tự do nên T, τ chọn trên OOF
gộp hai dạng của app (page và post, mỗi tin góp một dòng mỗi dạng), không phải dạng có cấu trúc.
Giao thức: reports/final/notes/P1_mix_protocol.md. Cần dòng ma=P1-mix đã commit trong registry.csv.

1. Chọn, chỉ đọc oof_page và oof_post:
       python -m src.eval.calibration_mix select
   Nối thêm một mục vào cuối p1_thresholds.yaml (phần cũ giữ nguyên từng byte), ghi P1_mix_select.md.
   **Commit hai file này trước bước 2.** H14, H15 và P1_select.md của ba mô hình cũ không bị đụng tới.
2. Đánh giá một lần:
       python -m src.eval.calibration_mix evaluate --with-val
   - page, post: T và τ của mỗi fold chọn trên bốn fold còn lại, vì T, τ cuối đã học trên chính các dòng này.
   - structured (OOF) và, khi có --with-val, val.csv đã có: áp đúng T, τ đã commit. Không chạy mô hình, không đọc test.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.load import LABELS
from src.eval import calibration as cal
from src.eval.evaluate import N_BOOT, SEED, macro_f1
from src.eval.preds import PREDS_DIR
from src.models.app_select import APP_FORMATS, KIND, MIXED_ID

REGISTRY_MA = "P1-mix"
SELECT_NAME = "P1_mix_select.md"
EVALUATE_NAME = "P1_mix_evaluate.md"


def load_app_formats(truth: pd.DataFrame, preds_dir: Path = PREDS_DIR) -> dict[str, np.ndarray]:
    return {f: cal.load_kind(MIXED_ID, KIND[f], truth, preds_dir) for f in APP_FORMATS}


def choose(probs: dict[str, np.ndarray], y: np.ndarray, budget: float = cal.BUDGET) -> tuple[float, float]:
    """T tối thiểu NLL và τ = phân vị `budget` của MSP đã hiệu chuẩn, cả hai trên các dạng gộp lại."""
    p = np.concatenate(list(probs.values()))
    t = cal.fit_temperature(p, np.tile(y, len(probs)))
    return t, cal.threshold_by_budget(cal.apply_temperature(p, t).max(axis=1), budget)


def cross_select(probs: dict[str, np.ndarray], y: np.ndarray, fold: np.ndarray,
                 budget: float = cal.BUDGET) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Với mỗi fold, T và τ chọn trên bốn fold còn lại. Trả về (xác suất đã hiệu chuẩn theo dạng, τ theo từng tin)."""
    out, tau = {f: np.empty_like(p) for f, p in probs.items()}, np.empty(len(y))
    for k in np.unique(fold):
        m = fold == k
        t, tau[m] = choose({f: p[~m] for f, p in probs.items()}, y[~m], budget)
        for f, p in probs.items():
            out[f][m] = cal.apply_temperature(p[m], t)
    return out, tau


def append_entry(path: Path, entry: dict) -> None:
    """Nối mục của MIXED_ID vào cuối yaml; nội dung cũ giữ nguyên từng byte."""
    old = path.read_bytes()
    before = yaml.safe_load(old)
    if MIXED_ID in before["models"]:
        raise RuntimeError(f"{MIXED_ID} is already registered in {path.name}; T and tau are selected once")
    block = "".join(f"  {line}\n" for line in yaml.safe_dump({MIXED_ID: entry}, sort_keys=False).splitlines())
    new = old + block.encode("utf-8")
    if not old.endswith(b"\n") or yaml.safe_load(new) != {**before, "models": {**before["models"], MIXED_ID: entry}}:
        raise RuntimeError(f"{path.name}: cannot append {MIXED_ID}; `models` must be the last key and end with a newline")
    path.write_bytes(new)


def select(preds_dir: Path = PREDS_DIR, fig_dir: Path = cal.FIG_DIR, thresholds: Path = cal.THRESHOLDS,
           registry: Path = cal.REGISTRY, require_commit: bool = True, train: pd.DataFrame | None = None) -> dict:
    if not cal.registry_has(REGISTRY_MA, registry, require_commit):
        raise RuntimeError(f"registry has no committed row ma={REGISTRY_MA}; register the protocol before selecting")
    out = fig_dir / SELECT_NAME
    if out.exists() or MIXED_ID in cal.registered(thresholds):
        raise RuntimeError(f"T and tau of {MIXED_ID} are already selected; the selection is run once, do not rerun")
    if train is None:
        from src.data.split import load_data
        train = load_data("train")
    y, fold = cal.label_index(train["label"]), train["fold"].to_numpy()
    probs = load_app_formats(train, preds_dir)
    t, tau = (round(v, 6) for v in choose(probs, y))
    cv, _ = cross_select(probs, y, fold)
    rows = []
    for name, fs in [(f, [f]) for f in APP_FORMATS] + [(" + ".join(APP_FORMATS), list(APP_FORMATS))]:
        p, pc, yy = np.concatenate([probs[f] for f in fs]), np.concatenate([cv[f] for f in fs]), np.tile(y, len(fs))
        conf = cal.apply_temperature(p, t).max(axis=1)
        rows.append({"format": name, "ece_before": cal.reliability(p, yy)[0], "ece_after_crossfit": cal.reliability(pc, yy)[0],
                     "nll_before": cal.nll(p, yy), "nll_after_crossfit": cal.nll(pc, yy),
                     "review_rate": float((conf < tau).mean()), "aurc": cal.risk_coverage(conf, p.argmax(axis=1) == yy)[2]})
    table = pd.DataFrame(rows)
    entry = {"temperature": t, "tau": tau, "budget": cal.BUDGET, "n_oof": len(y), "registry_ma": REGISTRY_MA,
             "formats": list(APP_FORMATS)}
    append_entry(thresholds, entry)
    fig_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(select_markdown(table, t, tau, len(y)), encoding="utf-8")
    return {"table": table, "entry": entry, "path": out}


def evaluate(with_val: bool = False, preds_dir: Path = PREDS_DIR, fig_dir: Path = cal.FIG_DIR,
             thresholds: Path = cal.THRESHOLDS, n: int = N_BOOT, seed: int = SEED, require_commit: bool = True,
             train: pd.DataFrame | None = None, val: pd.DataFrame | None = None) -> dict:
    out = fig_dir / EVALUATE_NAME
    if out.exists():
        raise RuntimeError(f"{EVALUATE_NAME} already exists; the evaluation is run once, do not rerun")
    if require_commit and not cal.file_is_committed(thresholds):
        raise RuntimeError(f"{thresholds.name} is not committed (or changed after commit); commit T and tau before evaluating")
    reg = cal.registered(thresholds).get(MIXED_ID)
    if reg is None:
        raise ValueError(f"{MIXED_ID} has no registered temperature/tau in {thresholds.name}; run `select` first")
    from src.data.split import load_data
    train = load_data("train") if train is None else train
    y, fold = cal.label_index(train["label"]), train["fold"].to_numpy()
    probs = load_app_formats(train, preds_dir)
    cv, tau_cv = cross_select(probs, y, fold, reg["budget"])
    parts = [(f"oof ({f})", "chọn chéo theo fold", probs[f], cv[f], tau_cv, y, fold) for f in APP_FORMATS]
    fixed = [("oof (structured)", KIND["structured"], train, fold)]
    if with_val:
        fixed.append(("val (structured)", "val", load_data("val") if val is None else val, None))
    for name, kind, truth, fo in fixed:
        p = cal.load_kind(MIXED_ID, kind, truth, preds_dir)
        parts.append((name, "đã commit", p, cal.apply_temperature(p, reg["temperature"]),
                      np.full(len(p), reg["tau"]), cal.label_index(truth["label"]), fo))
    rows = []
    for name, source, p, pc, tau, yy, fo in parts:
        conf, pred = pc.max(axis=1), pc.argmax(axis=1)
        # review_report nhận một ngưỡng chung; đổi sang 0/1 vì τ của bản chọn chéo khác nhau giữa các fold
        r = cal.review_report(yy, pred, (conf >= tau).astype(float), 0.5, n=n, seed=seed)
        r.update(data=name, rule=source, better_folds="" if fo is None else better_folds(yy, pred, conf >= tau, fo),
                 ece_before=cal.reliability(p, yy)[0], ece_after=cal.reliability(pc, yy)[0])
        rows.append(r)
    table = pd.DataFrame(rows)
    out.write_text(evaluate_markdown(table), encoding="utf-8")
    return {"table": table, "path": out}


def better_folds(y: np.ndarray, pred: np.ndarray, keep: np.ndarray, fold: np.ndarray) -> str:
    """Số fold mà Macro F1 phần giữ lại cao hơn toàn bộ fold đó."""
    labels = np.asarray(LABELS, dtype=object)
    y, pred, ks = labels[y], labels[pred], np.unique(fold)
    up = sum(macro_f1(y[(fold == k) & keep], pred[(fold == k) & keep]) > macro_f1(y[fold == k], pred[fold == k]) for k in ks)
    return f"{up}/{len(ks)}"


def select_markdown(t: pd.DataFrame, temperature: float, tau: float, n: int) -> str:
    lines = [f"# P1-mix bước 1: hiệu chuẩn và ngưỡng rà soát cho `{MIXED_ID}`", "",
             f"Đăng ký trước: `registry.csv`, dòng `{REGISTRY_MA}`. Chọn trên OOF của {n:,} tin train, gộp hai dạng của app "
             f"(page, post). T = {temperature:.6f}, τ = {tau:.6f} (phân vị {cal.BUDGET:.0%} của độ chắc đã hiệu chuẩn). ECE và "
             "NLL sau hiệu chuẩn tính chéo: T fit trên 4 fold, áp lên fold còn lại. Tỉ lệ rà và AURC dùng T, τ cuối nên là số "
             "trên chính dữ liệu đã chọn. Không đọc val hay test.", "",
             "| Dạng | ECE trước | ECE sau | NLL trước | NLL sau | Tỉ lệ rà | AURC |", "|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        lines.append(f"| {r.format} | {r.ece_before:.4f} | {r.ece_after_crossfit:.4f} | {r.nll_before:.4f} | "
                     f"{r.nll_after_crossfit:.4f} | {r.review_rate:.1%} | {r.aurc:.4f} |")
    return "\n".join(lines) + "\n"


def evaluate_markdown(t: pd.DataFrame) -> str:
    lines = [f"# P1-mix bước 2: đánh giá ngưỡng của `{MIXED_ID}`", "",
             "Dòng page, post: T và τ của mỗi fold chọn trên bốn fold còn lại, nên đo quy trình chọn, không phải đúng cặp T, τ "
             "app dùng. Các dòng khác áp T, τ đã commit trong `p1_thresholds.yaml`. Hiệu số = Macro F1 phần giữ lại − toàn bộ, "
             "KTC 95% bootstrap theo tin; KTC của các dòng OOF hẹp hơn thực tế vì train có cụm tin gần trùng, nên đọc cùng cột số "
             "fold tăng. Mốc ngẫu nhiên: bỏ ngẫu nhiên cùng số tin. Mô hình này không có số test và không có số val ở dạng page, post.", "",
             "| Dữ liệu | T, τ | Tỉ lệ rà | Macro F1 toàn bộ | Macro F1 giữ lại | Hiệu số [KTC 95%] | Số fold tăng | Mốc ngẫu nhiên [95%] | ECE trước | ECE sau |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        lines.append(f"| {r.data} | {r.rule} | {r.review_rate:.1%} | {r.macro_f1_all:.4f} | {r.macro_f1_kept:.4f} | "
                     f"{r.delta:+.4f} [{r.delta_ci_low:+.4f}, {r.delta_ci_high:+.4f}] | {r.better_folds or '–'} | {r.random_kept_mean:.4f} "
                     f"[{r.random_kept_low:.4f}, {r.random_kept_high:.4f}] | {r.ece_before:.4f} | {r.ece_after:.4f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=f"P1-mix: calibration and review threshold for the app model {MIXED_ID}.")
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("select", help="step 1: choose T and tau on the pooled page and post OOF predictions")
    e = sub.add_parser("evaluate", help="step 2: evaluate once, after T and tau are committed")
    e.add_argument("--with-val", action="store_true", help="also report on the existing val.csv (structured format, no new model run)")
    a = ap.parse_args(argv)
    res = select() if a.step == "select" else evaluate(with_val=a.with_val)
    print(res["table"].round(4).to_string(index=False))
    print(f"\nWrote {res['path']}" + (f" and appended {MIXED_ID} to {cal.THRESHOLDS.name}. Commit both before `evaluate`."
                                      if a.step == "select" else ""))


if __name__ == "__main__":
    main()
