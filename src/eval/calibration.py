"""P1 (#126): hiệu chuẩn xác suất và ngưỡng rà soát theo độ chắc của mô hình (H14, H15).

Đăng ký trước: reports/progress2/registry.csv, dòng ma=P1 (20/11/2026). Hai bước, giống quy trình RQ3 (#129):

1. Chọn trên OOF của train (không đọc val hay test):
       python -m src.eval.calibration select --models b8_lr
   - Temperature scaling: một tham số T mỗi mô hình, fit bằng NLL trên OOF (logit = log xác suất).
     ECE trên OOF tính bằng cross-fitting: fit T trên 4 fold, áp lên fold còn lại, nên không lạc quan giả.
   - ECE top-label, 15 bin đều (Guo và cộng sự 2017), kèm NLL và Brier; H14: biểu đồ độ tin cậy trước/sau.
   - Độ chắc = xác suất lớn nhất (MSP) sau hiệu chuẩn bằng T cuối (fit trên toàn OOF).
     Ngưỡng theo ngân sách rà soát: τ = phân vị `budget` (mặc định 20%) của MSP trên OOF; MSP < τ thì khuyến nghị rà soát.
     H15: đường rủi ro–độ phủ trên OOF.
   - Ghi T, τ vào reports/progress2/p1_thresholds.yaml. **Commit file này trước bước 2.**
2. Đánh giá một lần bằng đúng T, τ đã commit:
       python -m src.eval.calibration evaluate --models b8_lr
   - Từ chối chạy nếu p1_thresholds.yaml chưa commit hoặc đã sửa sau commit.
   - Trên val (dùng preds/<id>/val.csv đã có, không chạy val thêm): tỉ lệ chuyển rà, Macro F1 toàn bộ và phần giữ lại,
     hiệu số kèm KTC bootstrap theo tin, và mốc bỏ ngẫu nhiên cùng số tin.
   - Kế hoạch v4: cùng T, τ áp lên oof_page, oof_post (nếu có): tỉ lệ chuyển rà, Macro F1 phần giữ lại, ECE.

3. Sau G4 (#136), báo cáo trên test bằng đúng T, τ đã commit, không chọn lại gì:
       python -m src.eval.calibration evaluate-test
   - Cần dòng ma=P1-test trong registry.csv đã commit trước khi chạy, và marker test_lock.yaml (test đã mở đúng một lần).
   - Đọc nhãn và xác suất test qua src.eval.lock (không mở khóa lại); ba dạng structured/page/post, mọi mô hình trong manifest.
   - Ghi P1_test.md một lần; file đã có thì từ chối chạy lại.

Ngưỡng này khác ngưỡng độ tin cậy OCR của RQ3 (#129): ở đây là độ chắc của mô hình phân loại.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize_scalar

from src.data.load import LABELS
from src.eval.evaluate import N_BOOT, SEED, macro_f1
from src.eval.preds import FORMAT_OF, PREDS_DIR, PROB_COLS, SPLIT_OF, path_of, read_preds

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "reports" / "progress2" / "figures"
THRESHOLDS = ROOT / "reports" / "progress2" / "p1_thresholds.yaml"
N_BINS = 15
BUDGET = 0.20
EPS = 1e-12
T_BOUNDS = (0.05, 20.0)


# ---------------------------------------------------------------- hiệu chuẩn
def apply_temperature(proba: np.ndarray, t: float) -> np.ndarray:
    """softmax(log p / T). T > 1 làm xác suất bớt tự tin, T < 1 làm tự tin hơn; argmax không đổi."""
    z = np.log(np.clip(proba, EPS, 1.0)) / t
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(proba: np.ndarray, y: np.ndarray) -> float:
    """Negative log-likelihood trung bình; y là chỉ số lớp theo LABELS."""
    return float(-np.log(np.clip(proba[np.arange(len(y)), y], EPS, 1.0)).mean())


def brier(proba: np.ndarray, y: np.ndarray) -> float:
    """Brier đa lớp: trung bình tổng bình phương sai khác với one-hot."""
    onehot = np.eye(proba.shape[1])[y]
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def fit_temperature(proba: np.ndarray, y: np.ndarray) -> float:
    """T tối thiểu NLL, tìm trên log T trong T_BOUNDS."""
    lo, hi = np.log(T_BOUNDS[0]), np.log(T_BOUNDS[1])
    res = minimize_scalar(lambda lt: nll(apply_temperature(proba, np.exp(lt)), y), bounds=(lo, hi), method="bounded")
    return float(np.exp(res.x))


def cross_fit(proba: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Xác suất OOF đã hiệu chuẩn mà T của mỗi fold được fit trên các fold còn lại."""
    out = np.empty_like(proba)
    for f in np.unique(fold):
        m = fold == f
        out[m] = apply_temperature(proba[m], fit_temperature(proba[~m], y[~m]))
    return out


def reliability(proba: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> tuple[float, pd.DataFrame]:
    """ECE top-label với n_bins bin đều trên [0, 1] và bảng theo bin (độ tin cậy, độ chính xác, số tin)."""
    conf, pred = proba.max(axis=1), proba.argmax(axis=1)
    correct = (pred == y).astype(float)
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin": b, "lo": b / n_bins, "hi": (b + 1) / n_bins, "n": int(m.sum()),
                     "confidence": float(conf[m].mean()) if m.any() else np.nan,
                     "accuracy": float(correct[m].mean()) if m.any() else np.nan})
    table = pd.DataFrame(rows)
    used = table[table["n"] > 0]
    ece = float((used["n"] / len(y) * (used["confidence"] - used["accuracy"]).abs()).sum())
    return ece, table


# ---------------------------------------------------------------- dự đoán có lựa chọn
def threshold_by_budget(conf: np.ndarray, budget: float = BUDGET) -> float:
    """τ = phân vị `budget` của độ chắc; tin có độ chắc < τ được khuyến nghị rà soát."""
    if not 0 < budget < 1:
        raise ValueError("budget must be in (0, 1)")
    return float(np.quantile(conf, budget))


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Độ phủ k/n và rủi ro (tỉ lệ sai) của k tin chắc nhất, k = 1..n; AURC là trung bình rủi ro trên mọi độ phủ."""
    order = np.argsort(-conf, kind="stable")
    err = 1.0 - correct[order].astype(float)
    k = np.arange(1, len(conf) + 1)
    risk = np.cumsum(err) / k
    return k / len(conf), risk, float(risk.mean())


def review_report(y: np.ndarray, pred: np.ndarray, conf: np.ndarray, tau: float,
                  n: int = N_BOOT, seed: int = SEED) -> dict:
    """Tỉ lệ chuyển rà, Macro F1 toàn bộ và phần giữ lại; KTC 95% của hiệu số (bootstrap theo tin);
    mốc bỏ ngẫu nhiên cùng số tin (n lần): trung bình và khoảng 95%."""
    keep = conf >= tau
    labels = np.asarray(LABELS, dtype=object)
    yl, pl = labels[y], labels[pred]
    full, kept = macro_f1(yl, pl), macro_f1(yl[keep], pl[keep])
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        k = keep[i]
        if k.sum() and (~k).sum():
            diffs.append(macro_f1(yl[i][k], pl[i][k]) - macro_f1(yl[i], pl[i]))
    rand = []
    n_keep = int(keep.sum())
    for _ in range(n):
        j = rng.choice(len(y), n_keep, replace=False)
        rand.append(macro_f1(yl[j], pl[j]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    rlo, rhi = np.percentile(rand, [2.5, 97.5])
    return {"n": len(y), "review_rate": float((~keep).mean()), "macro_f1_all": full, "macro_f1_kept": kept,
            "delta": kept - full, "delta_ci_low": float(lo), "delta_ci_high": float(hi),
            "random_kept_mean": float(np.mean(rand)), "random_kept_low": float(rlo), "random_kept_high": float(rhi),
            "beats_random": bool(kept > rhi)}


# ---------------------------------------------------------------- đọc dữ liệu
def load_kind(model_id: str, kind: str, truth: pd.DataFrame, preds_dir: Path = PREDS_DIR) -> np.ndarray:
    """Xác suất (n, 3) theo thứ tự dòng của `truth`."""
    folds = truth.set_index("recruitment_id")["fold"] if SPLIT_OF[kind] == "train" else None
    df = read_preds(model_id, kind, truth["recruitment_id"], folds, preds_dir).set_index("recruitment_id")
    return df.loc[truth["recruitment_id"].astype(str), list(PROB_COLS)].to_numpy(dtype=float)


def label_index(labels) -> np.ndarray:
    return np.array([LABELS.index(v) for v in labels])


def file_is_committed(path: Path, root: Path = ROOT) -> bool:
    """True nếu file đã được git theo dõi và không có thay đổi chưa commit."""
    rel = str(Path(path).resolve().relative_to(Path(root).resolve()))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=root, capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=root, capture_output=True).returncode == 0
    return tracked and clean


# ---------------------------------------------------------------- hình
def plot_reliability(tables: dict, path: Path):
    import matplotlib.pyplot as plt

    from src.viz.style import apply_style, save_fig

    apply_style()
    fig, axes = plt.subplots(1, len(tables), figsize=(4.6 * len(tables), 4.4), squeeze=False)
    for ax, (name, (before, after, ece_b, ece_a)) in zip(axes[0], tables.items()):
        ax.plot([0, 1], [0, 1], ls="--", color="#868e96", lw=1, label="Perfect calibration")
        for tab, lab, color in ((before, f"Before (ECE {ece_b:.3f})", "#e67700"), (after, f"After T (ECE {ece_a:.3f})", "#1971c2")):
            t = tab[tab["n"] > 0]
            ax.plot(t["confidence"], t["accuracy"], marker="o", ms=4, color=color, label=lab)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence (max probability)", ylabel="Accuracy", title=name)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return save_fig(fig, Path(path).resolve(), close=True)


def plot_risk_coverage(curves: dict, budget: float, path: Path):
    import matplotlib.pyplot as plt

    from src.viz.style import apply_style, save_fig

    apply_style()
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for name, (cov, risk, aurc) in curves.items():
        ax.plot(cov, risk, lw=1.6, label=f"{name} (AURC {aurc:.3f})")
    ax.axvline(1 - budget, ls="--", color="#868e96", lw=1, label=f"Coverage {1 - budget:.0%} (review budget)")
    ax.set(xlabel="Coverage (share of posts accepted automatically)", ylabel="Risk (error rate among accepted)", xlim=(0, 1))
    ax.legend(fontsize=8)
    fig.tight_layout()
    return save_fig(fig, Path(path).resolve(), close=True)


# ---------------------------------------------------------------- hai bước
def registered(out: Path = THRESHOLDS) -> dict:
    """T, τ đã ghi trong p1_thresholds.yaml (rỗng nếu chưa có file)."""
    return yaml.safe_load(out.read_text(encoding="utf-8"))["models"] if out.exists() else {}


def reject_other_formats(models: list[str], path: Path) -> None:
    """Mục có khóa `formats` được chọn trên dạng khác structured (src.eval.calibration_mix); module này không xử lý."""
    other = [m for m in models if "formats" in registered(path).get(m, {})]
    if other:
        raise ValueError(f"{other} were selected on other input formats; use `python -m src.eval.calibration_mix`")


def select(models: list[str], budget: float = BUDGET, preds_dir: Path = PREDS_DIR, fig_dir: Path = FIG_DIR,
           out: Path = THRESHOLDS, train: pd.DataFrame | None = None) -> dict:
    """Chọn T, τ trên OOF. Mô hình đã có trong yaml phải được truyền lại (để H14, H15, P1_select.md đủ mọi mô hình)
    và phải ra đúng T, τ đã ghi; mô hình mới được thêm vào, không mô hình nào bị xóa hay đổi."""
    reject_other_formats(models, out)
    old = registered(out)
    missing = [m for m in old if m not in models and "formats" not in old[m]]
    if missing:
        raise ValueError(f"{out.name} already registers {missing}; pass them too so figures cover every model "
                         "(their T and tau must not change)")
    if train is None:
        from src.data.split import load_data
        train = load_data("train")
    y, fold = label_index(train["label"]), train["fold"].to_numpy()
    chosen, rows, rel, curves = {}, [], {}, {}
    for m in models:
        p = load_kind(m, "oof", train, preds_dir)
        t = fit_temperature(p, y)
        p_cv = cross_fit(p, y, fold)
        ece_b, tab_b = reliability(p, y)
        ece_a, tab_a = reliability(p_cv, y)
        conf = apply_temperature(p, t).max(axis=1)
        tau = threshold_by_budget(conf, budget)
        cov, risk, aurc = risk_coverage(conf, (p.argmax(axis=1) == y))
        chosen[m] = {"temperature": round(t, 6), "tau": round(tau, 6), "budget": budget, "n_oof": len(y)}
        rows.append({"model": m, "T": t, "ece_before": ece_b, "ece_after_crossfit": ece_a, "nll_before": nll(p, y),
                     "nll_after_crossfit": nll(p_cv, y), "brier_before": brier(p, y), "brier_after_crossfit": brier(p_cv, y),
                     "tau": tau, "oof_review_rate": float((conf < tau).mean()), "aurc_oof": aurc})
        rel[m], curves[m] = (tab_b, tab_a, ece_b, ece_a), (cov, risk, aurc)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_reliability(rel, fig_dir / "H14_calibration.png")
    plot_risk_coverage(curves, budget, fig_dir / "H15_risk_coverage.png")
    for m, prev in old.items():
        if "formats" in prev:
            continue                                    # chọn ở src.eval.calibration_mix, giữ nguyên
        now = chosen[m]
        if (now["temperature"], now["tau"], now["budget"]) != (prev["temperature"], prev["tau"], prev["budget"]):
            raise ValueError(f"{m}: recomputed T/tau {now['temperature']}/{now['tau']} differ from registered "
                             f"{prev['temperature']}/{prev['tau']}; registered values may not change")
    merged = {**old, **{m: chosen[m] for m in models if m not in old}}
    out.write_text(yaml.safe_dump({"registry_ma": "P1", "selected_on": "oof (train, 5-fold)", "n_bins": N_BINS,
                                   "models": merged}, sort_keys=False), encoding="utf-8")
    table = pd.DataFrame(rows)
    (fig_dir / "P1_select.md").write_text(select_markdown(table, budget), encoding="utf-8")
    return {"table": table, "chosen": chosen}


EVALUATE_FILE = {"b8_lr": "P1_evaluate.md"}       # B8 đánh giá trước (21/11) nên giữ tên file cũ


def evaluate_file(model_id: str, fig_dir: Path = FIG_DIR) -> Path:
    return fig_dir / EVALUATE_FILE.get(model_id, f"P1_evaluate_{model_id}.md")


def evaluate_registered(models: list[str], thresholds: Path = THRESHOLDS, preds_dir: Path = PREDS_DIR,
                        fig_dir: Path = FIG_DIR, n: int = N_BOOT, seed: int = SEED, require_commit: bool = True,
                        train: pd.DataFrame | None = None, val: pd.DataFrame | None = None) -> dict:
    if require_commit and not file_is_committed(thresholds):
        raise RuntimeError(f"{thresholds.name} is not committed (or changed after commit); commit the selected T and tau "
                           "before evaluating on val")
    reject_other_formats(models, thresholds)
    reg = yaml.safe_load(thresholds.read_text(encoding="utf-8"))["models"]
    done = [m for m in models if evaluate_file(m, fig_dir).exists()]
    if done:
        raise RuntimeError(f"{done} already evaluated on val ({', '.join(evaluate_file(m, fig_dir).name for m in done)}); "
                           "each model is evaluated once, delete nothing and do not rerun")
    if train is None or val is None:
        from src.data.split import load_data
        train, val = load_data("train"), load_data("val")
    rows = []
    for m in models:
        if m not in reg:
            raise ValueError(f"{m} has no registered temperature/tau in {thresholds.name}")
    for m in models:
        if m not in reg:
            raise ValueError(f"{m} has no registered temperature/tau in {thresholds.name}")
        t, tau = reg[m]["temperature"], reg[m]["tau"]
        for kind, truth in (("val", val), ("oof_page", train), ("oof_post", train)):
            if kind != "val" and not path_of(m, kind, preds_dir).exists():
                continue
            p = load_kind(m, kind, truth, preds_dir)
            y = label_index(truth["label"])
            pc = apply_temperature(p, t)
            r = review_report(y, pc.argmax(axis=1), pc.max(axis=1), tau, n=n, seed=seed)
            r.update(model=m, data=kind if kind == "val" else f"oof ({FORMAT_OF[kind]})", T=t, tau=tau,
                     ece_before=reliability(p, y)[0], ece_after=reliability(pc, y)[0])
            rows.append(r)
    table = pd.DataFrame(rows)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for m in models:                                    # mỗi mô hình một file, để không phải chạy lại mô hình đã đánh giá
        evaluate_file(m, fig_dir).write_text(evaluate_markdown(table[table["model"] == m]), encoding="utf-8")
    return {"table": table}


TEST_FILE = "P1_test.md"
TEST_FORMATS = ("structured", "page", "post")
REGISTRY = ROOT / "reports" / "progress2" / "registry.csv"
TEST_REGISTRY_MA = "P1-test"


def registry_has(ma: str, registry: Path = REGISTRY, require_commit: bool = True) -> bool:
    """True nếu registry.csv có dòng `ma` và (khi require_commit) file đã commit, không sửa sau commit."""
    if not registry.exists() or (require_commit and not file_is_committed(registry)):
        return False
    return bool((pd.read_csv(registry, dtype=str)["ma"] == ma).any())


def aligned_proba(truth: pd.DataFrame, preds: pd.DataFrame, name: str) -> np.ndarray:
    """Xác suất (n, 3) theo thứ tự dòng của `truth`; thiếu hay thừa tin là lỗi."""
    p = preds.set_index(preds["recruitment_id"].astype(str))
    ids = truth["recruitment_id"].astype(str)
    if set(p.index) != set(ids) or len(p) != len(ids):
        raise ValueError(f"{name}: test predictions do not cover exactly the {len(ids)} test ids")
    return p.loc[ids, list(PROB_COLS)].to_numpy(dtype=float)


def evaluate_test(models: list[str], read_labels, read_preds_fn, thresholds: Path = THRESHOLDS,
                  fig_dir: Path = FIG_DIR, registry: Path = REGISTRY, n: int = N_BOOT, seed: int = SEED,
                  require_commit: bool = True) -> dict:
    """Bước 3: T, τ đã commit áp lên dự đoán test của G4. `read_labels()` và `read_preds_fn(model, fmt)` là hàm của
    src.eval.lock (tự kiểm marker); truyền vào để test được mà không cần dữ liệu thật."""
    out = fig_dir / TEST_FILE
    if out.exists():
        raise RuntimeError(f"{TEST_FILE} already exists; the test report is written once, do not rerun")
    if require_commit and not file_is_committed(thresholds):
        raise RuntimeError(f"{thresholds.name} is not committed (or changed after commit)")
    if not registry_has(TEST_REGISTRY_MA, registry, require_commit):
        raise RuntimeError(f"registry has no committed row ma={TEST_REGISTRY_MA}; register the hypothesis before reading test")
    reg = yaml.safe_load(thresholds.read_text(encoding="utf-8"))["models"]
    missing = [m for m in models if m not in reg]
    if missing:
        raise ValueError(f"{missing} have no registered temperature/tau in {thresholds.name}")
    truth = read_labels()
    y = label_index(truth["label"])
    rows = []
    for m in models:
        t, tau = reg[m]["temperature"], reg[m]["tau"]
        for fmt in TEST_FORMATS:
            p = aligned_proba(truth, read_preds_fn(m, fmt), f"{m} ({fmt})")
            pc = apply_temperature(p, t)
            r = review_report(y, pc.argmax(axis=1), pc.max(axis=1), tau, n=n, seed=seed)
            r.update(model=m, data=f"test ({fmt})", T=t, tau=tau,
                     ece_before=reliability(p, y)[0], ece_after=reliability(pc, y)[0])
            rows.append(r)
    table = pd.DataFrame(rows)
    fig_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(test_markdown(table), encoding="utf-8")
    return {"table": table, "path": out}


# ---------------------------------------------------------------- bảng
def _f(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}"


def select_markdown(t: pd.DataFrame, budget: float) -> str:
    lines = ["# P1 bước 1: hiệu chuẩn và ngưỡng rà soát, chọn trên OOF", "",
             f"Đăng ký trước: `registry.csv`, ma P1. ECE top-label {N_BINS} bin đều; sau hiệu chuẩn tính bằng cross-fitting "
             f"(T fit trên 4 fold, áp lên fold còn lại). τ = phân vị {budget:.0%} của MSP đã hiệu chuẩn (T fit trên toàn OOF).", "",
             "| Mô hình | T | ECE trước | ECE sau | NLL trước | NLL sau | Brier trước | Brier sau | τ | Tỉ lệ rà trên OOF | AURC |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        lines.append(f"| `{r.model}` | {_f(r.T, 3)} | {_f(r.ece_before)} | {_f(r.ece_after_crossfit)} | {_f(r.nll_before)} | "
                     f"{_f(r.nll_after_crossfit)} | {_f(r.brier_before)} | {_f(r.brier_after_crossfit)} | {_f(r.tau)} | "
                     f"{r.oof_review_rate:.1%} | {_f(r.aurc_oof)} |")
    lines += ["", "![H14](H14_calibration.png)", "", "![H15](H15_risk_coverage.png)", ""]
    return "\n".join(lines) + "\n"


def evaluate_markdown(t: pd.DataFrame) -> str:
    lines = ["# P1 bước 2: đánh giá ngưỡng đã đăng ký", "",
             "T và τ lấy từ `p1_thresholds.yaml` đã commit. Val dùng `val.csv` có sẵn. Hiệu số = Macro F1 phần giữ lại − toàn bộ, "
             "KTC 95% bootstrap theo tin. Mốc ngẫu nhiên: bỏ ngẫu nhiên cùng số tin, khoảng 95%. Dòng `oof (page/post)` là kiểm "
             "tra độ bền theo dạng đầu vào (kế hoạch v4), không phải hiệu năng thực tế; KTC của các dòng OOF hẹp hơn thực tế vì "
             "train có các cụm tin gần trùng, chỉ dùng để thăm dò.", "",
             "| Mô hình | Dữ liệu | Tỉ lệ rà | Macro F1 toàn bộ | Macro F1 giữ lại | Hiệu số [KTC 95%] | Mốc ngẫu nhiên [95%] | Hơn ngẫu nhiên | ECE trước | ECE sau |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        lines.append(f"| `{r.model}` | {r.data} | {r.review_rate:.1%} | {_f(r.macro_f1_all)} | {_f(r.macro_f1_kept)} | "
                     f"{r.delta:+.4f} [{r.delta_ci_low:+.4f}, {r.delta_ci_high:+.4f}] | {_f(r.random_kept_mean)} "
                     f"[{_f(r.random_kept_low)}, {_f(r.random_kept_high)}] | {'có' if r.beats_random else 'không'} | "
                     f"{_f(r.ece_before)} | {_f(r.ece_after)} |")
    return "\n".join(lines) + "\n"


def test_markdown(t: pd.DataFrame) -> str:
    """Cùng cột với bảng bước 2, phần mở đầu ghi rõ đây là test sau G4."""
    body = evaluate_markdown(t).split("\n")
    head = ["# P1 bước 3: ngưỡng đã đăng ký trên test (sau G4)", "",
            "T và τ lấy từ `p1_thresholds.yaml` đã commit (chọn trên OOF), đăng ký trước ở `registry.csv` dòng "
            f"`{TEST_REGISTRY_MA}`. Xác suất test là file G4 ghi một lần (`src.eval.lock`), không chạy mô hình thêm. "
            "Test chỉ để báo cáo, không dùng để chọn hay chỉnh T, τ. Hiệu số = Macro F1 phần giữ lại − toàn bộ, KTC 95% "
            "bootstrap theo tin. Mốc ngẫu nhiên: bỏ ngẫu nhiên cùng số tin, khoảng 95%.", ""]
    return "\n".join(head + body[body.index("") + 3:])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="P1: calibration and model-confidence review threshold (two steps).")
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("select", help="step 1: fit T and choose tau on OOF only; writes p1_thresholds.yaml")
    s.add_argument("--models", nargs="+", required=True)
    s.add_argument("--budget", type=float, default=BUDGET)
    e = sub.add_parser("evaluate", help="step 2: evaluate the committed T and tau on val and on the v4 input formats")
    e.add_argument("--models", nargs="+", required=True)
    for p in (s, e):
        p.add_argument("--preds-dir", type=Path, default=PREDS_DIR)
        p.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    x = sub.add_parser("evaluate-test", help="step 3 (after G4): report the committed T and tau on the frozen test predictions")
    x.add_argument("--models", nargs="+", default=None, help="model ids (default: all models in the freeze manifest)")
    x.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    a = ap.parse_args(argv)
    if a.step == "evaluate-test":
        from src.eval.lock import MANIFEST_PATH, read_test_labels, read_test_preds
        models = a.models or [m["model_id"] for m in yaml.safe_load(Path(MANIFEST_PATH).read_text(encoding="utf-8"))["models"]]
        res = evaluate_test(models, read_test_labels, read_test_preds, fig_dir=a.fig_dir)
        print(res["table"][["model", "data", "review_rate", "macro_f1_all", "macro_f1_kept", "delta", "delta_ci_low",
                            "delta_ci_high", "beats_random", "ece_before", "ece_after"]].round(4).to_string(index=False))
        print(f"\nWrote {res['path']}")
        return
    if a.step == "select":
        res = select(a.models, a.budget, a.preds_dir, a.fig_dir)
        print(res["table"].round(4).to_string(index=False))
        print(f"\nWrote {THRESHOLDS.relative_to(ROOT)}. Commit it before running `evaluate`.")
    else:
        res = evaluate_registered(a.models, preds_dir=a.preds_dir, fig_dir=a.fig_dir)
        print(res["table"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
