"""B22 (#128): tin WARNING/SEEDING bị đoán thành CLEAN, trên dự đoán OOF của train.

Đăng ký trước: reports/progress2/registry.csv, dòng ma=B22 (27/11/2026), bảng mã docs/b22_codebook.md, cả hai commit
trước khi có code này. Chỉ đọc train và preds/<id>/oof.csv; không đọc val hay test, không ghi results.csv, không đổi dữ liệu.

Ba phần (cộng thêm mục đối chiếu với cờ #127 trong `counts`, phân tích thêm không đăng ký trước):
1. `counts`: với từng mô hình, số và tỉ lệ tin WARNING / SEEDING bị đoán CLEAN (mẫu số: số tin train của nhãn đó), KTC Wilson;
   so nhóm tin thuộc cặp gần trùng khác nhãn (BC1 P6; cosine ≥ 0,7, cả hai tin ở train) với phần còn lại, bootstrap theo cụm.
2. `sample`: mẫu đọc tay. Mẫu = tin WARNING/SEEDING mà ít nhất 2 trong 3 mô hình đoán CLEAN; mỗi cụm một tin; 25 tin mỗi
   nhãn, seed 42. File đọc nằm ở data/interim/ (gitignored), có văn bản và nhãn gốc, không có xác suất.
3. `score`: đọc data/interim/b22_codes.csv (cột stt, ma, ghi_chu; mã theo docs/b22_codebook.md), đếm theo mã.

    python -m src.eval.error_analysis counts
    python -m src.eval.error_analysis sample
    python -m src.eval.error_analysis score
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dedup import INTERIM_DIR, content_text, describe_pairs, similarity_pairs
from src.data.load import LABELS
from src.data.review import wilson
from src.data.split import load_data
from src.data.text import build_texts
from src.eval.evaluate import SEED
from src.eval.label_quality import NEAR_SIM, cluster_bootstrap_diff, mismatched_pair_posts
from src.eval.preds import PREDS_DIR, PROB_COLS, read_preds

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "progress2" / "figures" / "B22_error_analysis.md"
MODELS = ("b8_lr", "svm", "phobert")
MODEL_NAMES = {"b8_lr": "TF-IDF + LR (B8)", "svm": "TF-IDF + SVM", "phobert": "PhoBERT (seed 42)"}
HIDDEN = ("warning", "seeding")                 # nhãn gốc cần cảnh báo
MIN_MODELS_CLEAN = 2                            # mẫu đọc: ít nhất 2 trong 3 mô hình đoán CLEAN
N_PER_LABEL = 25
READ_CSV = INTERIM_DIR / "b22_read.csv"
KEY_CSV = INTERIM_DIR / "b22_key.csv"
CODES_CSV = INTERIM_DIR / "b22_codes.csv"
FLAG_MODELS = ("b8_lr", "phobert")              # mô hình có file cờ của #127 (label_quality.run ghi p2_flags_<id>.csv)
# Bảng mã (docs/b22_codebook.md). Giữ đúng thứ tự ưu tiên của bảng.
CODES = {"N1": "nhan_dang_ngo", "N2": "ngoai_van_ban", "N3": "thieu_thong_tin",
         "N4": "dau_hieu_ro_bi_bo", "N5": "dau_hieu_tinh_vi", "N9": "khac"}
# Ngưỡng đã đăng ký (registry B22), chỉ để ghi đúng/sai.
PRED_N1N2_MIN = 0.40
PRED_N4_MAX = 0.30


# ---------------------------------------------------------------- dữ liệu
def load_oof(train: pd.DataFrame, models=MODELS, preds_dir: Path = PREDS_DIR) -> dict[str, np.ndarray]:
    """Xác suất OOF của từng mô hình, xếp theo thứ tự dòng của train. Kiểm id và fold khớp train."""
    folds = train.set_index("recruitment_id")["fold"]
    out = {}
    for m in models:
        df = read_preds(m, "oof", train["recruitment_id"], folds, preds_dir).set_index("recruitment_id")
        out[m] = df.loc[train["recruitment_id"].astype(str), list(PROB_COLS)].to_numpy(dtype=float)
    return out


def predicted(proba: np.ndarray) -> np.ndarray:
    """Chỉ số lớp = argmax; hòa thì lấy nhãn đứng trước trong LABELS."""
    return proba.argmax(axis=1)


def near_pair_mask(train: pd.DataFrame, min_sim: float = NEAR_SIM) -> np.ndarray:
    """Nhóm A của BC1/P2: tin thuộc cặp gần trùng khác nhãn, cả hai ở train. Tính lại từ train v2
    (cùng hàm `similarity_pairs`, cùng ngưỡng); với v2 cho đúng 719 tin như B23."""
    out = train.reset_index(drop=True)
    pairs, _ = similarity_pairs(content_text(out).to_numpy(), np.ones(len(out), dtype=bool), min_sim=min_sim)
    return mismatched_pair_posts(train, describe_pairs(out.assign(split="train"), pairs), min_sim)


# ---------------------------------------------------------------- phần 1: số liệu
def confusion_rows(train: pd.DataFrame, probas: dict[str, np.ndarray]) -> pd.DataFrame:
    """Một dòng cho mỗi (mô hình, nhãn gốc): n, bị đoán CLEAN, bị đoán nhãn khác, tỉ lệ + KTC Wilson."""
    y = train["label"].astype(str).to_numpy()
    clean = LABELS.index("clean")
    rows = []
    for m, p in probas.items():
        pred = predicted(p)
        for lab in HIDDEN:
            sel = y == lab
            n, k = int(sel.sum()), int((pred[sel] == clean).sum())
            lo, hi = wilson(k, n)
            rows.append({"model": m, "label": lab, "n": n, "to_clean": k, "rate": k / n, "lo": lo, "hi": hi,
                         "to_other": int(((pred[sel] != clean) & (pred[sel] != LABELS.index(lab))).sum())})
    return pd.DataFrame(rows)


def pool_mask(train: pd.DataFrame, probas: dict[str, np.ndarray], min_models: int = MIN_MODELS_CLEAN) -> np.ndarray:
    """Tin WARNING/SEEDING mà ít nhất `min_models` mô hình đoán CLEAN."""
    clean = LABELS.index("clean")
    votes = sum((predicted(p) == clean).astype(int) for p in probas.values())
    return train["label"].isin(HIDDEN).to_numpy() & (votes >= min_models)


def group_comparison(train: pd.DataFrame, probas: dict[str, np.ndarray], group: np.ndarray) -> list[dict]:
    """Trong các tin WARNING/SEEDING: tỉ lệ bị đoán CLEAN (từng mô hình, và đa số ≥ 2/3) ở nhóm A (cặp khác nhãn) và nhóm B."""
    hid = train["label"].isin(HIDDEN).to_numpy()
    clean = LABELS.index("clean")
    cluster = train["cluster_id"].to_numpy()[hid]
    g = group[hid]
    flags = {m: predicted(p)[hid] == clean for m, p in probas.items()}
    flags["majority"] = pool_mask(train, probas)[hid]
    out = []
    for name, f in flags.items():
        diff, lo, hi = cluster_bootstrap_diff(f, g, cluster)
        out.append({"measure": name, "n_a": int(g.sum()), "rate_a": float(f[g].mean()),
                    "n_b": int((~g).sum()), "rate_b": float(f[~g].mean()), "diff": diff, "lo": lo, "hi": hi})
    return out


# ---------------------------------------------------------------- phần 3: đối chiếu với cờ của #127
def load_flags(train: pd.DataFrame, models=FLAG_MODELS, interim_dir: Path = INTERIM_DIR) -> dict[str, np.ndarray]:
    """Cờ nhãn đáng ngờ của #127 (p2_flags_<id>.csv: recruitment_id, label, flag), xếp theo thứ tự dòng của train.
    Báo lỗi rõ khi thiếu file, thiếu cột, thiếu/thừa id, hoặc nhãn trong file khác train."""
    ids = train["recruitment_id"].astype(str)
    out = {}
    for m in models:
        path = interim_dir / f"p2_flags_{m}.csv"
        if not path.exists():
            raise FileNotFoundError(f"missing flag file {path}; it comes from `python -m src.eval.label_quality` (#127) "
                                    "and is kept out of the repo, ask its owner for a copy")
        df = pd.read_csv(path, dtype={"recruitment_id": str})
        miss = {"recruitment_id", "label", "flag"} - set(df.columns)
        if miss:
            raise ValueError(f"{path.name}: missing columns {sorted(miss)}")
        if df["recruitment_id"].duplicated().any() or set(df["recruitment_id"]) != set(ids):
            raise ValueError(f"{path.name}: recruitment_id does not match train exactly")
        df = df.set_index("recruitment_id").loc[ids]
        if not (df["label"].astype(str).to_numpy() == train["label"].astype(str).to_numpy()).all():
            raise ValueError(f"{path.name}: label differs from train")
        if not set(df["flag"].unique()) <= {0, 1}:
            raise ValueError(f"{path.name}: flag must be 0 or 1")
        out[m] = df["flag"].to_numpy().astype(bool)
    return out


def flag_crosscheck(train: pd.DataFrame, probas: dict[str, np.ndarray], flags: dict[str, np.ndarray]) -> list[dict]:
    """Trong tin WARNING/SEEDING, theo từng mô hình có file cờ: nhóm M = bị đoán CLEAN, nhóm R = đoán đúng nhãn gốc
    (tin bị đoán sang nhãn ẩn còn lại không thuộc nhóm nào). Tỉ lệ bị cờ ở mỗi nhóm (Wilson) và hiệu M − R
    (bootstrap theo cụm, cùng hàm với mục 2)."""
    y = train["label"].astype(str).map({lab: i for i, lab in enumerate(LABELS)}).to_numpy()
    hid = train["label"].isin(HIDDEN).to_numpy()
    clean = LABELS.index("clean")
    out = []
    for m, flag in flags.items():
        pred = predicted(probas[m])
        missed, right = hid & (pred == clean), hid & (pred == y)
        use = missed | right
        other = hid & ~use
        k_m, n_m, k_r, n_r = int(flag[missed].sum()), int(missed.sum()), int(flag[right].sum()), int(right.sum())
        diff, lo, hi = cluster_bootstrap_diff(flag[use], missed[use], train["cluster_id"].to_numpy()[use])
        out.append({"model": m, "k_m": k_m, "n_m": n_m, "ci_m": wilson(k_m, n_m), "k_r": k_r, "n_r": n_r,
                    "ci_r": wilson(k_r, n_r), "n_hidden": int(hid.sum()), "n_other": int(other.sum()),
                    "k_o": int(flag[other].sum()), "ci_o": wilson(int(flag[other].sum()), int(other.sum())),
                    "diff": diff, "lo": lo, "hi": hi})
    return out


# ---------------------------------------------------------------- phần 2: mẫu đọc
def reading_sample(train: pd.DataFrame, pool: np.ndarray, n_per_label: int = N_PER_LABEL, seed: int = SEED
                   ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(bảng đọc, khóa, thống kê). Mỗi cụm tối đa một tin; chọn ngẫu nhiên n_per_label tin mỗi nhãn; trộn thứ tự đọc."""
    rng = np.random.default_rng(seed)
    cand = train[pool]
    stats = {"pool": int(pool.sum()), "pool_clusters": int(cand["cluster_id"].nunique())}
    picked = []
    for lab in HIDDEN:
        sub = cand[cand["label"] == lab]
        one = sub.loc[rng.permutation(sub.index)].drop_duplicates("cluster_id")      # một tin mỗi cụm
        stats[f"pool_{lab}"] = int(len(sub))
        stats[f"clusters_{lab}"] = int(len(one))
        picked.append(one.iloc[:n_per_label])
    rows = pd.concat(picked)
    rows = rows.iloc[rng.permutation(len(rows))]
    n = len(rows)
    sheet = pd.DataFrame({"stt": range(1, n + 1), "nhan_goc": rows["label"].to_numpy(),
                          "noi_dung": build_texts(rows, input_format="page").to_numpy()})
    key = pd.DataFrame({"stt": range(1, n + 1), "recruitment_id": rows["recruitment_id"].astype(str).to_numpy(),
                        "cluster_id": rows["cluster_id"].to_numpy()})
    stats["n"] = n
    return sheet, key, stats


# ---------------------------------------------------------------- phần 3: kết quả đọc
def score_codes(codes: pd.DataFrame, key: pd.DataFrame, sheet: pd.DataFrame, group: np.ndarray, train: pd.DataFrame
                ) -> dict:
    """Đếm theo mã chính. Kiểm: mọi stt có đúng một mã hợp lệ."""
    if sorted(codes["stt"].astype(int)) != sorted(sheet["stt"]):
        raise ValueError("codes must have exactly one row per reading-sheet stt")
    bad = sorted(set(codes["ma"]) - set(CODES))
    if bad:
        raise ValueError(f"unknown codes {bad}; allowed {list(CODES)}")
    c = codes.assign(stt=codes["stt"].astype(int)).merge(sheet[["stt", "nhan_goc"]], on="stt")
    n = len(c)
    out = {"n": n, "counts": {k: int((c["ma"] == k).sum()) for k in CODES}, "by_label": {}}
    for lab in HIDDEN:
        s = c[c["nhan_goc"] == lab]
        out["by_label"][lab] = {"n": len(s), **{k: int((s["ma"] == k).sum()) for k in CODES}}
    n12 = out["counts"]["N1"] + out["counts"]["N2"]
    out["n1n2"] = (n12, n, *wilson(n12, n))
    out["n4"] = (out["counts"]["N4"], n, *wilson(out["counts"]["N4"], n))
    ids = key.assign(stt=key["stt"].astype(int)).set_index("stt")["recruitment_id"]
    pos = pd.Series(np.arange(len(train)), index=train["recruitment_id"].astype(str))
    out["in_group_a"] = int(group[pos.loc[ids.loc[c["stt"]].to_numpy()].to_numpy()].sum())
    return out


# ---------------------------------------------------------------- báo cáo
# Ví dụ đã che: diễn đạt lại, không trích nguyên văn, không có mã tin, không có tên, số điện thoại hay địa chỉ.
EXAMPLES = (
    ("WARNING", "N4", "Tin tuyển cộng tác viên bán hàng online, ghi \"không bỏ vốn, không cọc\", yêu cầu nhắn tin chứ không gọi điện, "
                      "loại lương \"theo ngày\" với mức 6–8 triệu."),
    ("WARNING", "N4", "Tin tuyển bảo vệ chỉ có ba dòng hỗ trợ nhà ở và cơm, không có mô tả công việc, loại lương \"theo ngày\" "
                      "với mức 6,5–8,5 triệu."),
    ("SEEDING", "N4", "Tin tuyển nhân viên bất động sản có lương trong mô tả 6–8 triệu nhưng trường lương ghi 8–40 triệu, "
                      "kèm \"hoa hồng cao thuộc top\"."),
    ("SEEDING", "N1", "Tin tuyển nhân viên kinh doanh khu vực tỉnh: mô tả công việc, yêu cầu và địa chỉ chi nhánh đầy đủ, "
                      "lương 10–20 triệu hợp lý; người đọc không tìm được dấu hiệu nào của nhãn gốc."),
)

def pct(x: float) -> str:
    return f"{100 * x:.1f}".replace(".", ",") + "%"


def num(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def fmt(x: float, d: int = 4, sign: bool = False) -> str:
    return (f"{x:+.{d}f}".replace("-", "−") if sign else f"{x:.{d}f}").replace(".", ",")


def render(conf: pd.DataFrame, comp: list[dict], stats: dict, n_group_a: int, scored: dict | None,
           cross: list[dict] | None = None) -> str:
    L = ["# B22: tin WARNING/SEEDING bị đoán thành CLEAN (OOF của train)", "",
         "Nguồn: `src/eval/error_analysis.py`, chỉ đọc train và `preds/<id>/oof.csv`. Không dùng val và test. "
         "Đăng ký trước: dòng B22 trong `registry.csv`, bảng mã `docs/b22_codebook.md`.", "",
         "## 1. Số lượng và tỉ lệ", "",
         "Mẫu số của mỗi tỉ lệ là số tin train mang nhãn gốc đó. Nhãn dự đoán là argmax của xác suất OOF.", "",
         "| Mô hình | Nhãn gốc | Số tin | Bị đoán CLEAN | Tỉ lệ [KTC Wilson 95%] | Bị đoán nhãn còn lại |", "|---|---|---|---|---|---|"]
    for r in conf.itertuples():
        L.append(f"| {MODEL_NAMES.get(r.model, r.model)} | {r.label.upper()} | {num(r.n)} | {num(r.to_clean)} | "
                 f"{pct(r.rate)} [{pct(r.lo)}; {pct(r.hi)}] | {num(r.to_other)} |")
    L += ["", "Hướng đã đăng ký (1): tỉ lệ WARNING → CLEAN cao hơn SEEDING → CLEAN ở cả ba mô hình: "
          + "; ".join(f"{MODEL_NAMES.get(m, m)} {'đúng' if (g := conf[conf.model == m].set_index('label')['rate'])['warning'] > g['seeding'] else 'sai'}"
                      for m in conf["model"].unique()) + ".", ""]
    L += ["## 2. Nhóm tin thuộc cặp gần trùng khác nhãn (P6)", "",
          f"Nhóm A: tin train thuộc ít nhất một cặp gần trùng (cosine ≥ {fmt(NEAR_SIM, 1)}, cả hai tin ở train) mang hai nhãn khác nhau "
          f"({n_group_a} tin trong toàn train). Bảng dưới chỉ xét tin WARNING/SEEDING; KTC bootstrap lấy lại theo cụm (`cluster_id`).", "",
          "| Phép đo | Số tin A | Tỉ lệ A | Số tin B | Tỉ lệ B | A − B [KTC 95%] |", "|---|---|---|---|---|---|"]
    for c in comp:
        name = "đa số (≥ 2/3 mô hình đoán CLEAN)" if c["measure"] == "majority" else MODEL_NAMES.get(c["measure"], c["measure"])
        L.append(f"| {name} | {num(c['n_a'])} | {pct(c['rate_a'])} | {num(c['n_b'])} | {pct(c['rate_b'])} | "
                 f"{fmt(c['diff'], sign=True)} [{fmt(c['lo'], sign=True)}; {fmt(c['hi'], sign=True)}] |")
    maj = next(c for c in comp if c["measure"] == "majority")
    L += ["", f"Hướng đã đăng ký (3): KTC của hiệu số theo phép đo đa số {'không chứa 0 và dương, đúng' if maj['lo'] > 0 else 'chứa 0 hoặc âm, sai'}.",
          "Hạn chế: một tin thuộc nhóm A có tin gần trùng mang nhãn CLEAN; mô hình thấy hai văn bản gần như giống nhau nên "
          "cho xác suất gần nhau, vì vậy chênh lệch này phần nào có sẵn từ cách định nghĩa nhóm, chưa phải bằng chứng về nguyên nhân.", ""]
    if cross:
        L += ["## 3. Đối chiếu với tin bị cờ nhãn đáng ngờ (#127)", "",
              "**Phân tích thêm, không đăng ký trước** (không có trong dòng B22 đã đăng ký). Cách làm do người viết chọn:", "",
              "- Cờ lấy từ `data/interim/p2_flags_<mô hình>.csv` do `src/eval/label_quality.py` sinh (cùng OOF, cùng ngưỡng theo lớp); "
              "file không đưa lên repo, bảng này chỉ ghi số đếm.",
              "- Nhóm M: tin WARNING/SEEDING bị mô hình đoán thành CLEAN. Nhóm R: tin WARNING/SEEDING được đoán đúng nhãn gốc. "
              "Nhóm O: tin bị đoán sang nhãn ẩn còn lại (WARNING ↔ SEEDING), chỉ để tham khảo, không vào phép so M − R.",
              "- Tỉ lệ bị cờ = số tin bị cờ / số tin của nhóm (mẫu số ghi trong bảng), KTC Wilson 95%. Hiệu M − R lấy KTC 95% bằng bootstrap theo cụm "
              "(`cluster_id`), cùng hàm với mục 2. Chỉ xét hai mô hình có file cờ (B8 và PhoBERT); SVM chưa có.", "",
              "| Mô hình | Số tin M | Bị cờ ở M [Wilson] | Số tin R | Bị cờ ở R [Wilson] | M − R [KTC 95%] | Số tin O | Bị cờ ở O [Wilson] |",
              "|---|---|---|---|---|---|---|---|"]
        for c in cross:
            L.append(f"| {MODEL_NAMES.get(c['model'], c['model'])} | {num(c['n_m'])} | {num(c['k_m'])} ({pct(c['k_m'] / c['n_m'])}) "
                     f"[{pct(c['ci_m'][0])}; {pct(c['ci_m'][1])}] | {num(c['n_r'])} | {num(c['k_r'])} ({pct(c['k_r'] / c['n_r'])}) "
                     f"[{pct(c['ci_r'][0])}; {pct(c['ci_r'][1])}] | {fmt(c['diff'], sign=True)} "
                     f"[{fmt(c['lo'], sign=True)}; {fmt(c['hi'], sign=True)}] | {num(c['n_other'])} | "
                     f"{num(c['k_o'])} ({pct(c['k_o'] / c['n_other'])}) [{pct(c['ci_o'][0])}; {pct(c['ci_o'][1])}] |")
        L += ["", "Hạn chế: cờ của #127 và dự đoán CLEAN cùng đến từ xác suất OOF của một mô hình. Tin bị cờ khi xác suất của nhãn gốc "
              "thấp hơn ngưỡng của lớp đó; tin bị đoán CLEAN thì xác suất nhãn gốc thấp hơn xác suất CLEAN. Hai điều này chồng nhau "
              "một phần theo cách tính."]
        if all(c["k_r"] == 0 for c in cross):
            L[-1] += (" Ở nhóm R không có tin nào bị cờ: tin được đoán đúng nhãn gốc thì không bao giờ bị cờ, nên M − R chủ yếu phản ánh "
                      "tỉ lệ bị cờ ở M, và M − R dương chưa chứng tỏ nhãn gốc sai; bảng chỉ cho biết mức chồng nhau.")
        L.append("")
    n_read = 4 if cross else 3
    L += [f"## {n_read}. Mẫu đọc tay", "",
          f"Mẫu = tin WARNING/SEEDING mà ít nhất {MIN_MODELS_CLEAN} trong 3 mô hình đoán CLEAN: {num(stats['pool'])} tin "
          f"({num(stats['pool_clusters'])} cụm); WARNING {num(stats['pool_warning'])} tin ({num(stats['clusters_warning'])} cụm), "
          f"SEEDING {num(stats['pool_seeding'])} tin ({num(stats['clusters_seeding'])} cụm). "
          f"Lấy mỗi cụm một tin, chọn ngẫu nhiên (seed {SEED}) {N_PER_LABEL} tin mỗi nhãn: {stats['n']} tin.", ""]
    if scored:
        c = scored["counts"]
        n = scored["n"]
        L += ["### Kết quả gán mã", "", "| Mã | Tên | Số tin | Tỉ lệ | WARNING | SEEDING |", "|---|---|---|---|---|---|"]
        for k, name in CODES.items():
            L.append(f"| {k} | {name} | {c[k]} | {pct(c[k] / n)} | {scored['by_label']['warning'][k]} | {scored['by_label']['seeding'][k]} |")
        k12, _, lo12, hi12 = scored["n1n2"]
        k4, _, lo4, hi4 = scored["n4"]
        L += ["", f"Mẫu số: {n} tin đọc. N1 + N2: {k12}/{n} ({pct(k12 / n)}, Wilson [{pct(lo12)}; {pct(hi12)}]); "
                  f"N4: {k4}/{n} ({pct(k4 / n)}, Wilson [{pct(lo4)}; {pct(hi4)}]).",
              f"Hướng đã đăng ký (2): N1 + N2 ≥ 40% {'đúng' if k12 / n >= PRED_N1N2_MIN else 'sai'}; "
              f"N4 ≤ 30% {'đúng' if k4 / n <= PRED_N4_MAX else 'sai'}.",
              f"Trong {n} tin đọc có {scored['in_group_a']} tin thuộc nhóm A.", "",
              "### Ví dụ đã che", "", "Diễn đạt lại, không trích nguyên văn; đã bỏ mã tin, tên, số điện thoại và địa chỉ.", ""]
        L += [f"- {lab}, mã {code}: {desc}" for lab, code, desc in EXAMPLES]
        L += ["", "### Cách gán mã và hạn chế", "",
              "- Lượt đọc và gán mã do Claude (AI) thực hiện theo bảng mã đã commit trước; người phụ trách cần đọc lại và sửa trước khi dùng "
              "số trong báo cáo (tiêu chí MTH-06: có ghi chỗ dùng AI).",
              "- Chỉ một người gán, không có lượt gán thứ hai nên không đo được độ đồng thuận. Ranh giới N4/N5 chủ quan: N4 khi chỉ ra được "
              "một câu hoặc một trường cụ thể (lương lệch giữa mô tả và trường, loại lương không hợp lý, đòi hỏi ngoại hình), N5 khi chỉ là văn phong quảng bá.",
              "- N2 không có tin nào vì người đọc chỉ có văn bản; mã này cần thông tin ngoài tin nên không gán được từ lượt đọc này.",
              "- Mẫu chỉ gồm tin cả ba mô hình hoặc hai trong ba mô hình đoán CLEAN, nên không đại diện cho mọi tin bị đoán sai.", ""]
    else:
        L += ["Chưa có kết quả gán mã. Nhóm chưa gán mã 50 tin bằng tay và không dùng mã do AI gán thay (luật 5), nên báo cáo chỉ giữ mục 1 và 2; phân tích đọc tay để sau.", ""]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- lệnh
def _context(preds_dir: Path = PREDS_DIR):
    train = load_data("train")
    probas = load_oof(train, preds_dir=preds_dir)
    return train, probas


def cmd_counts(scored: dict | None = None, fig: Path = FIG, preds_dir: Path = PREDS_DIR,
               interim_dir: Path = INTERIM_DIR) -> str:
    train, probas = _context(preds_dir)
    group = near_pair_mask(train)
    conf = confusion_rows(train, probas)
    comp = group_comparison(train, probas, group)
    _, _, stats = reading_sample(train, pool_mask(train, probas))
    cross = flag_crosscheck(train, probas, load_flags(train, interim_dir=interim_dir))
    text = render(conf, comp, stats, int(group.sum()), scored, cross)
    fig.parent.mkdir(parents=True, exist_ok=True)
    fig.write_text(text, encoding="utf-8", newline="\n")
    return text


def cmd_sample(preds_dir: Path = PREDS_DIR) -> dict:
    train, probas = _context(preds_dir)
    sheet, key, stats = reading_sample(train, pool_mask(train, probas))
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(READ_CSV, index=False, encoding="utf-8")
    key.to_csv(KEY_CSV, index=False, encoding="utf-8")
    return stats


def cmd_score(preds_dir: Path = PREDS_DIR) -> str:
    train, probas = _context(preds_dir)
    group = near_pair_mask(train)
    sheet = pd.read_csv(READ_CSV, dtype=str, keep_default_na=False)
    sheet["stt"] = sheet["stt"].astype(int)
    key = pd.read_csv(KEY_CSV, dtype=str, keep_default_na=False)
    codes = pd.read_csv(CODES_CSV, dtype=str, keep_default_na=False)
    scored = score_codes(codes, key, sheet, group, train)
    return cmd_counts(scored, preds_dir=preds_dir)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="B22: WARNING/SEEDING predicted as CLEAN on OOF (#128).")
    ap.add_argument("command", choices=("counts", "sample", "score"))
    args = ap.parse_args(argv)
    if args.command == "sample":
        stats = cmd_sample()
        print(f"Wrote {READ_CSV.name} and {KEY_CSV.name} to {INTERIM_DIR}: {stats}")
    elif args.command == "score":
        cmd_score()
        print(f"Saved {FIG}")
    else:
        cmd_counts()
        print(f"Saved {FIG}")


if __name__ == "__main__":
    main()
