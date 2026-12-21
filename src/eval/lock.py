"""Khóa tập test (#114, mã E5). Đây là nơi DUY NHẤT được đọc nhãn test cho đánh giá mô hình; test chạy đúng một lần (#4, quyết định D2).

Ngoại lệ đã ghi nhận (đều không dùng để chọn hay đánh giá mô hình):
- Đọc nhãn test: `src/eda/label_dist.py` (đếm phân bố nhãn H8 cho cả 3 tập) và `scripts/review/build_review_page.py` (dựng trang rà tin gần trùng).
- Chỉ đọc văn bản test (không dùng nhãn): `src/ocr/render_test_set.py` (vẽ 100 ảnh dựng OCR) và `src/prep/segment.py` (cache tách từ VnCoreNLP).
- Chuẩn bị dữ liệu thô qua `load_all()` (đọc gộp cả 3 tập gốc trước khi chia/khử trùng, không đánh giá mô hình): `src/data/{clean,dedup,load,review,split,text}.py`, `src/eda/text_noise.py`, `scripts/review/sample_blind.py`.

Điều kiện để chạy, kiểm theo thứ tự, thiếu một điều là từ chối và chưa đọc nhãn test:
1. Có `reports/progress2/freeze_manifest.yaml` (mẫu: freeze_manifest.example.yaml) liệt kê mọi mô hình đã đóng băng.
   Mỗi mô hình: `model_id`, `commit` (commit sinh ra mô hình, phải nằm trong lịch sử của HEAD), `sha256` của file
   trọng số, `config`, cùng `weights` (đường dẫn file trọng số từ gốc repo) và `predictor` (`src.module:hàm`).
2. Chưa có dòng `che_do=test` nào trong results.csv và chưa có file đánh dấu `test_lock.yaml`.
3. Hash của từng file trọng số trùng `sha256` trong manifest.

Quy trình: kiểm tra → đọc văn bản test (bỏ cột nhãn) → mỗi mô hình dự đoán qua `predictor` cho CẢ BA dạng đầu vào
(INPUT_FORMATS: structured, page, post; kế hoạch v4, bảng B24) → ghi xác suất test vào `preds/<model_id>/test.csv`
(structured), `test_page.csv`, `test_post.csv` (cùng định dạng docs/pred_format.md, không có nhãn) → ghi file đánh dấu (`test_lock.yaml`,
kèm hash manifest) → CHỈ SAU ĐÓ đọc nhãn test, tính chỉ số cho mọi mô hình rồi mới ghi các dòng `che_do=test`.
Nếu một predictor lỗi thì chưa có nhãn nào được đọc, chưa ghi gì và khóa vẫn mở. Từ lúc ghi file đánh dấu, lần chạy sau
luôn bị từ chối.

Sau lần chạy duy nhất, các việc cần nhãn test (B18 bản cuối và H12 ở #136, ΔMacro F1 OCR ở #129) KHÔNG đọc test ở chỗ khác:
họ gọi `read_test_labels()` và `read_test_preds(model_id)` trong file này. Hai hàm chỉ chạy khi `test_lock.yaml` đã có,
nên trước lần chạy thật không đọc được gì, và nhãn test vẫn chỉ đi qua lock.py.

`predictor(weights_path, features, config)` trả về mảng xác suất (n, 3), cột theo thứ tự LABELS (clean, warning,
seeding), hàng theo thứ tự `features` (DataFrame đã bỏ cột nhãn, có `recruitment_id`). Hàm được gọi ba lần, mỗi lần với
một dạng đầu vào: cột `text` của `features` là `format_texts(df, input_format)` (với "structured" giữ nguyên `text`
của file split), và `features.attrs["input_format"]` ghi tên dạng. Cùng một mô hình đã đóng băng, không fit lại.

    python -m src.eval.lock --check                                  # chỉ kiểm manifest, commit, hash; không đọc test
    python -m src.eval.lock --nguoi Hiệp --ma G4 --gia-thuyet "..."  # chạy thật, một lần duy nhất
"""
import argparse
import hashlib
import importlib
import re
import subprocess
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from src.data.load import LABELS
from src.data.clean import format_texts
from src.data.split import VERSION, load_data
from src.data.text import INPUT_FORMATS, LABEL_COLS
from src.eval.evaluate import N_BOOT, RESULTS_CSV, ROOT, SEED, append_result, evaluate

PROGRESS2 = ROOT / "reports" / "progress2"
MANIFEST_PATH = PROGRESS2 / "freeze_manifest.yaml"
MARKER_PATH = PROGRESS2 / "test_lock.yaml"
PREDS_DIR = ROOT / "preds"
DEFAULT_FORMAT = "structured"
PRED_COLS = ["recruitment_id"] + [f"p_{k}" for k in LABELS]
MODEL_FIELDS = ("model_id", "commit", "sha256", "config", "weights", "predictor")
PREDICTOR = re.compile(r"^src(\.\w+)+:\w+$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class LockError(RuntimeError):
    """Test bị từ chối: chưa đủ điều kiện hoặc đã chạy rồi."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def commit_in_history(commit: str, repo: Path = ROOT) -> bool:
    """Commit có tồn tại và là tổ tiên của HEAD (hoặc chính HEAD) không."""
    r = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, "HEAD"], capture_output=True)
    return r.returncode == 0


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    """Đọc và kiểm cấu trúc manifest. Báo LockError nếu thiếu file hoặc thiếu trường."""
    path = Path(path)
    if not path.exists():
        raise LockError(f"no freeze manifest at {path}; the test set stays locked until every model is frozen")
    man = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = man.get("models")
    if not isinstance(models, list) or not models:
        raise LockError("freeze manifest has no `models` list")
    seen = set()
    for m in models:
        if not isinstance(m, dict):
            raise LockError("each manifest model must be a mapping")
        missing = [k for k in MODEL_FIELDS if m.get(k) in (None, "", {})]
        if missing:
            raise LockError(f"model {m.get('model_id')!r} lacks {missing} in the freeze manifest")
        if m["model_id"] in seen:
            raise LockError(f"duplicate model_id {m['model_id']!r} in the freeze manifest")
        seen.add(m["model_id"])
        if not SHA256.match(str(m["sha256"])):
            raise LockError(f"model {m['model_id']!r}: sha256 must be 64 lowercase hex characters")
        if not PREDICTOR.match(str(m["predictor"])):
            raise LockError(f"model {m['model_id']!r}: predictor must look like src.module:function")
    return man


def already_run(results_path: Path = RESULTS_CSV, marker_path: Path = MARKER_PATH) -> str | None:
    """Lý do test đã chạy (file đánh dấu hoặc dòng che_do=test trong results.csv); None nếu chưa."""
    if Path(marker_path).exists():
        return f"{marker_path} exists: the test set was already opened"
    if Path(results_path).exists():
        rows = pd.read_csv(results_path, dtype=str, keep_default_na=False, encoding="utf-8")
        if (rows["che_do"] == "test").any():
            return f"{results_path} already has che_do=test rows: the test set was already opened"
    return None


def verify(manifest_path: Path = MANIFEST_PATH, results_path: Path = RESULTS_CSV, marker_path: Path = MARKER_PATH,
           root: Path = ROOT, commit_ok: Callable[[str], bool] | None = None) -> dict:
    """Mọi kiểm tra trước khi đọc test: manifest, chưa chạy, commit, hash trọng số. Không đụng tới dữ liệu test."""
    man = load_manifest(manifest_path)
    reason = already_run(results_path, marker_path)
    if reason:
        raise LockError(reason)
    commit_ok = commit_ok or (lambda c: commit_in_history(c, root))
    for m in man["models"]:
        weights = Path(root) / m["weights"]
        if not weights.is_file():
            raise LockError(f"model {m['model_id']!r}: weights file {m['weights']} not found")
        got = sha256_file(weights)
        if got != m["sha256"]:
            raise LockError(f"model {m['model_id']!r}: sha256 of {m['weights']} is {got[:12]}..., "
                            f"the manifest says {str(m['sha256'])[:12]}...; refusing to predict")
        if not commit_ok(str(m["commit"])):
            raise LockError(f"model {m['model_id']!r}: commit {m['commit']} is not in the history of HEAD")
    return man


def _require_opened(marker_path: Path) -> None:
    if not Path(marker_path).exists():
        raise LockError(f"{marker_path} not found: the test set has not been opened yet, so nothing from it can be read")


def read_test_labels(*, version: str = VERSION, splits_dir: Path | None = None, marker_path: Path = MARKER_PATH) -> pd.DataFrame:
    """Nhãn test (recruitment_id, label), chỉ sau khi test đã chạy. Đây là đường duy nhất để các việc sau G4 lấy nhãn test."""
    _require_opened(marker_path)
    test = load_data("test", version, splits_dir)
    return test[["recruitment_id", "label"]].reset_index(drop=True)


def test_pred_name(input_format: str = DEFAULT_FORMAT) -> str:
    """Tên file xác suất test của một dạng đầu vào: test.csv (structured), test_page.csv, test_post.csv."""
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"unknown input_format {input_format!r}; expected one of {list(INPUT_FORMATS)}")
    return "test.csv" if input_format == DEFAULT_FORMAT else f"test_{input_format}.csv"


def read_test_preds(model_id: str, input_format: str = DEFAULT_FORMAT, *, preds_dir: Path = PREDS_DIR,
                    marker_path: Path = MARKER_PATH) -> pd.DataFrame:
    """Xác suất test đã ghi của một mô hình và một dạng đầu vào, chỉ sau khi test đã chạy."""
    _require_opened(marker_path)
    path = Path(preds_dir) / model_id / test_pred_name(input_format)
    if not path.exists():
        raise LockError(f"no test predictions for model {model_id!r} ({input_format}) at {path}")
    return pd.read_csv(path, dtype={"recruitment_id": str})


def _write_test_preds(model_id: str, ids: pd.Series, proba: np.ndarray, preds_dir: Path,
                      input_format: str = DEFAULT_FORMAT) -> Path:
    out = pd.DataFrame(proba, columns=PRED_COLS[1:])
    out.insert(0, "recruitment_id", ids.astype(str).to_numpy())
    path = Path(preds_dir) / model_id / test_pred_name(input_format)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.8f", encoding="utf-8", lineterminator=chr(10))
    return path


def _predictor(spec: str) -> Callable:
    module, func = spec.split(":")
    return getattr(importlib.import_module(module), func)


def run_test(nguoi: str, ma: str, gia_thuyet: str, *, manifest_path: Path = MANIFEST_PATH,
             results_path: Path = RESULTS_CSV, marker_path: Path = MARKER_PATH, root: Path = ROOT,
             version: str = VERSION, splits_dir: Path | None = None, preds_dir: Path = PREDS_DIR, n_boot: int = N_BOOT, seed: int = SEED,
             commit_ok: Callable[[str], bool] | None = None, predictor_of: Callable[[str], Callable] = _predictor) -> list[dict]:
    """Chạy test một lần cho mọi mô hình trong manifest; trả về các dòng đã ghi vào results.csv."""
    for name, value in (("nguoi", nguoi), ("ma", ma), ("gia_thuyet", gia_thuyet)):
        if not str(value).strip():
            raise LockError(f"{name} is required (hypothesis must be registered before the one test run)")
    man = verify(manifest_path, results_path, marker_path, root, commit_ok)

    test = load_data("test", version, splits_dir)                     # văn bản + nhãn nằm cùng file
    features = test.drop(columns=[c for c in LABEL_COLS if c in test]).reset_index(drop=True)
    labels = test["label"].to_numpy().copy()                           # chưa dùng tới trước khi có đủ dự đoán
    texts = {f: (features["text"] if f == DEFAULT_FORMAT else format_texts(features, f)) for f in INPUT_FORMATS}
    preds, probas = {}, {}                                              # khóa: (model_id, input_format)
    for m in man["models"]:
        predict = predictor_of(m["predictor"])
        for fmt in INPUT_FORMATS:
            feats = features.copy()
            feats["text"] = texts[fmt].to_numpy()
            feats.attrs["input_format"] = fmt
            proba = np.asarray(predict(Path(root) / m["weights"], feats, m["config"]), dtype=float)
            if proba.shape != (len(features), len(LABELS)):
                raise LockError(f"model {m['model_id']!r} ({fmt}): predictor returned shape {proba.shape}, "
                                f"expected ({len(features)}, {len(LABELS)})")
            if not np.isfinite(proba).all() or (proba < 0).any() or (proba > 1).any() or (np.abs(proba.sum(axis=1) - 1) > 1e-3).any():
                raise LockError(f"model {m['model_id']!r} ({fmt}): probabilities must be in [0, 1] and sum to 1 on every row")
            probas[m["model_id"], fmt] = proba
            preds[m["model_id"], fmt] = np.asarray(LABELS, dtype=object)[proba.argmax(axis=1)]   # hòa: nhãn đứng trước

    # Xác suất không chứa nhãn; ghi trước khi đánh dấu để #136 và #129 dùng lại mà không phải đọc test lần nữa.
    for m in man["models"]:
        for fmt in INPUT_FORMATS:
            _write_test_preds(m["model_id"], features["recruitment_id"], probas[m["model_id"], fmt], preds_dir, fmt)

    # Bước không đảo ngược: từ đây nhãn test được dùng, nên đánh dấu trước.
    marker = {"opened": date.today().isoformat(), "by": nguoi, "ma": ma, "data_version": version,
              "manifest_sha256": sha256_file(Path(manifest_path)), "n_test": len(features),
              "input_formats": list(INPUT_FORMATS), "models": [m["model_id"] for m in man["models"]]}
    Path(marker_path).write_text(yaml.safe_dump(marker, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # Tính xong mọi mô hình và dạng đầu vào rồi mới ghi, để một lỗi không để lại results.csv ghi dở.
    reports = {k: evaluate(labels, p, n=n_boot, seed=seed) for k, p in preds.items()}
    rows = []
    for m in man["models"]:
        for fmt in INPUT_FORMATS:
            tag = "" if fmt == DEFAULT_FORMAT else f" [input_format={fmt}]"
            rows.append(append_result(reports[m["model_id"], fmt], path=results_path, nguoi=nguoi, ma=ma, gia_thuyet=gia_thuyet,
                                      mo_ta=f"{m['model_id']} (frozen {str(m['commit'])[:7]}){tag}",
                                      phien_ban_du_lieu=version, che_do="test", allow_test=True,
                                      ghi_chu=f"test run once; weights sha256 {str(m['sha256'])[:12]}; input_format={fmt}"))
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Open the test set exactly once, for the models in freeze_manifest.yaml.")
    ap.add_argument("--check", action="store_true", help="verify manifest, commits and weight hashes only; read no test data")
    ap.add_argument("--nguoi", default="")
    ap.add_argument("--ma", default="", help="results.csv code of the test run, with a registry.csv row committed before")
    ap.add_argument("--gia-thuyet", default="")
    ap.add_argument("--version", default=VERSION)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = ap.parse_args(argv)
    try:
        if args.check:
            man = verify(args.manifest)
            print(f"OK: {len(man['models'])} model(s) frozen, hashes match, test not yet opened.")
            return
        rows = run_test(args.nguoi, args.ma, args.gia_thuyet, manifest_path=args.manifest, version=args.version)
    except LockError as e:
        raise SystemExit(f"REFUSED: {e}")
    for r in rows:
        print(f"{r['mo_ta']}: test Macro F1 = {r['macro_f1']} (95% CI {r['ktc95']})")
    print(f"Wrote {len(rows)} che_do=test row(s) to results.csv, {MARKER_PATH} and preds/<model_id>/test*.csv. The test set is now spent.")
    print("NEXT: commit and push these now, or another machine can still open the test set again:")
    print(f"  git add {MARKER_PATH.relative_to(ROOT).as_posix()} {RESULTS_CSV.relative_to(ROOT).as_posix()} "
          + " ".join(f"preds/{mid}/{test_pred_name(f)}" for mid in dict.fromkeys(r["mo_ta"].split(" (")[0] for r in rows)
                     for f in INPUT_FORMATS))


if __name__ == "__main__":
    main()
