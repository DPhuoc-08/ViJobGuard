"""Kernel Kaggle chạy trọn RQ2 trong một phiên (#125; registry M4, M4-ctl, M3r, M4-rq3).

Thứ tự: CV bản đủ và đối chứng → 3 seed toàn train, val một lần → PhoBERT chạy lại (M3r) → CV bốn ablation
→ checkpoint bỏ cờ thiếu trường cho RQ3 (toàn train, không đọc val). Phần quyết định
kết luận chạy trước, nên lỗi ở ablation không làm mất nó. Bước lỗi được ghi vào status.json; script vẫn kết thúc bình thường để
Kaggle giữ lại đầu ra.

Dataset riêng tư đính kèm (không có test.csv) gồm: code.tar (git archive, kèm COMMIT), segmented.tar, phobert/ (vinai/phobert-base),
train.csv, val.csv, MD5SUMS của v2. Kaggle có thể tự giải nén file .tar, nên script nhận cả hai trường hợp.
Chạy lại sau khi bị ngắt: đính kèm đầu ra của lần trước (thư mục out/). Các fold, seed đã xong được bỏ qua và val KHÔNG bị đọc lại.
Không chạy bản mới mà thiếu đầu ra cũ nếu lần trước đã ghi val.csv.
Đầu ra ở /kaggle/working/out: preds/, checkpoints/ (gồm trọng số 3 seed), versions.txt, status.json.
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/kaggle/tmp")
KEY_VARIANTS = ("full", "control")
ABLATIONS = ("nomissing", "nosalary", "nokeyword", "noobfuscation")
RERUN_CONFIG = "configs/phobert_cv_lr3e5_rerun.json"


def unpack(name: str, data: Path, dest: Path) -> Path:
    """Đưa nội dung <name>.tar (hoặc thư mục Kaggle đã giải nén) vào dest."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = data / f"{name}.tar"
    if archive.is_file():
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")
    else:
        shutil.copytree(data / name, dest, dirs_exist_ok=True)
    while len(inner := list(dest.iterdir())) == 1 and inner[0].name == name:      # Kaggle có thể lồng thêm một cấp
        dest = inner[0]
    return dest


def stages(data: Path, segmented: Path) -> list[tuple[str, list[str], str | None]]:
    """(tên bước, lệnh, bước phải xong trước)."""
    dirs = ["--splits-dir", str(data), "--segmented-dir", str(segmented)]
    hybrid = [sys.executable, "scripts/run_hybrid_kaggle.py", *dirs, "--stage"]
    phobert = [sys.executable, "scripts/run_phobert_cv_kaggle.py", *dirs, "--configs", RERUN_CONFIG]
    return [("cv_key", [*hybrid, "cv", "--variants", *KEY_VARIANTS], None),
            ("final", [*hybrid, "final"], "cv_key"),                  # M4: toàn train và val chỉ sau khi CV xong
            ("phobert_rerun", phobert, None),
            *((f"cv_{v}", [*hybrid, "cv", "--variants", v], None) for v in ABLATIONS),
            ("rq3_checkpoint", [sys.executable, "-m", "src.models.hybrid_train", "full", "--variant", "nomissing", "--seed", "42",
                                *dirs], None)]


def run_stages(plan, repo: Path, out: Path, run=subprocess.run) -> dict[str, str]:
    """Chạy lần lượt; ghi status.json sau mỗi bước. Bước lỗi không chặn bước không phụ thuộc vào nó."""
    status: dict[str, str] = {}
    for name, cmd, needs in plan:
        if needs and status.get(needs) != "ok":
            status[name] = f"skipped: {needs} did not finish"
        else:
            code = run(cmd, cwd=repo).returncode
            status[name] = "ok" if code == 0 else f"failed with exit code {code}"
        print(f"stage {name}: {status[name]}", flush=True)
        (out / "status.json").write_text(json.dumps(status, indent=2))
    return status


def restore_previous(out: Path, inputs: Path = INPUT) -> bool:
    """Chép đầu ra của lần chạy trước nếu được đính kèm, để không huấn luyện lại và không đọc val lần hai."""
    found = [p.parent for p in inputs.rglob("status.json") if (p.parent / "preds").is_dir()]
    if len(found) > 1:
        raise SystemExit(f"more than one previous output attached: {[str(p) for p in found]}")
    for prev in found:
        shutil.copytree(prev, out, dirs_exist_ok=True)
        print(f"restored previous output from {prev}", flush=True)
    return bool(found)


def main() -> None:
    data = next(INPUT.rglob("MD5SUMS")).parent
    if (data / "test.csv").exists():
        raise SystemExit("test.csv must not be in the dataset")
    repo = unpack("code", data, TMP / "repo")
    segmented = unpack("segmented", data, TMP / "segmented")
    phobert = unpack("phobert", data, TMP / "phobert")
    # Dựng lại cache của Hugging Face để nạp PhoBERT không cần mạng và token (repo gốc đã chuyển sang gated)
    hub = TMP / "hf" / "hub" / "models--vinai--phobert-base"
    sha = (phobert / "REVISION").read_text().strip()
    shutil.copytree(phobert, hub / "snapshots" / sha)
    (hub / "refs").mkdir()
    (hub / "refs" / "main").write_text(sha)
    os.environ.update(HF_HOME=str(TMP / "hf"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_DISABLED="true")

    out = WORK / "out"
    out.mkdir(parents=True, exist_ok=True)
    restore_previous(out)
    for d in ("preds", "checkpoints"):
        (out / d).mkdir(exist_ok=True)
        shutil.rmtree(repo / d, ignore_errors=True)
        (repo / d).symlink_to(out / d)
    versions = subprocess.run(
        [sys.executable, "-c", "import sys, torch, transformers, accelerate, sklearn, pandas, numpy; print('python', "
         "sys.version.split()[0]); [print(m.__name__, m.__version__) for m in (torch, transformers, accelerate, sklearn, pandas, "
         "numpy)]; print('gpu', torch.cuda.get_device_name(0))"], capture_output=True, text=True, check=True).stdout
    versions += f"code commit {(repo / 'COMMIT').read_text().strip()}\nphobert revision {sha}\n"
    (out / "versions.txt").write_text(versions)
    print(versions, flush=True)

    status = run_stages(stages(data, segmented), repo, out)
    for trainer in (out / "checkpoints").glob("*/trainer"):           # checkpoint trung gian của Trainer, không cần
        shutil.rmtree(trainer, ignore_errors=True)
    print("ALL STAGES OK" if set(status.values()) == {"ok"} else f"NOT ALL STAGES OK: {status}", flush=True)


if __name__ == "__main__":
    main()
