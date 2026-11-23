"""Bảng B7: CER theo loại ảnh (#47, mục 4.6 của báo cáo).

    python -m src.ocr.cer_table data/ocr_pairs/b7_runs/<run ảnh dựng> data/ocr_pairs/b7_runs/<run ảnh thật>
    python -m src.ocr.cer_table <hai run> --data-root <thư mục chứa synthetic_test_v2/ và real/>

Đọc ocr_outputs.csv của các lượt run_ocr.py đã hoàn tất và ghi B7_cer.md: mỗi loại ảnh
một dòng gồm số ảnh, CER trung bình và trung vị của từng ảnh, CER tính trên cả nhóm
(tổng số phép sửa / tổng số ký tự đáp án) và CER sau khi bỏ dấu. Ảnh chưa có văn bản
chuẩn không được tính.

Khi đọc được văn bản chuẩn của lượt chạy (manifest.json của ảnh dựng, hoặc <ảnh>.txt
cạnh ảnh thật), bảng có thêm hai phần chẩn đoán: sai số ký tự không tính thứ tự (để
tách lỗi do thứ tự đọc khỏi lỗi đọc sai chữ) và CER ảnh nhiễu theo góc nghiêng.
Các chẩn đoán này chỉ để mô tả kết quả; không dùng để chọn công cụ hay tham số (#4).

run_status.json ghi đường dẫn tập ảnh trên máy đã chạy. Trên máy khác, tập ảnh được tìm theo phần
đường dẫn sau `ocr_pairs/` bên trong --data-root (mặc định `data/ocr_pairs` của repo). Không tìm thấy
văn bản chuẩn, hoặc văn bản chuẩn khác bản đã dùng lúc chạy (số ký tự đã chấm, SHA-256 của manifest),
thì dừng và báo lỗi, không in ra một bảng thiếu cột.
"""
import argparse
import csv
from functools import partial
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
from statistics import mean, median

import numpy as np
import pandas as pd

from src.eda.missing import md_table
from src.ocr.cer import normalize_for_cer
from src.ocr.reference_preflight import sha256_file
from src.ocr.run_ocr import load_samples
from src.viz.style import FIGURES_DIR

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "ocr_pairs"
ORDER = ("synthetic_clean", "synthetic_noisy", "real")
HASH_FIELDS = ("image_sha256", "reference_sha256")
ANGLE_BINS = ((1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0))
# Hai so sánh đã ghi giả thuyết trong tab registry trước khi chạy (B7-a, B7-b).
COMPARISONS = (("B7-a", "synthetic_clean", "synthetic_noisy"), ("B7-b", "synthetic_clean", "real"))
NOTES = (
    "- Hai giả thuyết đăng ký trước trong tab `registry` đều đúng: CER tăng từ ảnh dựng sạch (7,48%) sang ảnh "
    "dựng nhiễu (16,99%; hiệu +9,51 điểm, KTC 95% [+6,11; +13,24]), và ảnh thật (24,81%) cao hơn ảnh dựng sạch "
    "(hiệu +17,33 điểm, KTC 95% [+11,24; +23,82]); cả hai KTC không chứa 0. Ảnh dựng \"sạch\" hơn ảnh chụp thật (font "
    "chuẩn, không có giao diện xung quanh, một cột chữ), nên CER trên ảnh dựng chỉ là **cận dưới** của lỗi trên ảnh thật.\n"
    "- Phần lớn CER của ảnh thật đến từ **thứ tự đọc**, không phải từ đọc sai chữ: nếu bỏ qua thứ tự ký tự, sai số "
    "chỉ còn 6,10% (ảnh dựng sạch 6,32%). `run_ocr.py` ghép các dòng theo hàng ngang trên cả trang, còn văn bản chuẩn "
    "đọc hết cột trái rồi sang cột phải; 6 ảnh có CER trên 40% đều là trang web nhiều cột. CER ảnh thật vì vậy đo cả "
    "khả năng đọc đúng bố cục, và cần nêu rõ khi so với ảnh dựng một cột.\n"
    "- CER ảnh nhiễu tăng chủ yếu do **nghiêng**: với góc dưới 2,5° CER chỉ 7,7–9,2%, gần ảnh sạch; cả 20 trang có CER "
    "trên 30% đều nghiêng 2,5–3,0°. Khung dòng chữ phát hiện được trên ảnh nhiễu cao hơn bản sạch (trung vị gấp 2,24 "
    "lần ở 20 trang này, 1,77 lần ở các trang nhiễu còn lại) và mô hình nhận dạng bỏ sót phần lớn chữ (ảnh nhiễu có "
    "11.166 ký tự bị bỏ sót, ảnh sạch 2.163). Trung vị CER ảnh nhiễu (8,50%) "
    "vì vậy thấp hơn nhiều so với trung bình (15,56%). Pipeline hiện chưa có bước chỉnh nghiêng; không thêm bước này "
    "dựa trên kết quả test.\n"
    "- Lỗi dấu chỉ chiếm phần nhỏ: CER sau khi bỏ dấu giảm 0,3–0,9 điểm ở cả ba loại ảnh. Trên ảnh dựng sạch, 250 trong "
    "17.240 chữ có dấu được đọc đúng chữ gốc nhưng mất hoặc sai dấu (không tính chữ bị bỏ sót).\n"
    "- Dấu phân cách trường `|` (do `text_base` ghép các trường) bị đọc thành `[`, `]` hoặc `/` ở cả 1.800 vị trí, "
    "góp 1,82 điểm CER cho mỗi loại ảnh dựng; ảnh thật gần như không có ký tự này. `₫` không có trong từ điển VietOCR, "
    "nên 2 chữ `₫` của `real_028` luôn bị tính lỗi.\n"
    "- 24 chỗ `[?]` trong văn bản chuẩn ảnh thật được chấm như ký tự thường (hàm chấm không coi là ký tự đại diện). "
    "Ảnh sạch và ảnh nhiễu là hai biến thể của cùng 100 tin; 141 trang không phải 141 tin độc lập.\n"
)
EXAMPLES = """| Loại lỗi | Ảnh | Văn bản chuẩn | OCR đọc | Số lần |
|---|---|---|---|---:|
| Mất dấu thanh (hỏi) | ảnh thật (`real_010` và 6 ảnh khác) | `TUYỂN DỤNG` | `TUYÊN DỤNG` | 9 trên ảnh thật |
| Sai dấu thanh (hỏi thành sắc) | ảnh dựng sạch | `Lương tối thiểu:` | `Lương tối thiếu:` | 72 trên ảnh dựng sạch |
| Đọc sai thành số | ảnh thật (`real_003`, banner khuyến mãi) | `Áp code #500EXTRA` | `Áp code 4500EXTRA` | 1 |

Ví dụ chỉ chép đoạn ngắn có lỗi; các dòng này không chứa tên người hay số điện thoại.
"""
NOTES_BC2 = (
    "- Kết quả chấm theo **CER sau chuẩn hóa nội dung (NFC + bỏ ký hiệu/marker + chuẩn hóa gạch và khoảng trắng)** "
    "cố định cấu hình `PP-OCRv5_mobile_det + VietOCR vgg_transformer` (#41), không chỉnh pipeline hay ngưỡng "
    "dựa trên kết quả test.\n"
    "- Giả thuyết đăng ký trước (`B7-300`, commit `33efd46`) được xác nhận: CER trên `300` ảnh thật "
    "(trung bình `32,36%`, trung vị `31,22%`, corpus `37,40%`, bỏ dấu `36,47%`) cao hơn rõ rệt so với ảnh dựng "
    "sạch từ lượt `20261112T073342_094944Z` (trung bình `7,36%`, trung vị `6,77%`, corpus `7,48%`; hiệu `B7-b`: "
    "`+29,92` điểm CER, KTC 95% bootstrap `[+27,42; +32,25]`, không chứa `0`) và ảnh dựng nhiễu (corpus `16,99%`; "
    "hiệu `B7-a`: `+9,51` điểm `[+6,11; +13,24]`). Ảnh dựng \"sạch\" hơn ảnh chụp thật (một cột chữ, font chuẩn, "
    "không có giao diện xung quanh), nên CER trên ảnh dựng chỉ là **cận dưới** của lỗi trên ảnh thật.\n"
    "- Phần lớn CER trên ảnh thật đến từ **thứ tự đọc nhiều cột**, không phải đọc sai chữ: nếu bỏ qua thứ tự "
    "ký tự (`order-free char error`), sai số trên cả `300` ảnh thật chỉ còn **`4,57%`** (thấp hơn ảnh dựng sạch "
    "`6,32%` và ảnh dựng nhiễu `15,79%`). Phân tách theo nguồn ảnh: `228` ảnh website tuyển dụng (thường có nhiều cột) "
    "cho corpus CER `42,34%` (trung bình `39,66%`, trung vị `40,75%`) nhưng sai số không tính thứ tự chỉ là `4,03%` "
    "và chiếm `117/118` ảnh thật có CER trên `40%`; ngược lại, `72` ảnh Facebook một cột chỉ có corpus CER `12,00%` "
    "(trung bình `9,22%`, trung vị `5,95%`, không tính thứ tự `7,36%`). Khối `30` ảnh đầu (`real_001`–`real_030`) khớp "
    "lượt BC1 (`24,81%` corpus CER), còn `270` ảnh sau (`real_031`–`real_300`) có `205/270` ảnh website nên kéo "
    "corpus CER chung lên `37,40%`.\n"
    "- Dòng ảnh dựng dùng lại lượt `20261112T073342_094944Z` (`141` trang sạch + `141` trang nhiễu từ `100` tin v2): "
    "cả `20` trang nhiễu có CER trên `30%` đều nghiêng `2,5–3,0°` (corpus `35,87%`), còn dưới `2,5°` chỉ `7,67–9,16%`.\n"
    "- Giới hạn tham chiếu và từ điển: `403` dấu `[?]` trên `174/300` tệp văn bản chuẩn (`1.209` trong `594.010` ký tự "
    "đã chấm) vẫn bị chấm như ký tự thường theo quy tắc hiện hành. Lỗi dấu thanh chỉ đóng góp `0,93` điểm CER trên ảnh "
    "thật (`37,40%` → `36,47%`). Hai ký tự ngoài từ điển VietOCR là `₫` (`9` vị trí trên `5` ảnh thật `real_028`, "
    "`048`, `159`, `172`, `231`, hay bị đọc thành `đ` hoặc `g`) và gạch ngang `–` (`317` lần trong tham chiếu thật, "
    "thường ra `?` trước chuẩn hóa), còn dấu phân cách `|` của `text_base` ảnh hưởng `1.800` vị trí trên ảnh dựng.\n"
)
EXAMPLES_BC2 = """| Loại lỗi | Ảnh | Văn bản chuẩn | OCR đọc | Số lần |
|---|---|---|---|---:|
| Mất dấu thanh (hỏi) | ảnh thật (`real_010`, `real_011`, `real_013`) | `TUYỂN DỤNG` | `TUYÊN DỤNG` | 4 trên ảnh thật |
| Sai dấu thanh (hỏi thành huyền) | ảnh thật (`real_181`) | `Lương tối thiểu` | `Lương tối thiều` | 1 trên ảnh thật |
| Đọc sai thành số | ảnh thật (`real_003`, banner khuyến mãi) | `Áp code #500EXTRA` | `Áp code 4500EXTRA` | 1 trên ảnh thật |
| Ký tự ngoài từ điển (`₫`) | ảnh thật (`real_172` và 4 ảnh khác) | `20m-28m ₫/month` | `20m-28m đ/month` | 9 trên ảnh thật |

Ví dụ chỉ chép đoạn ngắn có lỗi; các dòng này không chứa tên người hay số điện thoại.
"""


def cer_by_image_type(rows, references=None) -> pd.DataFrame:
    """Một dòng cho mỗi (loại ảnh, pipeline); chỉ tính các ảnh có văn bản chuẩn.

    Có `references` ({image_id: văn bản chuẩn}) thì thêm cột sai số không tính thứ tự.
    """
    scored = [row for row in rows if row.get("reference_chars")]
    table = []
    kinds = sorted({row["image_type"] for row in scored},
                   key=lambda kind: (ORDER.index(kind) if kind in ORDER else len(ORDER), kind))
    for kind in kinds:
        for pipeline in dict.fromkeys(row["pipeline"] for row in scored if row["image_type"] == kind):
            group = [row for row in scored if row["image_type"] == kind and row["pipeline"] == pipeline]
            chars = sum(int(row["reference_chars"]) for row in group)
            cers = [float(row["cer"]) for row in group]
            entry = {"image type": kind, "pipeline": pipeline, "images": len(group),
                     "reference chars": chars,
                     "mean CER %": round(mean(cers) * 100, 2),
                     "median CER %": round(median(cers) * 100, 2),
                     "corpus CER %": round(sum(int(row["edits"]) for row in group) / chars * 100, 2),
                     "corpus CER without diacritics %": round(
                         sum(int(row["edits_no_diacritics"]) for row in group) / chars * 100, 2)}
            if references and all(row["image_id"] in references for row in group):
                weights = [len(normalize_for_cer(references[row["image_id"]]).replace(" ", "")) for row in group]
                errors = [order_free_error(references[row["image_id"]], row["text"]) for row in group]
                entry["order-free char error %"] = round(
                    sum(e * w for e, w in zip(errors, weights)) / sum(weights) * 100, 2)
            table.append(entry)
    return pd.DataFrame(table).set_index("image type") if table else pd.DataFrame()


def order_free_error(reference: str, prediction: str) -> float:
    """Sai số ký tự khi bỏ qua thứ tự: so hai túi ký tự (sau chuẩn hóa CER, bỏ khoảng trắng).

    Bằng 0 khi OCR đọc đúng mọi ký tự nhưng sai thứ tự dòng/cột; luôn không lớn hơn sai số
    thực do thứ tự. Chỉ dùng để chẩn đoán, không thay CER.
    """
    ref = Counter(normalize_for_cer(reference).replace(" ", ""))
    hyp = Counter(normalize_for_cer(prediction).replace(" ", ""))
    total = sum(ref.values())
    if not total:
        raise ValueError("The reference text has no scored characters")
    common = sum((ref & hyp).values())
    return (max(total, sum(hyp.values())) - common) / total


def resolve_dataset(recorded: str, data_root=DATA_ROOT) -> Path:
    """Thư mục tập ảnh của một lượt chạy trên máy hiện tại.

    Thử `data_root / <phần sau ocr_pairs/>` trước (cùng cấu trúc thư mục của repo), rồi đến đường dẫn đã ghi.
    """
    path = Path(recorded)
    parts = path.parts
    tail = Path(*parts[parts.index("ocr_pairs") + 1:]) if "ocr_pairs" in parts[:-1] else Path(path.name)
    for candidate in (Path(data_root) / tail, path):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Reference data of this run not found: {recorded} (also looked for {Path(data_root) / tail}). "
        "Download data/ocr_pairs/ (synthetic_test_v2/, real/) and pass --data-root <that folder>.")


def read_references(dataset: Path, references=None) -> tuple[dict, dict, dict]:
    """({image_id: văn bản chuẩn}, {image_id: |góc nghiêng|}, {image_id: tin nguồn}) đọc từ một tập ảnh."""
    manifest = dataset / "manifest.json"
    if manifest.is_file():
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        texts = {row["image_id"]: (dataset / row["ground_truth_path"]).read_text(encoding="utf-8")
                 for row in rows if row.get("ground_truth_path")}
        angles = {row["image_id"]: abs(float(row["noise"]["angle"])) for row in rows if row.get("noise")}
        groups = {row["image_id"]: row["source_group_id"] for row in rows if row.get("source_group_id")}
        return texts, angles, groups
    folder = Path(references) if references else dataset
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(folder.glob("*.txt"))}, {}, {}


def resolve_run_inputs(status: dict, data_root=DATA_ROOT) -> tuple[Path, Path | None]:
    config = status.get("config", {})
    if not config.get("dataset"):
        raise ValueError("run_status.json has no config.dataset, so the reference texts are unknown")
    dataset = resolve_dataset(config["dataset"], data_root)
    references = config.get("references")
    if not references or (dataset / "manifest.json").is_file():
        return dataset, None
    return dataset, resolve_dataset(references, data_root)


def load_references(status: dict, data_root=DATA_ROOT) -> tuple[dict, dict, dict]:
    """Văn bản chuẩn, góc nghiêng và tin nguồn của tập ghi trong run_status."""
    return read_references(*resolve_run_inputs(status, data_root))


def _reference_paths(dataset: Path, references: Path | None) -> dict[str, Path]:
    manifest = dataset / "manifest.json"
    if manifest.is_file():
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        return {row["image_id"]: dataset / row["ground_truth_path"]
                for row in rows if row.get("ground_truth_path")}
    folder = Path(references) if references else dataset
    return {path.stem: path for path in sorted(folder.glob("*.txt"))}


def check_references(run_name: str, status: dict, rows, references: dict, data_root=DATA_ROOT) -> None:
    """Dừng nếu văn bản chuẩn đọc được không phải bản đã dùng để chấm lượt chạy này."""
    dataset, ref_dir = resolve_run_inputs(status, data_root)
    expected = status.get("manifest_sha256")
    manifest = dataset / "manifest.json"
    if expected and manifest.is_file() and hashlib.sha256(manifest.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{run_name}: manifest.json differs from the one used for this run (SHA-256)")
    ref_paths = _reference_paths(dataset, ref_dir) if any(row.get("reference_sha256") for row in rows) else {}
    differ = []
    hash_differ = []
    for row in rows:
        ident = row["image_id"]
        if row.get("reference_chars") and (
            ident not in references
            or len(normalize_for_cer(references[ident])) != int(row["reference_chars"])
        ):
            differ.append(ident)
        recorded_sha = row.get("reference_sha256")
        if recorded_sha:
            ref_path = ref_paths.get(ident)
            if ref_path is None or not ref_path.is_file() or sha256_file(ref_path) != recorded_sha:
                hash_differ.append(ident)
    if differ:
        raise ValueError(f"{run_name}: reference text missing or different from the scored run for "
                         f"{len(differ)} image(s): {', '.join(differ[:5])}")
    if hash_differ:
        raise ValueError(f"{run_name}: on-disk reference bytes differ from recorded reference_sha256 for "
                         f"{len(hash_differ)} image(s): {', '.join(hash_differ[:5])}")


def load_approved_inventory(path: Path) -> dict[str, dict]:
    """Read merged provenance or a standalone preflight inventory."""
    try:
        document = json.loads(path.read_bytes())
    except (ValueError, RecursionError):
        raise ValueError("Reference provenance must be valid JSON") from None
    rows = document.get("inventory") if isinstance(document, dict) else document
    if not isinstance(rows, list) or not rows:
        raise ValueError("Reference provenance must contain a nonempty inventory")

    approved = {}
    for entry in rows:
        ident = entry.get("image_id") if isinstance(entry, dict) else None
        if not isinstance(ident, str) or not re.fullmatch(r"real_[0-9]{3,}", ident) or ident in approved:
            raise ValueError("Reference provenance must contain unique real image IDs")
        for field in HASH_FIELDS:
            value = entry.get(field)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"Reference provenance has invalid {field} for {ident}")
        approved[ident] = entry
    return approved


def verify_approved_run(run_name, status, rows, *, approved, data_root) -> None:
    """Check every real row against the approved bytes, including rows from other pipelines."""
    real = [row for row in rows if row["image_type"] == "real"]
    if not real:
        return

    dataset, references = resolve_run_inputs(status, data_root)
    samples = {}
    for sample in load_samples(dataset, references):
        ident = sample["image_id"]
        if ident in samples and ident in approved:
            raise ValueError(f"{run_name}: duplicate dataset image for {ident}")
        samples[ident] = sample

    reference_chars = {}
    for row in real:
        ident = row["image_id"]
        entry = approved.get(ident)
        if entry is None:
            raise ValueError(f"{run_name}: real image is missing from the approved inventory")
        for field in HASH_FIELDS:
            if not row.get(field):
                raise ValueError(f"{run_name}: missing run {field} for {ident}; rerun OCR with input fingerprinting")
            if row[field] != entry[field]:
                raise ValueError(f"{run_name}: run {field} does not match the approved inventory for {ident}")

        if ident not in reference_chars:
            sample = samples.get(ident)
            if sample is None or "ground_truth_path" not in sample:
                raise ValueError(f"{run_name}: approved image or reference missing for {ident}")
            image = dataset / sample["crop_path"]
            reference = dataset / sample["ground_truth_path"]
            if sha256_file(image) != entry["image_sha256"]:
                raise ValueError(f"{run_name}: image bytes do not match the approved inventory for {ident}")
            raw = reference.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry["reference_sha256"]:
                raise ValueError(f"{run_name}: reference bytes do not match the approved inventory for {ident}")
            reference_chars[ident] = len(normalize_for_cer(raw.decode("utf-8")))
        if not row.get("reference_chars") or int(row["reference_chars"]) != reference_chars[ident]:
            raise ValueError(f"{run_name}: reference_chars does not match the approved transcript for {ident}")


def verify_approved_completeness(rows, approved: dict[str, dict], *, pipeline: str | None = None) -> None:
    """Require the loaded real rows to cover every ID in the approved inventory."""
    expected_ids = set(approved)
    real_rows = [row for row in rows if row.get("image_type") == "real" and row.get("reference_chars")]
    if pipeline is not None:
        seen = {row["image_id"] for row in real_rows if row.get("pipeline") == pipeline}
        missing = sorted(expected_ids - seen)
        if missing:
            raise ValueError(
                f"Approved real inventory incomplete for pipeline {pipeline}: "
                f"missing {len(missing)} image(s): {', '.join(missing[:5])}"
            )
        return
    pipelines = sorted({row["pipeline"] for row in real_rows})
    if not pipelines:
        missing = sorted(expected_ids)
        raise ValueError(
            f"Approved real inventory incomplete: missing {len(missing)} real image(s): {', '.join(missing[:5])}"
        )
    for pipe in pipelines:
        seen = {row["image_id"] for row in real_rows if row.get("pipeline") == pipe}
        missing = sorted(expected_ids - seen)
        if missing:
            raise ValueError(
                f"Approved real inventory incomplete for pipeline {pipe}: "
                f"missing {len(missing)} image(s): {', '.join(missing[:5])}"
            )


def difference_ci(rows, kind_a, kind_b, groups=None, n_resamples=1000, seed=42):
    """CER cả nhóm của kind_b trừ kind_a, kèm KTC 95% bootstrap: (hiệu, cận dưới, cận trên, có ghép cặp).

    Mỗi lần lấy mẫu lại theo tin nguồn (`groups`; ảnh không có nhóm là một nhóm riêng), nên mọi trang
    của một tin đi cùng nhau. Hai loại ảnh dùng chung đúng một tập tin nguồn (ảnh sạch và nhiễu) thì
    được lấy mẫu ghép cặp; nếu không thì mỗi loại được lấy mẫu độc lập.
    """
    groups = groups or {}

    def per_group(kind):
        edits, chars = {}, {}
        for row in rows:
            if row["image_type"] == kind and row.get("reference_chars"):
                key = groups.get(row["image_id"], row["image_id"])
                edits[key] = edits.get(key, 0) + int(row["edits"])
                chars[key] = chars.get(key, 0) + int(row["reference_chars"])
        keys = sorted(edits)
        return keys, np.array([edits[k] for k in keys]), np.array([chars[k] for k in keys])

    keys_a, edits_a, chars_a = per_group(kind_a)
    keys_b, edits_b, chars_b = per_group(kind_b)
    if not keys_a or not keys_b:
        raise ValueError("Both image types need scored images")
    paired = keys_a == keys_b
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_resamples):
        index_a = rng.integers(0, len(keys_a), len(keys_a))
        index_b = index_a if paired else rng.integers(0, len(keys_b), len(keys_b))
        diffs.append(edits_b[index_b].sum() / chars_b[index_b].sum() - edits_a[index_a].sum() / chars_a[index_a].sum())
    low, high = np.percentile(diffs, [2.5, 97.5])
    diff = edits_b.sum() / chars_b.sum() - edits_a.sum() / chars_a.sum()
    return float(diff), float(low), float(high), paired


def difference_table(rows, groups) -> pd.DataFrame:
    """Hai so sánh đã đăng ký: hiệu CER cả nhóm (điểm %) và KTC 95% bootstrap 1.000 lần."""
    kinds = {row["image_type"] for row in rows if row.get("reference_chars")}
    table = {}
    for code, kind_a, kind_b in COMPARISONS:
        if {kind_a, kind_b} <= kinds:
            diff, low, high, paired = difference_ci(rows, kind_a, kind_b, groups)
            table[code] = {"comparison": f"{kind_b} − {kind_a}", "difference (CER points)": round(diff * 100, 2),
                           "95% CI": f"[{low * 100:+.2f}; {high * 100:+.2f}]",
                           "resampling": "paired by source post" if paired else "independent, by source post / image"}
    frame = pd.DataFrame(table).T
    if not frame.empty:
        frame.index.name = "registry code"
    return frame


def angle_table(rows, angles) -> pd.DataFrame:
    """CER ảnh dựng nhiễu theo |góc nghiêng|: số trang, CER cả nhóm, trung vị, số trang CER > 30%."""
    noisy = [row for row in rows if row["image_type"] == "synthetic_noisy" and row.get("reference_chars")
             and row["image_id"] in angles]
    table = {}
    for low, high in ANGLE_BINS:
        group = [row for row in noisy if low <= angles[row["image_id"]] < high
                 or (high == ANGLE_BINS[-1][1] and angles[row["image_id"]] == high)]
        if not group:
            continue
        chars = sum(int(row["reference_chars"]) for row in group)
        table[f"{low:.1f}–{high:.1f}°"] = {
            "pages": len(group),
            "corpus CER %": round(sum(int(row["edits"]) for row in group) / chars * 100, 2),
            "median CER %": round(median(float(row["cer"]) for row in group) * 100, 2),
            "pages with CER > 30%": sum(float(row["cer"]) > 0.3 for row in group)}
    frame = pd.DataFrame(table).T
    if not frame.empty:
        frame.index.name = "noisy pages by rotation angle"
        frame = frame.astype({"pages": int, "pages with CER > 30%": int})
    return frame


def load_runs(runs, data_root=DATA_ROOT, *, verify_run=None) -> tuple[list, list, dict, dict, dict]:
    """Gộp các lượt chạy đã hoàn tất: (dòng, mô tả từng lượt, văn bản chuẩn, góc nghiêng, tin nguồn)."""
    rows, sources, references, angles, groups = [], [], {}, {}, {}
    for run in map(Path, runs):
        status = json.loads((run / "run_status.json").read_text(encoding="utf-8"))
        if status["status"] != "completed":
            raise RuntimeError(f"Run is not completed: {run.name} ({status['status']})")
        with (run / "ocr_outputs.csv").open(encoding="utf-8", newline="") as handle:
            part = list(csv.DictReader(handle))
        rows.extend(part)
        run_refs, run_angles, run_groups = load_references(status, data_root)
        check_references(run.name, status, part, run_refs, data_root)
        if verify_run is not None:
            verify_run(run.name, status, part)
        references.update(run_refs)
        angles.update(run_angles)
        groups.update(run_groups)
        unscored = len({row["image_id"] for row in part if not row.get("reference_chars")})
        sources.append(f"- `{run.name}`: {status['image_count']} images, {unscored} without reference text; "
                       f"paddleocr {status['versions'].get('paddleocr')}, vietocr {status['versions'].get('vietocr')}")
    return rows, sources, references, angles, groups


def _describe_run_types(runs) -> list[str]:
    """Liệt kê phân bố loại ảnh và số ảnh theo từng thư mục lượt chạy."""
    lines = []
    for run in map(Path, runs):
        with (run / "ocr_outputs.csv").open(encoding="utf-8", newline="") as handle:
            counts = Counter(row["image_type"] for row in csv.DictReader(handle) if row.get("reference_chars"))
        if counts:
            summary = ", ".join(f"`{k}` ({counts[k]})" for k in sorted(
                counts, key=lambda kind: (ORDER.index(kind) if kind in ORDER else len(ORDER), kind)))
            lines.append(f"- `{run.name}`: {summary}")
    return lines


def build_report(rows, sources, references=None, angles=None, notes=None, groups=None,
                 registration_commit: str | None = None, run_type_lines: list[str] | None = None) -> str:
    table = cer_by_image_type(rows, references)
    if table.empty:
        raise ValueError("No image with a reference text in the given runs")
    parts = ["# B7: CER by image type\n\n",
             "CER (%) after content normalization on both sides (NFC; decorative symbols and leading "
             "bullets removed; dash variants and whitespace normalized). Mean and median are over images; "
             "corpus CER is total edits / total reference characters of the group. Order-free char error "
             "compares the multisets of characters (spaces ignored), so line or column order does not count.\n\n",
             md_table(table)]
    differences = difference_table(rows, groups or {})
    if not differences.empty:
        parts += ["\nRegistered comparisons, corpus CER difference with a 95% bootstrap CI (1,000 resamples, "
                  "seed 42; all pages of a source post are resampled together):\n\n", md_table(differences)]
    by_angle = angle_table(rows, angles or {})
    if not by_angle.empty:
        parts += ["\n", md_table(by_angle)]
    parts += ["\nRuns:\n", "\n".join(sources), "\n"]
    if registration_commit:
        parts += [f"\nRegistration commit: `{registration_commit}` (`B7-300`).\n"]
    if run_type_lines:
        parts += ["\nImage types per run:\n", "\n".join(run_type_lines), "\n"]
    profile = "bc1" if notes is True else notes
    if profile == "bc1":
        parts += ["\n## Ví dụ lỗi tiêu biểu\n\n", EXAMPLES, "\n## Nhận xét\n\n", NOTES]
    elif profile == "bc2":
        parts += ["\n## Ví dụ lỗi tiêu biểu\n\n", EXAMPLES_BC2, "\n## Nhận xét\n\n", NOTES_BC2]
    else:
        parts += ["\n## Nhận xét\n\n",
                  "- Ảnh dựng \"sạch\" hơn ảnh chụp thật, nên CER trên ảnh dựng chỉ là **cận dưới** "
                  "của lỗi trên ảnh thật.\n"]
    return "".join(parts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the B7 CER table from completed run_ocr runs.")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--with-notes", action="store_true",
                        help="Add the written commentary and error examples of the 12/11/2026 B7 runs")
    parser.add_argument("--notes-profile", choices=("bc1", "bc2"),
                        help="Select written commentary profile ('bc1' for 30-image report, 'bc2' for 300-image report)")
    parser.add_argument("--registration-commit",
                        help="Optional git commit hash where pre-run hypothesis B7-300 was registered")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="Folder holding synthetic_test_v2/ and real/ (default: data/ocr_pairs of the repo)")
    parser.add_argument("--reference-provenance", type=Path,
                        help="Merged provenance or preflight JSON containing approved real input hashes")
    args = parser.parse_args(argv)
    approved = None
    verify_run = None
    if args.reference_provenance:
        approved = load_approved_inventory(args.reference_provenance)
        verify_run = partial(verify_approved_run, approved=approved, data_root=args.data_root)
    rows, sources, references, angles, groups = load_runs(args.runs, args.data_root, verify_run=verify_run)
    if approved is not None:
        verify_approved_completeness(rows, approved)
    profile = args.notes_profile or ("bc1" if args.with_notes else None)
    run_type_lines = _describe_run_types(args.runs) if profile == "bc2" else None
    text = build_report(rows, sources, references, angles, notes=profile, groups=groups,
                        registration_commit=args.registration_commit, run_type_lines=run_type_lines)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    (args.figures_dir / "B7_cer.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved B7_cer.md to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
