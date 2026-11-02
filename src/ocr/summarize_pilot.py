"""Build B7 only from completed real and synthetic paired OCR runs."""

import csv
import argparse
import json
from pathlib import Path

from src.ocr.prepare_models import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Report completed datasets while the other dataset is still pending")
    args = parser.parse_args()
    runs = ROOT / "data/ocr_pairs/runs"
    selected = {}
    for directory in sorted(runs.iterdir()):
        status_path = directory / "run_status.json"
        if not status_path.exists():
            continue
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") != "completed":
            continue
        dataset = Path(status["config"]["dataset"])
        if dataset.name in ("real", "synthetic"):
            selected[dataset.name] = (directory, status)
    if not selected or (not args.allow_incomplete and set(selected) != {"real", "synthetic"}):
        raise RuntimeError("B7 requires completed runs for both real and synthetic datasets")
    rows = []
    for directory, status in selected.values():
        with (directory / "ocr_outputs.csv").open(encoding="utf-8", newline="") as handle:
            records = list(csv.DictReader(handle))
        if len(records) != 2 * status["image_count"]:
            raise ValueError(f"Incomplete paired metrics: {directory.name}")
        rows.extend(records)
    report = ROOT / "reports/progress1"
    report.mkdir(parents=True, exist_ok=True)
    summaries = []
    for kind in ("synthetic_clean", "synthetic_noisy", "real"):
        for pipeline in ("paddle", "paddle_vietocr"):
            group = [row for row in rows if row["image_type"] == kind and row["pipeline"] == pipeline]
            chars = sum(int(row["reference_chars"]) for row in group)
            edits = sum(int(row["edits"]) for row in group)
            if not group and args.allow_incomplete:
                continue
            if not group or not chars:
                raise ValueError(f"No scored data for {kind}/{pipeline}")
            summaries.append(dict(image_type=kind, pipeline=pipeline, images=len(group),
                                  reference_chars=chars, edits=edits, corpus_cer=edits / chars,
                                  recognition_s=sum(float(row["recognition_s"]) for row in group)))
    with (report / "B7_ocr_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    lines = ["# B7 — Kết quả OCR thử nghiệm", "",
             "| Loại ảnh | Pipeline | Số ảnh | CER |", "|---|---|---:|---:|"]
    for row in summaries:
        lines.append(f"| {row['image_type']} | {row['pipeline']} | {row['images']} | {row['corpus_cer']:.2%} |")
    if set(selected) != {"real", "synthetic"}:
        lines += ["", "Bảng này chỉ gồm các bộ đã chạy hoàn tất; bộ còn lại chưa có kết quả tổng hợp."]
    lines += ["", "CER được tính bằng tổng số phép sửa ký tự chia tổng số ký tự đáp án; "
              "không lấy trung bình CER từng ảnh. Hai bộ nhận dạng dùng chung detection, ảnh cắt và thứ tự đọc.",
              "", "Kết quả sơ bộ: đáp án ảnh thật được trợ lý đối chiếu bằng mắt, chưa được người thứ hai "
              "rà soát độc lập. 10 ảnh thật là mẫu thuận tiện từ Facebook nền tối; còn thiếu khoảng 20 ảnh "
              "để đạt mục tiêu ảnh thật trong plan. 100 ảnh sạch và 100 ảnh nhiễu là hai biến thể của cùng "
              "100 tin test, không phải 200 tin độc lập. Không dùng các ảnh này để chọn tham số.",
              "", "Lỗi oneDNN trên CPU Windows đã được khắc phục bằng enable_mkldnn=False. "
              "Số luồng CPU và phiên bản thư viện được lưu trong run_status.json. Thời gian là lượt chạy "
              "đầu, không phải benchmark đã warm-up và lặp nhiều lần.", "", "Nguồn chạy:"]
    for name, (directory, _) in selected.items():
        lines.append(f"- {name}: `{directory.relative_to(ROOT).as_posix()}`")
    (report / "B7_ocr_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print(f"Saved {report / 'B7_ocr_results.md'}")


if __name__ == "__main__":
    main()
