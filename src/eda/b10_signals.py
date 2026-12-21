"""B10 (#50): bảng tín hiệu × nhãn cho hướng "mới so với ViReCAX". Chỉ dùng train.

Gom các tín hiệu đã có số:
- (a) chữ bị che giấu, luật trong `src/features/obfuscation.py` (#48): mọi mẫu, và mọi mẫu trừ chữ kiểu.
- (b) từ thúc ép, `pressure_any` của `src/eda/risk_by_label.py` (#38): có ít nhất một lần khớp nhóm `urgency`
  hoặc `promise` của `risk.py` v1 trên `text_base`; cùng hàm với H5 nên số khớp H5.
- (c) lương lệch so với ngành, `src/features/salary_deviation.py` (#22): salary_mid > 2 × trung vị ngành.
  Mẫu số chính là tin có lương (như bảng B10c); thêm dòng tính trên mọi tin (tin không lương là không lệch).
(d) câu rủi ro sau token 256 (#29) chưa có số ở thời điểm BC1 nên bảng B10 để trống theo #50 ("ý nào chưa có số thì bỏ,
không đợi"); số liệu mục (d) sau đó được tính riêng ở `reports/progress2/figures/B10d_risk_after_cut.md`.
Mọi bước học (từ vựng của (a), trung vị ngành của (c)) fit trên train; (b) là luật viết tay, không học từ dữ liệu.

    python -m src.eda.b10_signals     # ghi reports/progress1/figures/B10_novelty_signals.md
"""
import argparse
from pathlib import Path

import pandas as pd

from src.data.load import LABELS
from src.eda.missing import md_table
from src.eda.risk_by_label import PRESSURE, binary_features
from src.features.obfuscation import fit_vocabulary, flag_frame
from src.features.salary_deviation import HIGH_RATIO, JobStats, deviation_flags, fit_job_stats, wilson_ci

SIGNALS = {
    "a_any": "(a) obfuscated text, any pattern: % of posts",
    "a_except_styled": "(a) obfuscated text, except styled letters: % of posts",
    "b_pressure": "(b) pressure words (urgency or promise): % of posts",
    "c_salary_high": f"(c) salary > {HIGH_RATIO:g} x job-type median: % of posts with salary",
    "c_salary_high_all": f"(c) salary > {HIGH_RATIO:g} x job-type median: % of all posts",
}
DENOMINATOR = {"c_salary_high": "has_salary"}      # tín hiệu không có ở đây dùng mọi tin làm mẫu số
PENDING = {
    "d": "(d) risk sentence after token 256 (#29)",
}
PENDING_TEXT = "no numbers yet"
ROWS = ("a_any", "a_except_styled", "b_pressure", "c_salary_high", "c_salary_high_all", "d")


def _comma(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def rate_cell(flag: pd.Series) -> str:
    """'% [KTC 95% Wilson] (k/n)' theo cách viết số của báo cáo (dấu phẩy thập phân)."""
    n = len(flag)
    if n == 0:
        return "–"
    k = int(flag.sum())
    low, high = wilson_ci(k, n)          # wilson_ci đã trả về %
    return f"{_comma(100 * k / n)} [{_comma(low)}–{_comma(high)}] ({k}/{n})"


def signal_flags(train: pd.DataFrame, vocab, stats: JobStats) -> pd.DataFrame:
    """Cờ bool cho từng tín hiệu có số, cùng index với train, và cột has_salary làm mẫu số của (c)."""
    obf = flag_frame(train["text_base"], vocab)
    pressure = binary_features(train["text_base"])[PRESSURE]
    sal = deviation_flags(train, stats)
    out = pd.DataFrame(index=train.index)
    out["a_any"] = obf["any"].to_numpy()
    out["a_except_styled"] = obf["any_except_styled"].to_numpy()
    out["b_pressure"] = pressure.astype(bool).to_numpy()
    out["c_salary_high"] = sal["high"].astype(bool)
    out["c_salary_high_all"] = sal["high"].astype(bool)
    out["has_salary"] = sal["has_salary"].astype(bool)
    return out


def signal_table(flags: pd.DataFrame, labels) -> pd.DataFrame:
    """Bảng B10: dòng = tín hiệu theo thứ tự (a)–(d), cột = nhãn và "all"; tín hiệu chưa có số ghi PENDING_TEXT."""
    unknown = set(flags.columns) - set(SIGNALS) - set(DENOMINATOR.values())
    if unknown:
        raise KeyError(f"Unknown signal columns: {sorted(unknown)}")
    labels = pd.Series(list(labels), index=flags.index)
    rows = {}
    for key in ROWS:
        if key in PENDING:
            rows[PENDING[key]] = [PENDING_TEXT] * (len(LABELS) + 1)
            continue
        if key not in flags:
            continue
        base = flags[DENOMINATOR[key]] if key in DENOMINATOR else pd.Series(True, index=flags.index)
        cells = [rate_cell(flags.loc[base & (labels == lab), key]) for lab in LABELS]
        rows[SIGNALS[key]] = [*cells, rate_cell(flags.loc[base, key])]
    table = pd.DataFrame(rows, index=[*LABELS, "all"]).T
    table.index.name = "signal (train)"
    return table


NOTES = (
    "- (a) Chữ bị che giấu hiếm nhưng tách nhãn. Không tính chữ kiểu (thường chỉ để làm nổi tiêu đề), WARNING "
    "1,4% so với CLEAN 0,4%, KTC Wilson không chồng nhau, còn SEEDING 0,5% gần CLEAN; tính cả chữ kiểu thì "
    "WARNING 4,1% và SEEDING 3,8% so với CLEAN 2,3%. Paper ViReCAX nêu hạn chế \"ngôn ngữ tự do, nhiều viết tắt, "
    "văn phong đa dạng\" (mục 7) nhưng chỉ tiền xử lý bằng bỏ emoji, HTML và chuyển chữ thường (mục 5.1); P0 làm "
    "theo cách đó nên giữ nguyên chữ kiểu và chữ Cyrillic, và các chuỗi `𝐓𝐔𝐘𝐄̂̉𝐍` hay `gấр` khác dạng chữ thông thường; tác động lên tokenizer và mô hình cần đo riêng. "
    "Vì vậy Tuần 7 sẽ thử chuẩn hóa chữ kiểu và chữ giả về chữ Latin trước TF-IDF, thêm cờ `any_except_styled` "
    "làm đặc trưng, rồi đo ΔMacro F1 so với P0 bằng 5-fold CV.\n"
    "- (c) Trong các tin có lương, tỷ lệ lương lớn hơn 2 lần trung vị ngành là 9,6% ở WARNING và 6,1% ở SEEDING, "
    "so với 2,4% ở CLEAN; KTC không chồng nhau. Guideline gán nhãn của ViReCAX (Bảng 3) coi \"lương quá cao/thấp "
    "bất thường\" là dấu hiệu NEGATIVE của khía cạnh OTHER, nhưng mô hình chỉ thấy lương như các token \"000\", "
    "chưa được cung cấp trực tiếp tỷ lệ lương so với trung vị ngành. Paper cũng báo SEEDING và WARNING hay bị đoán thành CLEAN (mục 6; "
    "baseline B8 của nhóm: warning → clean 27,0%, seeding → clean 23,2%). Vì vậy Tuần 7 sẽ thêm đặc trưng số "
    "`salary_ratio` (lương / trung vị ngành, fit lại trong từng fold) và cờ lệch nhiều cạnh TF-IDF, rồi đo "
    "ΔMacro F1 so với P0 và xem lỗi WARNING → CLEAN có giảm không (câu của Hiệp, #22).\n"
    "- (b) Tin có từ thúc ép (gấp gáp hoặc hứa hẹn, `risk.py` v1) chiếm 33,7% ở WARNING và 37,2% ở SEEDING, gấp "
    "khoảng 2 lần CLEAN 16,7%; KTC Wilson không chồng nhau. Số khớp H5 của #38 (Cramér's V = 0,21, còn 0,19 khi "
    "tính một tin mỗi cụm gần trùng). Nhóm hứa hẹn hiếm (0,8–2,1%) nên dòng này chủ yếu do nhóm gấp gáp quyết "
    "định (16,0% / 32,8% / 35,8%, H5). Paper ViReCAX nêu các dấu hiệu tinh tế như \"tuyển nhanh\", \"đi làm ngay\" "
    "trong phần phân tích lỗi (mục 6), và baseline B8 của nhóm cũng hay đoán SEEDING và WARNING thành CLEAN "
    "(seeding → clean 23,2%, warning → clean 27,0%). Vì vậy Tuần 7 sẽ thêm số lần khớp từ thúc ép (`urgency`, "
    "`promise`) làm đặc trưng cạnh TF-IDF (#39), rồi đo ΔMacro F1 so với P0 bằng 5-fold CV và xem tỉ lệ "
    "seeding → clean có giảm không (câu của Hiệp, #50). TF-IDF đã thấy các từ này dưới dạng token, nên phần đóng "
    "góp thêm có thể nhỏ.\n"
    "- (d) chưa có số (#29 còn mở) nên chưa đưa vào bảng, theo #50. Khi có số, (d) dẫn về hạn chế văn bản dài "
    "bị cắt theo giới hạn token (mục 7; PhoBERT dùng 256 token, mục 5.1).\n"
    "- Các tỷ lệ trên là mô tả trên train; chưa có tín hiệu nào được kiểm chứng là làm tăng Macro F1. Mỗi so "
    "sánh ở Tuần 7 cần ghi giả thuyết vào registry trước khi chạy và báo KTC của chênh lệch F1 bằng paired "
    "bootstrap.\n"
)

SECTION_47 = (
    "ViReCAX ghép các thuộc tính của tin thành một chuỗi và phân loại bằng mô hình BERTology (thêm LSTM hoặc "
    "CNN); theo bản tóm tắt phương pháp được cung cấp, chưa thấy mô tả đặc trưng số thủ công bổ sung cạnh văn bản. Hướng **mới so với ViReCAX** của nhóm là đo thêm, bằng "
    "luật hoặc thống kê trên train, những tín hiệu mà guideline gán nhãn hoặc phần phân tích lỗi của paper có "
    "nhắc tới nhưng mô hình văn bản khó thấy, rồi đưa chúng vào cạnh mô hình văn bản. Nhóm chỉ nói mới so với "
    "ViReCAX, không nói mới so với mọi nghiên cứu trước. Mọi tỷ lệ tính trên train v2 (bảng B10); chưa có tín "
    "hiệu nào được kiểm chứng là làm tăng Macro F1.\n\n"
    "**Chữ bị che giấu (a).** Có người đăng tin viết số điện thoại bằng emoji keycap, chèn dấu giữa các chữ cái hay "
    "dùng chữ Cyrillic giống chữ Latin về mặt hình thức; phép đếm không xác định ý định lách bộ lọc. Bộ luật trong `obfuscation.py` (đọc tay 20 tin ngẫu "
    "nhiên bị gắn cờ: 20/20 đúng mẫu, phần lớn là chữ kiểu) gắn cờ 1,4% tin WARNING so với 0,4% tin CLEAN khi "
    "không tính chữ kiểu. Paper nêu văn phong đa dạng là một hạn chế, nhưng chỉ tiền xử lý bằng bỏ emoji và "
    "chuyển chữ thường, nên các ký tự này có thể còn khác dạng chữ thông thường; tác động lên tokenizer cần được kiểm chứng. Tuần 7 sẽ chuẩn hóa chữ kiểu và chữ giả về chữ "
    "Latin và thêm cờ che giấu làm đặc trưng.\n\n"
    "**Lương lệch so với ngành (c).** Trong các tin có lương, 9,6% tin WARNING và 6,1% tin SEEDING có lương lớn "
    "hơn 2 lần trung vị của ngành, so với 2,4% tin CLEAN. Guideline của ViReCAX đã coi lương cao hoặc thấp bất "
    "thường là dấu hiệu tiêu cực, nhưng đầu vào văn bản chưa biểu diễn trực tiếp tỷ lệ lương so với trung vị ngành; khía "
    "cạnh OTHER chứa lương cũng là khía cạnh paper đánh giá kém, một phần vì nằm cuối chuỗi nên bị cắt. Paper "
    "báo WARNING và SEEDING hay bị đoán thành CLEAN, và baseline của nhóm cũng vậy (warning → clean 27,0%). "
    "Tuần 7 sẽ thêm đặc trưng `salary_ratio` cạnh TF-IDF.\n\n"
    "**Từ thúc ép (b).** Paper ViReCAX nêu các dấu hiệu tinh tế như \"tuyển nhanh\", \"đi làm ngay\" là một nguồn "
    "lỗi của mô hình. Theo bộ từ khóa `risk.py` v1 (#38), 33,7% tin WARNING và 37,2% tin SEEDING có ít nhất một "
    "từ gấp gáp hoặc hứa hẹn, so với 16,7% tin CLEAN; phần lớn đến từ nhóm gấp gáp. Baseline của nhóm cũng hay "
    "đoán SEEDING thành CLEAN (23,2%). Tuần 7 sẽ thêm số lần khớp từ thúc ép làm đặc trưng cạnh TF-IDF và xem "
    "tỉ lệ seeding → clean có giảm không; vì TF-IDF đã thấy các từ này dưới dạng token, phần đóng góp thêm có "
    "thể nhỏ.\n\n"
    "Tín hiệu còn lại sẽ bổ sung khi có số: câu rủi ro nằm sau token thứ 256 mà PhoBERT bỏ qua "
    "(d, #29), ứng với hạn chế văn bản dài bị cắt. Với mỗi tín hiệu, Tuần 7 ghi giả thuyết vào registry trước, "
    "chọn cấu hình bằng 5-fold CV (mọi bước học fit lại trong từng fold), rồi báo ΔMacro F1 so với P0 kèm KTC 95% "
    "paired bootstrap; nếu KTC chứa 0 thì ghi là chưa có bằng chứng khác biệt.\n"
)


def report(train: pd.DataFrame, version: str) -> str:
    """Nội dung B10_novelty_signals.md."""
    vocab = fit_vocabulary(train["text_base"])
    stats = fit_job_stats(train)
    table = signal_table(signal_flags(train, vocab, stats), train["label"])
    return "".join([
        f"# B10: signals for the direction new compared with ViReCAX ({version}, train)\n\n",
        "Each cell: % of posts with the signal [95% Wilson CI] (posts with the signal / posts in the denominator). "
        "Only train is used; the vocabulary of (a) and the job-type medians of (c) are fitted on train. "
        "Sources: (a) `B10a_obfuscation.md` (#48), (b) `H5_risk_by_label.md` (#38, `pressure_any`), "
        "(c) `B10c_salary_deviation.md` (#22). (d) #29 has no numbers yet and is left out, as #50 asks.\n\n",
        md_table(table),
        "\n## Nhận xét\n\n", NOTES,
        "\n## Nháp mục 4.7: tín hiệu cho hướng mới so với ViReCAX\n\n", SECTION_47,
    ])


def main(argv=None) -> int:
    from src.data.split import VERSION, load_data
    from src.viz.style import FIGURES_DIR

    parser = argparse.ArgumentParser(description="B10 table: signals by label on train.")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    text = report(load_data("train"), VERSION)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    out = args.figures_dir / "B10_novelty_signals.md"
    out.write_text(text, encoding="utf-8")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
