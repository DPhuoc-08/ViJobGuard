"""Đo độ trễ và RAM của `predict()` trên CPU (#130). Không dùng dữ liệu ViReCAX: 50 văn bản dựng từ 30 câu TỰ SOẠN.

    python -m src.models.predict_bench --model b8_lr
    python -m src.models.predict_bench --model phobert          # đặt VIJOBGUARD_WEIGHTS_PHOBERT nếu trọng số ở ngoài repo
    python -m src.models.predict_bench --model b8_lr --expected-sha256 <hash>   # bản fit lại ở máy này (hash khác manifest)

Mỗi mô hình chạy trong một tiến trình riêng (RAM đo từ lúc tiến trình bắt đầu). Độ trễ đo toàn bộ `predict()`:
làm sạch P0, (PhoBERT: tách từ VnCoreNLP + tokenize), suy luận; sau 3 lần khởi động. Lần gọi đầu của PhoBERT còn tính
việc khởi động JVM + VnCoreNLP nên báo riêng.
"""
import argparse
import json
import platform
import random
import statistics
import time
from pathlib import Path

FRAGMENTS = [
    "Công ty chúng tôi cần tuyển nhân viên kế toán tổng hợp làm việc tại văn phòng quận Bình Thạnh, từ thứ Hai đến thứ Sáu.",
    "Mức lương thỏa thuận từ tám đến mười hai triệu đồng mỗi tháng tùy theo kinh nghiệm và năng lực của ứng viên.",
    "Ứng viên cần tốt nghiệp cao đẳng trở lên, thành thạo Excel và có ít nhất hai năm làm việc ở vị trí tương tự.",
    "Hợp đồng lao động chính thức sau hai tháng thử việc, có đóng bảo hiểm xã hội và bảo hiểm y tế theo quy định.",
    "Nhà hàng cần gấp phục vụ bàn và phụ bếp ca tối, được ăn ca miễn phí, thưởng lễ tết, không yêu cầu kinh nghiệm.",
    "Làm việc tại nhà, chỉ cần có điện thoại, mỗi ngày một hai tiếng là có thu nhập vài triệu, nhận việc ngay hôm nay.",
    "Bạn cần đóng một khoản phí hồ sơ nhỏ để giữ chỗ, sau đó sẽ được hướng dẫn cách nhận đơn hàng và rút tiền về.",
    "Liên hệ qua Zalo để được tư vấn riêng, không cần phỏng vấn, không cần bằng cấp, ai cũng làm được và lương cao.",
    "Mình làm ở đây được hơn một năm rồi, mọi người trong công ty rất thân thiện, sếp dễ tính nên mình khuyên các bạn nên thử.",
    "Hôm qua mình mới nộp hồ sơ và được gọi phỏng vấn liền, chị nhân sự nhiệt tình, ai đang tìm việc thì vào xem nhé.",
    "Chi nhánh đang mở rộng nên cần thêm năm nhân viên bán hàng tại cửa hàng, ca sáng hoặc ca chiều, làm theo lịch phân công.",
    "Thu nhập gồm lương cơ bản cộng hoa hồng theo doanh số, trung bình mười đến mười lăm triệu mỗi tháng cho người chăm chỉ.",
    "Chúng tôi tìm lập trình viên backend biết Python hoặc Java, hiểu cơ sở dữ liệu quan hệ, làm việc theo nhóm nhỏ và họp mỗi sáng.",
    "Môi trường trẻ trung, có học bổng đào tạo nội bộ, du lịch hằng năm, tăng lương sau sáu tháng nếu hoàn thành mục tiêu.",
    "Địa chỉ làm việc: khu công nghiệp ở thành phố Thủ Đức, có xe đưa đón từ trung tâm thành phố vào đầu giờ sáng mỗi ngày.",
    "Tuyển cộng tác viên chăm sóc khách hàng qua mạng, tự sắp xếp thời gian, hưởng chiết khấu trên mỗi khách giới thiệu thành công.",
    "Cần người trông quán cà phê buổi tối, nam nữ đều được, từ mười tám tuổi trở lên, biết pha chế cơ bản là một lợi thế.",
    "Gửi hồ sơ gồm sơ yếu lý lịch, bản sao bằng cấp và hai ảnh thẻ đến phòng nhân sự trước ngày hai mươi của tháng này.",
    "Công việc nhẹ nhàng nhưng thu nhập khủng, chỉ cần làm theo hướng dẫn, đầu tư ít lợi nhuận nhiều, hoàn tiền nếu không hài lòng.",
    "Mọi người ơi, chỗ này lương trả đúng hạn, không bị trừ lung tung, mình đã giới thiệu cho cả bạn cùng phòng và ai cũng ưng.",
    "Trường mầm non tư thục tuyển giáo viên có bằng sư phạm, yêu trẻ, ưu tiên người đã có chứng chỉ nghiệp vụ và kinh nghiệm hai năm.",
    "Phụ cấp xăng xe, điện thoại, cơm trưa, thêm tiền làm ngoài giờ gấp rưỡi, nghỉ chủ nhật và các ngày lễ theo luật lao động.",
    "Xin lưu ý: chúng tôi không thu bất kỳ khoản phí nào của ứng viên trong quá trình tuyển dụng, mọi thông tin đều có thể kiểm chứng.",
    "Tuyển tài xế giao hàng có xe máy và giấy phép lái xe hạng A1, nhận đơn trong khu vực quận Một, thanh toán cuối mỗi tuần.",
    "Cơ hội việc làm cực hot, số lượng có hạn, đăng ký ngay hôm nay kẻo lỡ, nhắn tin cho quản lý theo số điện thoại trong bài viết.",
    "Vị trí này báo cáo trực tiếp cho giám đốc vận hành, chịu trách nhiệm theo dõi tiến độ dự án và lập báo cáo hàng tuần.",
    "Bạn sẽ được đào tạo từ đầu về quy trình, sản phẩm và kỹ năng giao tiếp, sau một tháng sẽ được giao khách hàng riêng.",
    "Cảm ơn chị đã chia sẻ, em cũng đang làm ở đó và thấy đúng như vậy, công việc ổn định, không phải lo chuyện bị lừa gì cả.",
    "Tìm thợ điện nước có kinh nghiệm sửa chữa tại các tòa nhà văn phòng, làm theo ca, tự mang theo dụng cụ cơ bản của mình.",
    "Địa điểm phỏng vấn tại tầng ba, số mười hai đường Nguyễn Văn Cừ, mang theo căn cước công dân, đến đúng giờ và ăn mặc lịch sự.",
]


def make_texts(n: int = 50, seed: int = 0) -> list[str]:
    """n văn bản dài khoảng 20 tới 330 từ: văn bản i ghép 1 + (7 i mod 14) câu chọn ngẫu nhiên (cố định theo seed)."""
    rng = random.Random(seed)
    return [" ".join(rng.sample(FRAGMENTS, 1 + (7 * i) % 14)) for i in range(n)]


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * q
    lo = int(k)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (k - lo)


def summarize(ms: list[float]) -> dict:
    return {"mean_ms": round(statistics.fmean(ms), 1), "p50_ms": round(percentile(ms, 0.5), 1),
            "p95_ms": round(percentile(ms, 0.95), 1), "max_ms": round(max(ms), 1)}


def main(argv: list[str] | None = None) -> None:
    import psutil

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="b8_lr")
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--expected-sha256", default=None)
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args(argv)

    from src.models import predict as P

    proc = psutil.Process()
    mb = lambda b: round(b / 2**20)  # noqa: E731
    rss_start = mb(proc.memory_info().rss)
    t0 = time.perf_counter()
    predictor = P.load_predictor(args.model, args.weights, args.expected_sha256)
    load_s = time.perf_counter() - t0
    rss_loaded = mb(proc.memory_info().rss)

    texts = make_texts(args.n)
    words = [len(t.split()) for t in texts]
    t0 = time.perf_counter()
    predictor.predict(texts[0])
    first_s = time.perf_counter() - t0
    rss_first = mb(proc.memory_info().rss)
    for t in texts[:3]:   # khởi động
        predictor.predict(t)
    ms = []
    for t in texts:
        t0 = time.perf_counter()
        predictor.predict(t)
        ms.append((time.perf_counter() - t0) * 1000)
    seg_ms = []
    if args.model.startswith("phobert"):   # riêng bước tách từ (Java), để biết nó chiếm bao nhiêu
        for t in texts:
            clean = P.free_text(t)
            t0 = time.perf_counter()
            P.segment_free_text(clean)
            seg_ms.append((time.perf_counter() - t0) * 1000)
    info = proc.memory_info()
    out = {
        "model": args.model, "n_texts": len(texts), "words_min_median_max": [min(words), int(statistics.median(words)), max(words)],
        "load_s": round(load_s, 1), "first_predict_s": round(first_s, 1),
        "predict": summarize(ms), "segment_only": summarize(seg_ms) if seg_ms else None,
        "rss_start_mb": rss_start, "rss_after_load_mb": rss_loaded, "rss_after_first_predict_mb": rss_first, "rss_end_mb": mb(info.rss),
        "peak_working_set_mb": mb(getattr(info, "peak_wset", info.rss)),
        "machine": {"cpu": platform.processor(), "logical_cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
                    "os": platform.platform(), "python": platform.python_version()},
    }
    try:
        import torch
        import transformers
        out["machine"].update(torch=torch.__version__, torch_threads=torch.get_num_threads(), transformers=transformers.__version__)
    except ImportError:
        pass
    import sklearn
    out["machine"]["sklearn"] = sklearn.__version__
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
