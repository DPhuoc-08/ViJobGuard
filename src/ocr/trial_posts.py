"""Self-written recruitment posts for comparing OCR engines without project data.

python -m src.ocr.trial_posts data/ocr_pairs/engine_trial_posts.csv
Writes a CSV (recruitment_id, text_base) that render.py accepts through --input.
Every post is invented: no ViReCAX text, no real company, person or phone number.
The set mixes ordinary, vague and aggressive wording, upper-case headers, numbers,
emoji and obfuscated contact words, and uses all 67 accented lowercase letters.
"""

import csv
import sys
from pathlib import Path

POSTS = [
    "TUYỂN DỤNG NHÂN VIÊN KẾ TOÁN TỔNG HỢP\n"
    "Mức lương: 12 – 15 triệu đồng/tháng, thưởng quý và lương tháng 13.\n"
    "Yêu cầu: tốt nghiệp cao đẳng trở lên, có ít nhất 2 năm kinh nghiệm lập báo cáo thuế, tuân thủ kỷ luật.\n"
    "Thời gian làm việc: thứ Hai đến thứ Sáu, 8h00 – 17h30, nghỉ trưa 90 phút.\n"
    "Quyền lợi: đóng bảo hiểm xã hội đầy đủ, 12 ngày phép năm, khám sức khoẻ định kỳ.\n"
    "Nộp hồ sơ trực tiếp tại văn phòng hoặc gửi thư điện tử cho phòng nhân sự.",

    "Việc nhẹ lương cao 🔥🔥 chỉ cần điện thoại, làm tại nhà 2 – 3 giờ mỗi ngày!\n"
    "Thu nhập 500k – 1 triệu/ngày, nhận tiền ngay sau mỗi nhiệm vụ 💰\n"
    "Không cần kinh nghiệm, không cần bằng cấp, sinh viên và mẹ bỉm sữa đều làm được.\n"
    "Ai quan tâm nhắn z.a.l.o cho mình để được hướng dẫn chi tiết nhé, số lượng có hạn!",

    "Quán cà phê gần chợ cần tuyển 03 bạn phục vụ ca tối (18h – 22h30).\n"
    "Lương 25.000đ/giờ, bao một bữa ăn, gửi xe miễn phí, lãnh lương ngày 5 hằng tháng.\n"
    "Ưu tiên các bạn ở gần, nhanh nhẹn, vui vẻ, chịu khó; chưa biết pha chế sẽ được chỉ dẫn tận tình.\n"
    "Quán chưa từng quỵt lương của ai và không thu bất kỳ khoản phí nào. Liên hệ chị quản lý: 09xx xxx 468.",

    "CÔNG TY CỔ PHẦN XÂY DỰNG CẦN TUYỂN GẤP\n"
    "1. Kỹ sư giám sát công trình: 04 người, lương thoả thuận từ 18 triệu.\n"
    "2. Thợ hàn, thợ điện nước: 10 người, lương 450.000 – 600.000 đồng/ngày.\n"
    "3. Lái xe tải bằng C: 02 người, có phụ cấp ăn ở và xăng xe.\n"
    "Địa điểm: các tỉnh miền Trung và Tây Nguyên. Hỗ trợ chỗ ở cho người ở xa.\n"
    "Hạn nộp hồ sơ: hết ngày 30/11.",

    "T.U.Y.Ể.N cộng tác viên chốt đơn online, hoa hồng 30% mỗi đơn 🎁\n"
    "Chỉ cần đặt cọc 200k giữ chỗ, hoàn lại sau 7 ngày làm việc.\n"
    "Nhóm đã có hơn 2.000 thành viên rút tiền thành công, ảnh chuyển khoản mỗi tối.\n"
    "Inbox ngay kẻo lỡ, hoặc gọi 0 9 x x x x x 3 5 7 gặp trưởng nhóm.",

    "Trường mầm non tư thục tuyển giáo viên và bảo mẫu cho năm học mới.\n"
    "Giáo viên: tốt nghiệp trung cấp sư phạm mầm non trở lên, yêu trẻ, kiên nhẫn, sẵn sàng học hỏi.\n"
    "Bảo mẫu: nữ, tuổi từ 22 đến 45, sức khoẻ tốt, sạch sẽ, gọn gàng.\n"
    "Thu nhập 7 – 10 triệu, được hỗ trợ bữa trưa, thưởng lễ Tết, tăng lương mỗi năm.\n"
    "Thử việc 01 tháng hưởng 85% lương. Phỏng vấn vào sáng thứ Bảy hằng tuần.",

    "Mình cần tìm 5 bạn gõ văn bản, nhập dữ liệu tại nhà, mỗi trang 15k – 20k.\n"
    "Việc rất dễ, chỉ cần máy tính và chăm chỉ, ai cũng làm được 😊\n"
    "Nhận bài rồi trả bài trong ngày, thanh toán qua ví điện tử hoặc thẻ ngân hàng.\n"
    "Phí hồ sơ và tài liệu hướng dẫn là 150k, sẽ trừ dần vào lương tuần đầu.\n"
    "Bạn nào nghiêm túc thì để lại bình luận, mình sẽ nhắn riêng.",

    "Siêu thị điện máy khai trương chi nhánh mới, tuyển 20 nhân viên bán hàng và 06 thủ kho.\n"
    "Lương cứng 6,5 triệu + hoa hồng doanh số, trung bình 9 – 14 triệu mỗi tháng.\n"
    "Làm việc theo ca xoay, nghỉ 4 ngày/tháng, có đồng phục và chỗ để xe.\n"
    "Ứng viên mang theo căn cước và sơ yếu lý lịch khi đến phỏng vấn; "
    "ưu tiên người có kinh nghiệm tư vấn, giới thiệu sản phẩm.",

    "XUẤT KHẨU LAO ĐỘNG – ĐƠN HÀNG CHẾ BIẾN THỰC PHẨM\n"
    "Số lượng: 30 nam, 20 nữ, tuổi 19 – 35, không yêu cầu tay nghề, không cần ngoại ngữ.\n"
    "Lương cơ bản tương đương 32 triệu đồng, chưa tính làm thêm giờ.\n"
    "Bay nhanh sau 45 ngày, hỗ trợ vay vốn 100%, phí trọn gói cam kết thấp nhất thị trường.\n"
    "Đăng ký giữ suất trước ngày 15, cần đặt trước 5 triệu để làm thủ tục.",

    "Nhà mình ở quận nội thành cần người giúp việc ở lại, chăm bà cụ 82 tuổi còn tỉnh táo.\n"
    "Công việc: nấu ăn ba bữa, giặt giũ, dọn dẹp nhẹ nhàng, đưa bà đi dạo buổi sáng.\n"
    "Lương 9 triệu/tháng, bao ăn ở, mỗi tháng nghỉ 2 ngày, Tết thưởng thêm một tháng lương.\n"
    "Cần cô chú thật thà, điềm tĩnh, có giấy tờ tuỳ thân rõ ràng. Gọi cho chị chủ nhà sau 19 giờ.",

    "📌 Shop quần áo trẻ em tuyển bạn nữ chụp ảnh, đăng bài và trả lời khách.\n"
    "⏰ Giờ làm: 9h – 18h, nghỉ Chủ nhật. 💵 Lương 6 – 8 triệu tuỳ năng lực.\n"
    "✅ Biết chỉnh sửa ảnh cơ bản, viết lời giới thiệu hấp dẫn, sử dụng thành thạo mạng xã hội.\n"
    "✅ Được giảm 40% khi mua hàng, sinh nhật có quà, du lịch hè cùng cửa hàng.\n"
    "Gửi vài mẫu ảnh bạn đã chụp kèm lời nhắn ngắn để được hẹn lịch gặp.",

    "Cần gấp 50 người xem video, bấm thích và theo dõi kênh, trả công 5.000đ mỗi lượt 💸\n"
    "Làm càng nhiều hưởng càng nhiều, hoàn thành gói nâng cấp sẽ nhận gấp đôi.\n"
    "Bước 1: tải ứng dụng theo đường dẫn. Bước 2: nạp 300k để kích hoạt tài khoản.\n"
    "Bước 3: rút tiền về ngân hàng bất cứ lúc nào, đã có hàng nghìn người tham gia.\n"
    "Liên hệ quản trị viên qua Z@lo hoặc T-e-l-e để nhận mã mời.",
]


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("Usage: python -m src.ocr.trial_posts OUTPUT.csv")
        return 2
    path = Path(argv[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["recruitment_id", "text_base"])
        writer.writerows((f"trial_{i:02}", text) for i, text in enumerate(POSTS, 1))
    print(f"Wrote {len(POSTS)} self-written posts to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
