"""Test N2 (#228). Văn bản tự soạn, không cần data/."""
import numpy as np
import pytest

from src.features import similar
from src.features.similar import (MIN_SHINGLES, THRESHOLD, build_index, load_index, query, save_index)

SHOP = ("Tuyển nhân viên bán hàng cho cửa hàng quần áo ở quận Ba\nCông việc gồm tư vấn khách, xếp hàng lên kệ, kiểm kho "
        "cuối ngày và giữ khu trưng bày gọn gàng. Ca sáng từ tám giờ đến ba giờ chiều, nghỉ một ngày mỗi tuần.")
COOK = ("Quán cơm văn phòng cần phụ bếp làm buổi trưa\nPhụ sơ chế rau củ, rửa dụng cụ, chia suất ăn theo đơn. Bao cơm trưa, "
        "trả lương vào mùng năm hằng tháng, ưu tiên người ở gần và có thể làm lâu dài với quán.")
TEACH = ("Trung tâm ngoại ngữ tìm trợ giảng lớp thiếu nhi\nHỗ trợ giáo viên điểm danh, chấm bài tập, nhắc phụ huynh lịch học. "
         "Lớp học buổi tối các ngày trong tuần, được tập huấn trước khi đứng lớp và có phụ cấp gửi xe.")
OTHER = ("Xưởng mộc cần thợ sơn có tay nghề\nChà nhám, pha màu, phun sơn lót và sơn phủ cho tủ bếp, giường và cửa gỗ. Xưởng "
         "trang bị khẩu trang phòng độc, có chỗ ở cho thợ từ tỉnh xa, thưởng thêm khi hoàn thành sớm đơn hàng.")


@pytest.fixture(scope="module")
def index():
    return build_index([SHOP, SHOP + " Liên hệ trong giờ làm việc.", COOK, TEACH])


def test_counts_similar_posts_only(index):
    r = query(index, SHOP)
    assert r.count == 2 and r.max_similarity == 1.0
    assert query(index, COOK).count == 1
    assert query(index, OTHER) == (0, query(index, OTHER).max_similarity)
    assert query(index, OTHER).max_similarity < THRESHOLD


def test_free_text_noise_is_cleaned(index):
    noisy = "🔥🔥 " + SHOP.upper().replace("\n", "<br>") + " ✅"
    assert query(index, noisy).count == 2


def test_extra_page_fields_still_match(index):
    page = SHOP + " | Địa điểm: Thành phố Hồ Chí Minh | Loại lương: theo tháng | Giới tính: không yêu cầu"
    assert query(index, page).count == 2


@pytest.mark.parametrize("text", ["", "🔥", "Tuyển nhân viên bán hàng gấp"])
def test_too_short_is_none_not_zero(index, text):
    assert query(index, text) is None


def test_short_posts_are_not_indexed():
    index = build_index(["Cần người phụ quán", SHOP])
    assert len(index.signatures) == 1
    empty = build_index([])
    assert query(empty, SHOP) == (0, 0.0)


def test_estimate_is_close_to_exact_jaccard():
    words = [f"w{i}" for i in range(600)]
    x, y = " ".join(words[:400]), " ".join(words[200:])
    sx, sy = set(similar._shingles(x)), set(similar._shingles(y))
    exact = len(sx & sy) / len(sx | sy)
    assert query(build_index([x]), y).max_similarity == pytest.approx(exact, abs=0.12)    # khoảng 4 độ lệch chuẩn


def test_long_text_is_chunked_without_changing_the_signature(index, monkeypatch):
    s = similar._shingles(" ".join(f"w{i}" for i in range(3000)))
    whole = similar._signature(s, index.a, index.b)
    monkeypatch.setattr(similar, "CHUNK", 7)
    assert (similar._signature(s, index.a, index.b) == whole).all()


def test_saved_index_holds_only_hash_bytes(index, tmp_path):
    path = tmp_path / "similar.npz"
    save_index(index, path)
    with np.load(path, allow_pickle=False) as f:
        assert set(f.files) == {"version", "shingle", "signatures", "a", "b"}
        assert f["signatures"].dtype == np.uint8 and f["signatures"].shape == (4, similar.N_HASHES)
    assert query(load_index(path), SHOP) == query(index, SHOP)


def test_row_order_does_not_reveal_input_order(index):
    again = build_index([TEACH, COOK, SHOP + " Liên hệ trong giờ làm việc.", SHOP])
    assert (again.signatures == index.signatures).all()


def test_index_from_other_settings_is_rejected(index, tmp_path, monkeypatch):
    path = tmp_path / "similar.npz"
    monkeypatch.setattr(similar, "SHINGLE", 4)
    save_index(index, path)
    monkeypatch.undo()
    with pytest.raises(ValueError, match="rebuild"):
        load_index(path)
    with pytest.raises(ValueError, match="npz"):
        save_index(index, tmp_path / "similar.bin")


def test_min_shingles_boundary(index):
    words = [f"w{i}" for i in range(MIN_SHINGLES + 2)]
    assert query(index, " ".join(words)) is not None
    assert query(index, " ".join(words[:-1])) is None


def test_count_prints_totals_only(index, tmp_path, capsys):
    save_index(index, tmp_path / "i.npz")
    for name, text in {"a": SHOP, "b": OTHER, "c": "ngắn"}.items():
        (tmp_path / f"{name}.txt").write_text(text, encoding="utf-8")
    similar.count(tmp_path / "i.npz", tmp_path)
    out = capsys.readouterr().out
    assert out.startswith("texts: 3, too short: 1, with similar train posts: 1,") and "Tuyển" not in out
