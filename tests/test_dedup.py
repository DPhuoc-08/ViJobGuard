import pandas as pd

from src.data.clean import preprocess
from src.data.dedup import THRESHOLDS, dedup, describe_pairs, loose_text
from src.data.text import DEFAULT_ORDER

BODY_A = ("Cửa hàng cần tuyển gấp 4 nhân viên bán hàng làm việc tại TPHCM. Ca sáng hoặc ca chiều, "
          "được đào tạo từ đầu, không cần kinh nghiệm, thưởng doanh số hằng tháng, có phụ cấp gửi xe.")
BODY_B = ("Công ty kế toán tuyển nhân viên làm sổ sách, báo cáo thuế, yêu cầu tốt nghiệp đại học "
          "chuyên ngành kế toán, ít nhất 2 năm kinh nghiệm.")
BODY_C = "Nhận gia công hàng tại nhà, thu nhập thụ động, không cần vốn, cọc trước 500k."


def make(rows):
    """rows: (id, split, label, body, phone, location)."""
    return preprocess(pd.DataFrame([
        {**{c: "" for c in DEFAULT_ORDER}, "recruitment_id": i, "split": s, "label": lab,
         "title": "Tuyển nhân viên", "body": body, "phone": phone, "location": loc}
        for i, s, lab, body, phone, loc in rows
    ]))


DF = make([
    ("1", "train", "clean", BODY_A, "09XXXXXX11", "Quận 1"),
    ("2", "train", "clean", BODY_A + " Lương 8tr.", "09XXXXXX22", "Quận 3"),
    ("3", "train", "clean", BODY_B, "09XXXXXX33", "Quận 5"),
    ("4", "val", "warning", BODY_A, "09XXXXXX44", "Quận 7"),
    ("5", "val", "seeding", BODY_C, "", ""),
    ("6", "test", "seeding", BODY_C, "", ""),
    ("7", "test", "seeding", BODY_C, "", ""),
])


def test_val_near_duplicate_of_train_is_dropped_and_clustered():
    out, _ = dedup(DF)
    r = out.set_index("recruitment_id")
    assert r.at["4", "drop_reason"] == "train_neighbor"
    assert r.at["4", "max_sim_train"] >= 0.9
    assert r.at["1", "cluster_id"] == r.at["2", "cluster_id"] == r.at["4", "cluster_id"]
    assert r.at["3", "cluster_id"] != r.at["1", "cluster_id"]


def test_train_is_never_dropped_and_unrelated_posts_kept():
    out, _ = dedup(DF)
    r = out.set_index("recruitment_id")
    assert (r.loc[r["split"] == "train", "drop_reason"] == "").all()
    assert r.at["5", "drop_reason"] == ""


def test_exact_duplicate_within_split_keeps_first():
    out, _ = dedup(DF)
    r = out.set_index("recruitment_id")
    assert r.at["6", "drop_reason"] == ""
    assert r.at["7", "drop_reason"] == "exact_dup"
    assert r.at["5", "cluster_id"] == r.at["6", "cluster_id"] == r.at["7", "cluster_id"]


def test_describe_pairs_orders_splits():
    out, pairs = dedup(DF)
    named = describe_pairs(out, pairs)
    assert set(named["splits"]) <= {"train-train", "train-val", "train-test", "val-val",
                                    "val-test", "test-test"}


def test_threshold_below_reported_bands_still_links_clusters():
    # Lỗi cũ: cặp chỉ được lấy từ min(THRESHOLDS), nên ngưỡng thấp hơn bị thiếu cạnh khi dựng cụm.
    _, pairs = dedup(DF, threshold=0.0)
    r = DF.reset_index(drop=True)
    low = pairs[pairs["sim"] < min(THRESHOLDS)].sort_values("sim").iloc[-1]
    out, _ = dedup(DF, threshold=float(low["sim"]) - 1e-3)
    assert out.at[int(low["i"]), "cluster_id"] == out.at[int(low["j"]), "cluster_id"]
    assert r.at[int(low["i"]), "recruitment_id"] != r.at[int(low["j"]), "recruitment_id"]


def test_loose_text_drops_digits_and_urls():
    assert loose_text("lương 8tr, gọi 09xxxxxx08 hoặc xem www.abc.vn/tuyen") == "lương gọi hoặc xem"
