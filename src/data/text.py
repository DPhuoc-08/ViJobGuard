"""Ghép các trường của một tin tuyển dụng thành một chuỗi văn bản.

Đây là hàm ghép DUY NHẤT của dự án: baseline, PhoBERT, đặc trưng rủi ro và app
đều gọi build_text() để văn bản lúc huấn luyện và lúc chạy giống hệt nhau.

Mặc định theo kiểu ViReCAX: các trường xếp theo 4 nhóm TITLE → DESC → COMPANY → OTHER,
mỗi trường có tên đứng trước ("Tiêu đề: ..."), trường thiếu ghi "(trống)".
Hàm chỉ ghép, không làm sạch (bỏ HTML, NFC, chữ thường... là việc của clean.py).
ViReCAX phân cách bằng [SEP]; mặc định ở đây là " | " (cho TF-IDF), với PhoBERT
truyền sep=" </s> ".

    python -m src.data.text      # in ví dụ và thống kê độ dài
"""
from collections.abc import Mapping, Sequence

import pandas as pd

# Nhóm trường theo bảng aspect của paper (paper_summary.md, mục 3.2).
# Cột `contact_type` trong dữ liệu thực chất là loại hợp đồng (paper gọi là contract_type).
ASPECT_FIELDS = {
    "TITLE": ("title", "job_type"),
    "DESC": ("body", "experience", "education", "certification", "benefit"),
    "COMPANY": ("company_name", "location", "phone", "contact_name"),
    "OTHER": ("vacancy", "contact_type", "salary_type", "min_salary", "max_salary",
              "gender", "min_age", "max_age"),
}

MARKERS = {
    "title": "Tiêu đề", "job_type": "Ngành nghề",
    "body": "Mô tả", "experience": "Kinh nghiệm", "education": "Học vấn",
    "certification": "Chứng chỉ", "benefit": "Quyền lợi",
    "company_name": "Công ty", "location": "Địa điểm",
    "phone": "Điện thoại", "contact_name": "Người liên hệ",
    "vacancy": "Số lượng tuyển", "contact_type": "Hình thức", "salary_type": "Loại lương",
    "min_salary": "Lương tối thiểu", "max_salary": "Lương tối đa",
    "gender": "Giới tính", "min_age": "Tuổi tối thiểu", "max_age": "Tuổi tối đa",
}

DEFAULT_ORDER = tuple(f for group in ASPECT_FIELDS.values() for f in group)
# Mặc định dùng đủ mọi trường như ViReCAX. phone và contact_name đã bị tác giả che
# (09XXXXXX08, M.D) nhưng vẫn giữ: có hay không có liên hệ cũng là tín hiệu.
DEFAULT_FIELDS = DEFAULT_ORDER

# Cột nhãn: đưa vào văn bản là rò rỉ nhãn.
LABEL_COLS = ("label", "explanation", "title_aspect", "desc_aspect",
              "company_aspect", "other_aspect")


def build_text(
    row: Mapping[str, str],
    fields: Sequence[str] = DEFAULT_FIELDS,
    order: Sequence[str] = DEFAULT_ORDER,
    markers: bool = True,
    sep: str = " | ",
    empty: str = "(trống)",
) -> str:
    """Ghép một tin (dict hoặc một dòng DataFrame) thành chuỗi.

    fields: các trường được dùng. order: thứ tự ghép (trường nào trong `fields`
    nhưng không có trong `order` sẽ báo lỗi). markers: có ghi tên trường hay không.
    """
    leaked = set(fields) & set(LABEL_COLS)
    if leaked:
        raise ValueError(f"label columns must not be used as input: {sorted(leaked)}")
    unknown = set(fields) - set(order)
    if unknown:
        raise ValueError(f"fields not in order: {sorted(unknown)}")

    parts = []
    for f in order:
        if f not in fields:
            continue
        value = str(row.get(f, "") or "").strip() or empty
        parts.append(f"{MARKERS[f]}: {value}" if markers else value)
    return sep.join(parts)


def build_texts(df: pd.DataFrame, **kwargs) -> pd.Series:
    """build_text() cho cả DataFrame, giữ nguyên index."""
    return pd.Series([build_text(r, **kwargs) for r in df.to_dict("records")],
                     index=df.index, name="text")


if __name__ == "__main__":
    from src.data.load import load_all

    df = load_all()
    df["text"] = build_texts(df)
    print("Example (first train row):\n")
    print(df.loc[df["split"] == "train", "text"].iloc[0][:600], "...\n")
    n_words = df["text"].str.split().str.len()
    print("Words per post (whitespace split, before cleaning):")
    print(n_words.groupby(df["label"]).describe(percentiles=[0.5, 0.9]).round(0).to_string())
