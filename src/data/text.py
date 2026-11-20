"""Ghép các trường của một tin tuyển dụng thành một chuỗi văn bản.

Đây là hàm ghép DUY NHẤT của dự án: baseline, PhoBERT và đặc trưng rủi ro đều gọi
build_text() trên các trường của tin, để văn bản giống hệt nhau giữa các mô hình.

Mặc định theo kiểu ViReCAX: các trường xếp theo 4 nhóm TITLE → DESC → COMPANY → OTHER,
mỗi trường có tên đứng trước ("Tiêu đề: ..."), trường thiếu ghi "(trống)".
Hàm chỉ ghép, không làm sạch (bỏ HTML, NFC, chữ thường... là việc của clean.py).
ViReCAX phân cách bằng [SEP]; mặc định ở đây là " | " (cho TF-IDF), với PhoBERT
truyền sep=" </s> ".

Ba dạng đầu vào (INPUT_FORMATS, plan-to-w10 v4 mục 5), cùng một tin, chỉ khác cách ghép:
- "structured" (S): mặc định ở trên. Dạng huấn luyện và đánh giá chính, so được với ViReCAX.
- "page" (P): chỉ các trường có giá trị, có tên trường. Mô phỏng ảnh chụp trang tuyển dụng.
- "post" (T): chỉ tiêu đề + mô tả, không tên trường. Mô phỏng bài đăng mạng xã hội.
P và T là điều kiện kiểm tra độ bền (chỉ đo trên OOF và test), không có "(trống)".

Văn bản tự do (người dùng dán, đầu ra OCR) KHÔNG đi qua build_text(): không có trường nào để
ghép, và ghi "(trống)" cho các trường còn lại làm mô hình đoán sai hàng loạt. Dùng
src.data.clean.preprocess_free_text().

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
    skip_empty: bool = False,
) -> str:
    """Ghép một tin (dict hoặc một dòng DataFrame) thành chuỗi.

    fields: các trường được dùng. order: thứ tự ghép (trường nào trong `fields`
    nhưng không có trong `order` sẽ báo lỗi). markers: có ghi tên trường hay không.
    skip_empty: bỏ hẳn trường không có giá trị thay vì ghi `empty`.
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
        value = str(row.get(f, "") or "").strip()
        if not value:
            if skip_empty:
                continue
            value = empty
        parts.append(f"{MARKERS[f]}: {value}" if markers else value)
    return sep.join(parts)


# Tham số build_text() của từng dạng đầu vào. Muốn đổi dạng nào thì sửa ở đây, không tự ghép ở nơi khác.
INPUT_FORMATS = {
    "structured": {},
    "page": {"skip_empty": True},
    "post": {"fields": ("title", "body"), "markers": False, "skip_empty": True},
}


def format_kwargs(input_format: str = "structured", **kwargs) -> dict:
    """Tham số build_text() của một dạng đầu vào; kwargs (ví dụ sep của PhoBERT) ghi đè thêm."""
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"unknown input_format {input_format!r}; expected one of {list(INPUT_FORMATS)}")
    clash = set(kwargs) & set(INPUT_FORMATS[input_format])
    if clash:
        raise ValueError(f"{sorted(clash)} are fixed by input_format={input_format!r}")
    return {**INPUT_FORMATS[input_format], **kwargs}


def build_texts(df: pd.DataFrame, input_format: str = "structured", **kwargs) -> pd.Series:
    """build_text() cho cả DataFrame, giữ nguyên index. input_format: một khóa của INPUT_FORMATS."""
    kw = format_kwargs(input_format, **kwargs)
    return pd.Series([build_text(r, **kw) for r in df.to_dict("records")],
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
