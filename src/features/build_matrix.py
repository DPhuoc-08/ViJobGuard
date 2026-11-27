"""Ma trận đặc trưng rủi ro cho mô hình kết hợp (#116, F2; dùng ở #125, M4).

Bốn nhóm, đúng bốn nhóm ablation của M4 (plan-to-w10 mục 3):
- `missing`:     19 cờ `missing_<field>` và `n_missing` (risk.py, spec #34 mục 3).
- `salary`:      lương không đọc được, log lương trung điểm, lương lệch cao so với trung vị ngành
                 (salary.py #17, salary_deviation.py #22).
- `keyword`:     6 nhóm từ khóa phí, giấy tờ, liên hệ ngoài, thúc ép (risk.py, spec mục 4–9).
- `obfuscation`: 6 loại chữ bị che giấu (obfuscation.py #48).

Đặc trưng chỉ thấy những gì có trong dạng đầu vào (INPUT_FORMATS, plan-to-w10 v4 mục 5):
- Văn bản cho `keyword` và `obfuscation` là `build_texts(df, input_format=...)` trên các trường đã làm sạch nền,
  còn chữ hoa, emoji và chữ kiểu (chưa qua P0). Với "structured" văn bản này trùng cột `text_base`.
- `missing` chỉ có nghĩa ở "structured" (chỉ dạng này ghi "(trống)"); xin nhóm này ở dạng khác thì báo lỗi.
  M4 ghi `oof_page`, `oof_post` bằng biến thể bỏ nhóm cờ thiếu.
- `salary` chỉ đọc các trường lương/ngành nằm trong dạng đó. Dạng "post" (tiêu đề + mô tả) không có trường lương,
  nên mọi tin được coi như không ghi lương; ngành trống thì dùng trung vị chung.
- Văn bản tự do (app, OCR): `transform_free_text()` dùng nguyên văn bản (không qua build_text()), không có
  trường nào nên lương xử lý như dạng "post"; nhóm `missing` không dùng được.

Học từ dữ liệu, chỉ trong `fit` (trên phần train của fold, rồi áp cho fold còn lại):
từ vựng của obfuscation, trung vị lương theo ngành, và StandardScaler. Không đọc nhãn.

    fm = FeatureMatrix(groups=("salary", "keyword", "obfuscation")).fit(train_fold)
    X = fm.transform(held_fold, input_format="page")        # (n, fm.n_features_), float32
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from src.data.text import DEFAULT_ORDER, INPUT_FORMATS, build_texts
from src.features import obfuscation
from src.features.risk import KEYWORD_FEATURES, MISSING_COLS, extract_risk
from src.features.salary import add_salary_columns
from src.features.salary_deviation import HIGH_RATIO, deviation_flags, fit_job_stats

GROUPS = ("missing", "salary", "keyword", "obfuscation")
SALARY_FIELDS = ("min_salary", "max_salary", "salary_type", "job_type")
GROUP_COLS = {
    "missing": MISSING_COLS + ("n_missing",),
    "salary": ("salary_unreadable", "salary_mid_log", "salary_high"),
    "keyword": KEYWORD_FEATURES,
    "obfuscation": tuple(f"obf_{c}" for c in obfuscation.CATEGORIES),
}
COUNT_COLS = ("n_missing",) + KEYWORD_FEATURES          # số đếm (cùng obf_*): log1p cho bớt lệch; cờ 0/1 giữ nguyên


def _check_groups(groups) -> tuple[str, ...]:
    groups = tuple(groups)
    unknown = [g for g in groups if g not in GROUPS]
    if unknown or not groups or len(set(groups)) != len(groups):
        raise ValueError(f"groups must be a non-empty subset of {GROUPS}, got {groups}")
    return tuple(g for g in GROUPS if g in groups)      # thứ tự cột cố định, không phụ thuộc thứ tự truyền vào


def visible_fields(input_format: str) -> tuple[str, ...]:
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"unknown input_format {input_format!r}; expected one of {tuple(INPUT_FORMATS)}")
    return tuple(INPUT_FORMATS[input_format].get("fields", DEFAULT_ORDER))


def _salary_view(df: pd.DataFrame, input_format: str) -> pd.DataFrame:
    """Các trường lương/ngành như dạng đầu vào cho thấy: trường không có trong dạng đó thì để trống."""
    shown = set(visible_fields(input_format))
    return pd.DataFrame({c: (df[c] if c in shown else "") for c in SALARY_FIELDS}, index=df.index)


def _salary_frame(view: pd.DataFrame, job_stats) -> pd.DataFrame:
    sal = add_salary_columns(view)
    out = pd.DataFrame(index=view.index)
    out["salary_unreadable"] = (sal["salary_status"] != "ok").astype(float)
    out["salary_mid_log"] = np.log1p(sal["salary_mid"].clip(lower=0)).fillna(0.0)   # không có lương → 0, cờ ở cột trên
    out["salary_high"] = deviation_flags(sal, job_stats, ratio=HIGH_RATIO)["high"].astype(float)
    return out


def _text_frame(texts: pd.Series, groups, vocab) -> pd.DataFrame:
    parts = []
    if "missing" in groups or "keyword" in groups:
        risk = extract_risk(texts).astype(float)
        cols = [c for g in ("missing", "keyword") if g in groups for c in GROUP_COLS[g]]
        parts.append(risk[cols])
    if "obfuscation" in groups:
        counts = [{f"obf_{c}": 0.0 for c in obfuscation.CATEGORIES} for _ in range(len(texts))]
        for row, text in zip(counts, texts):
            for kind, _ in obfuscation.detect(text, vocab):
                row[f"obf_{kind}"] += 1
        parts.append(pd.DataFrame(counts, index=texts.index))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=texts.index)


class FeatureMatrix(BaseEstimator, TransformerMixin):
    """DataFrame của file split (các trường đã làm sạch nền) → ma trận đặc trưng đã chuẩn hóa.

    fit học từ vựng obfuscation, trung vị lương theo ngành và scaler, chỉ trên dữ liệu truyền vào
    (dạng "structured"). transform nhận dạng đầu vào để dựng văn bản và chọn trường lương nhìn thấy được.
    """

    def __init__(self, groups=GROUPS):
        self.groups = groups

    # --------------------------------------------------------------- thô (chưa chuẩn hóa)
    def _raw(self, texts: pd.Series, salary_view: pd.DataFrame, structured: bool, where: str) -> pd.DataFrame:
        groups = _check_groups(self.groups)
        if "missing" in groups and not structured:
            raise ValueError(f"group 'missing' only exists for input_format 'structured', not {where}; "
                             "drop it for page/post/free text (plan-to-w10 v4, M4)")
        parts = [_text_frame(texts, groups, getattr(self, "vocab_", None))]
        if "salary" in groups:
            parts.append(_salary_frame(salary_view, self.job_stats_))
        raw = pd.concat(parts, axis=1)[[c for g in groups for c in GROUP_COLS[g]]].astype(float)
        for c in raw.columns:
            if c in COUNT_COLS or c.startswith("obf_"):
                raw[c] = np.log1p(raw[c])
        return raw

    def raw_frame(self, df: pd.DataFrame, input_format: str = "structured") -> pd.DataFrame:
        """Đặc trưng thô (số đếm đã log1p, chưa chuẩn hóa) của các tin trong file split ở một dạng đầu vào."""
        texts = build_texts(df, input_format=input_format)
        return self._raw(texts, _salary_view(df, input_format), input_format == "structured", repr(input_format))

    def raw_free_text(self, texts) -> pd.DataFrame:
        """Như raw_frame cho văn bản tự do (app, OCR) đã làm sạch nền, chưa P0. Không đi qua build_text():
        văn bản dùng nguyên, không có trường nào nên coi như tin không ghi lương và ngành (giống dạng "post")."""
        texts = pd.Series(list(texts), dtype=object).fillna("").astype(str)
        empty = pd.DataFrame({c: [""] * len(texts) for c in SALARY_FIELDS}, index=texts.index)
        return self._raw(texts, empty, False, "free text")

    # --------------------------------------------------------------- sklearn API
    def fit(self, df: pd.DataFrame, y=None):
        groups = _check_groups(self.groups)
        if "obfuscation" in groups:
            self.vocab_ = obfuscation.fit_vocabulary(build_texts(df, input_format="structured"))
        if "salary" in groups:
            self.job_stats_ = fit_job_stats(_salary_view(df, "structured"))
        raw = self.raw_frame(df, "structured")
        self.feature_names_ = list(raw.columns)
        self.scaler_ = StandardScaler().fit(raw.to_numpy())
        return self

    def transform(self, df: pd.DataFrame, input_format: str = "structured") -> np.ndarray:
        return self.scaler_.transform(self.raw_frame(df, input_format).to_numpy()).astype(np.float32)

    def transform_free_text(self, texts) -> np.ndarray:
        return self.scaler_.transform(self.raw_free_text(texts).to_numpy()).astype(np.float32)

    @property
    def n_features_(self) -> int:
        return len(self.feature_names_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_, dtype=object)
