import pandas as pd
import pytest

from src.data.text import DEFAULT_ORDER
from src.eda import missing
from src.eda.missing import missing_table


def make():
    rows = []
    for lab, company in [("clean", "Cty A"), ("clean", "Cty B"), ("warning", ""), ("warning", "Cty C"),
                         ("seeding", "Cty D")]:
        rows.append({**{f: "x" for f in DEFAULT_ORDER}, "label": lab, "company_name": company,
                     "experience": "Không yêu cầu"})
    return pd.DataFrame(rows)


def test_missing_table_counts_only_empty_cells_and_keeps_order():
    t = missing_table(make())
    assert list(t.index) == list(DEFAULT_ORDER)
    assert list(t.columns) == ["clean", "warning", "seeding"]
    assert t.at["company_name", "warning"] == 0.5
    assert t.at["company_name", "clean"] == 0.0
    assert t.at["experience", "clean"] == 0.0  # "Không yêu cầu" là có điền


def test_append_result_writes_once_per_day(tmp_path, monkeypatch):
    path = tmp_path / "results.csv"
    path.write_text("ngay,nguoi,ma,mo_ta,gia_thuyet,phien_ban_du_lieu,che_do,macro_f1,ktc95,"
                    "delta_f1_p0,f1_clean,f1_warning,f1_seeding,ghi_chu\n")
    res = {"macro_f1": 0.5, "fold_sd": 0.01, "majority_macro_f1": 0.2,
           "per_class": {"clean": 0.5, "warning": 0.6, "seeding": 0.4}}
    assert missing.append_result(res, path) is True
    assert missing.append_result(res, path) is False
    rows = pd.read_csv(path)
    assert len(rows) == 1 and rows.loc[0, "ma"] == missing.RUN_ID
    assert rows.loc[0, "f1_warning"] == pytest.approx(0.6)
