"""Test script đóng ZIP nộp bài (#224, R4). Không cần data/: dùng danh sách file giả."""
import zipfile

import pytest

from scripts.make_zip import blocking_problems, build, exclusion_reason, write_zip


@pytest.mark.parametrize("path, reason", [
    ("data/splits/v2/train.csv", "excluded folder"),
    ("checkpoints/b8_lr.joblib", "excluded folder"),
    ("models/b8_lr/meta.json", "excluded folder"),
    ("src/x/model.safetensors", "weights or archive"),
    ("dist/old.zip", "excluded folder"),
    ("app/.env", "credentials file"),
    ("data_tools/kaggle.json", "credentials file"),
    ("src/ocr/samples/post.jpg", "image outside reports/ and docs/"),
    ("notebooks/a.ipynb", "notebook (may hold output cells)"),
])
def test_excluded_paths(path, reason):
    assert exclusion_reason(path) == reason


@pytest.mark.parametrize("path", ["src/models/svm.py", "reports/progress1/figures/H2_missing_heatmap.png",
                                  "docs/data_card.md", "preds/svm/val.csv", "reports/progress1/results.csv"])
def test_kept_paths(path):
    assert exclusion_reason(path) is None


def test_no_preds_flag():
    assert exclusion_reason("preds/svm/val.csv", keep_preds=False) == "--no-preds"


def test_preds_csv_is_not_blocked():
    assert blocking_problems("preds/svm/val.csv", b"recruitment_id,p_clean,p_warning,p_seeding\n1,0.2,0.3,0.5\n") == []


def test_virecax_like_csv_blocks():
    probs = blocking_problems("reports/x.csv", "recruitment_id,title,label\n1,Tuyển,clean\n".encode())
    assert len(probs) == 1 and "label" in probs[0] and "title" in probs[0]


@pytest.mark.parametrize("secret", [b"token = hf_" + b"a" * 34, b"ghp_" + b"B" * 36,
                                    b'{"username": "x", "key": "' + b"0" * 32 + b'"}',
                                    b"-----BEGIN OPENSSH PRIVATE KEY-----"])
def test_secrets_block(secret):
    assert blocking_problems("src/config.py", b"x = 1\n" + secret) != []


def test_ordinary_code_passes():
    assert blocking_problems("src/a.py", b"hf_hub_download(repo, name)\nkey = 'value'\n") == []


def test_build_and_zip_are_deterministic(tmp_path):
    members = [("src/a.py", b"print('a')\n"), ("data/train.csv", b"title\nx\n"), ("README.md", b"# r\n")]
    keep, dropped, problems = build(members)
    assert [p for p, _ in keep] == ["src/a.py", "README.md"] and dropped == [("data/train.csv", "excluded folder")]
    assert problems == []          # file trong data/ bị loại trước khi xét cột
    h1 = write_zip(keep, tmp_path / "a.zip", "P")
    h2 = write_zip(list(reversed(keep)), tmp_path / "b.zip", "P")
    assert h1 == h2
    with zipfile.ZipFile(tmp_path / "a.zip") as z:
        assert z.namelist() == ["P/README.md", "P/src/a.py"]
        assert z.read("P/src/a.py") == b"print('a')\n"
