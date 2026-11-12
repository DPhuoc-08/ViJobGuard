import io
import tarfile

import pytest

from src.ocr.prepare_models import extract_model, missing_assets


def test_empty_model_folder_is_not_ready(tmp_path):
    missing = missing_assets(tmp_path)
    assert any("vgg_transformer.pth" in name for name in missing)
    assert any("pdiparams" in name for name in missing)


def test_paddle_archive_layout_is_extracted_into_the_requested_model_dir(tmp_path):
    archive = tmp_path / "model.tar"
    data = b"Global: {}\n"
    with tarfile.open(archive, "w") as handle:
        info = tarfile.TarInfo("model/inference.yml")
        info.size = len(data)
        handle.addfile(info, io.BytesIO(data))
    extract_model(archive, tmp_path / "installed")
    assert (tmp_path / "installed/inference.yml").read_bytes() == data


def test_archive_cannot_extract_outside_staging(tmp_path):
    archive = tmp_path / "unsafe.tar"
    with tarfile.open(archive, "w") as handle:
        handle.addfile(tarfile.TarInfo("../../outside"), io.BytesIO(b""))
    with pytest.raises(ValueError, match="unsafe"):
        extract_model(archive, tmp_path / "installed")
    assert not (tmp_path / "outside").exists()
