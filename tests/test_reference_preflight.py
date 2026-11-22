import hashlib
import pytest
from src.ocr.reference_preflight import inventory, main


def test_complete_pairs_preserve_source_hash_and_markers(tmp_path):
    (tmp_path / 'real_001.png').write_bytes(b'image source')
    raw = 'Việc làm [?]\n'.encode('utf-8')
    (tmp_path / 'real_001.txt').write_bytes(raw)
    row, = inventory(tmp_path, tmp_path, 1)
    assert row['reference_sha256'] == hashlib.sha256(raw).hexdigest()
    assert row['image_sha256'] == hashlib.sha256(b'image source').hexdigest()
    assert row['uncertainty_markers'] == 1


def test_incomplete_references_are_not_scored(tmp_path):
    for i in (1, 2):
        (tmp_path / f'real_{i:03}.png').write_bytes(b'image')
    (tmp_path / 'real_001.txt').write_text('Text')
    with pytest.raises(ValueError, match='Missing 1 reference.*real_002'):
        inventory(tmp_path, tmp_path, 2)


@pytest.mark.parametrize('text', ['\ufeffText', '', 'Vie\u0323\u0302c'])
def test_invalid_reference_encoding_or_normalization_is_rejected(tmp_path, text):
    (tmp_path / 'real_001.png').write_bytes(b'image')
    (tmp_path / 'real_001.txt').write_text(text, encoding='utf-8')
    with pytest.raises(ValueError, match='UTF-8/NFC'):
        inventory(tmp_path, tmp_path, 1)


def test_webp_is_supported_and_duplicate_stems_are_rejected(tmp_path):
    (tmp_path / "real_001.webp").write_bytes(b"image")
    (tmp_path / "real_001.txt").write_text("Reference", encoding="utf-8")
    assert inventory(tmp_path, tmp_path, 1)[0]["image_id"] == "real_001"
    (tmp_path / "real_001.png").write_bytes(b"duplicate")
    with pytest.raises(ValueError, match="Duplicate original image files for real_001"):
        inventory(tmp_path, tmp_path, 1)


@pytest.mark.parametrize("name", ["real_001.png", "real_001.txt", "extra.txt"])
@pytest.mark.parametrize("dangling", [False, True])
def test_preflight_refuses_symlinked_inputs(tmp_path, name, dangling):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "real_001.png").write_bytes(b"image")
    (inputs / "real_001.txt").write_text("Reference", encoding="utf-8")
    link = inputs / name
    link.unlink(missing_ok=True)
    target = tmp_path / "outside"
    if not dangling:
        target.write_bytes(b"outside")
    link.symlink_to(target)
    with pytest.raises(ValueError, match="Symlink not allowed"):
        inventory(inputs, inputs, 1)


@pytest.mark.parametrize("target_kind", ["file", "directory", "dangling_symlink"])
def test_preflight_out_refuses_existing_paths(tmp_path, monkeypatch, target_kind):
    (tmp_path / "real_001.png").write_bytes(b"image")
    (tmp_path / "real_001.txt").write_text("Reference", encoding="utf-8")
    output = tmp_path / "inventory.json"
    missing = tmp_path / "missing"
    if target_kind == "file":
        output.write_text("keep", encoding="utf-8")
    elif target_kind == "directory":
        output.mkdir()
    else:
        output.symlink_to(missing)
    monkeypatch.setattr("sys.argv", ["reference_preflight", str(tmp_path), str(tmp_path), "--expected", "1",
                                     "--out", str(output)])
    with pytest.raises(FileExistsError, match="overwrite"):
        main()
    if target_kind == "file":
        assert output.read_text(encoding="utf-8") == "keep"
    elif target_kind == "directory":
        assert output.is_dir()
    else:
        assert output.is_symlink() and not missing.exists()
