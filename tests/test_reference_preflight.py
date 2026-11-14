import hashlib
import pytest
from src.ocr.reference_preflight import inventory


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
