"""Review imports use synthetic files; no recruitment data is required."""
import hashlib
import json
from pathlib import Path

import pytest

from src.ocr.reference_review import import_review


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def inputs(tmp_path):
    images = tmp_path / 'images'; images.mkdir()
    candidates = tmp_path / 'candidates'; candidates.mkdir()
    items = []
    for n in range(1, 5):
        ident = f'real_{n:03d}'
        image = f'synthetic image {n}'.encode()
        text = f'Synthetic reference {n}\n'.encode()
        (images / f'{ident}.png').write_bytes(image)
        (candidates / f'{ident}.txt').write_bytes(text)
        if n > 1:
            items.append(dict(id=ident, approved=True, base_sha=sha(text), current_base_sha=sha(text),
                              img_sha=sha(image), at='2026-11-15T05:00:00Z', text=text.decode()))
    review = tmp_path / 'review.json'
    doc = dict(reviewer='Dat', items=items)
    output = tmp_path / 'reviewed'
    return review, images, candidates, output, doc


def run(inputs):
    review, images, candidates, output, doc = inputs
    review.write_text(json.dumps(doc))
    return import_review(review, images, candidates, output, 'Dat', expected=4, legacy_count=1)


def test_success_preserves_legacy_and_records_actual_edit(inputs):
    _, images, candidates, output, doc = inputs
    before = {p: p.read_bytes() for folder in (images, candidates) for p in folder.iterdir()}
    doc['items'][0]['text'] = 'Human corrected reference\n'
    result = run(inputs)
    assert result['reviewed_count'] == 3
    assert result['items'][0]['edited'] is True
    assert (output/'originals/real_001.txt').read_bytes() == before[candidates/'real_001.txt']
    assert (output/'originals/real_002.txt').read_text() == 'Human corrected reference\n'
    assert len((output/'TRANSCRIPTS_SHA256SUMS').read_text().splitlines()) == 4
    assert all(p.read_bytes() == raw for p, raw in before.items())


@pytest.mark.parametrize('mutation,match', [
    (lambda d: d['items'][0].update(approved=False), 'approval is missing'),
    (lambda d: d['items'][0].update(base_sha='stale'), 'changed since review'),
    (lambda d: d['items'][0].update(img_sha='stale'), 'Image changed'),
    (lambda d: d['items'][0].update(current_base_sha='stale'), 'changed since review'),
    (lambda d: d['items'][0].update(at='yesterday'), 'timestamp'),
    (lambda d: d['items'][0].update(text='e\u0301'), 'NFC'),
    (lambda d: d['items'][0].update(text='\ufeffreference'), 'BOM'),
    (lambda d: d['items'][0].update(text='  '), 'nonempty'),
    (lambda d: d.update(reviewer='Other'), 'author'),
    (lambda d: d['items'].append(d['items'][0]), 'unique'),
    (lambda d: d['items'].pop(), 'complete'),
])
def test_invalid_review_writes_nothing(inputs, mutation, match):
    mutation(inputs[-1])
    with pytest.raises(ValueError, match=match):
        run(inputs)
    assert not inputs[3].exists()


def test_changed_candidate_and_image_are_rejected(inputs):
    review, images, candidates, output, doc = inputs
    review.write_text(json.dumps(doc))
    (candidates/'real_002.txt').write_text('Changed after page was generated\n')
    with pytest.raises(ValueError, match='Candidate reference changed'):
        import_review(review, images, candidates, output, 'Dat', expected=4, legacy_count=1)
    assert not output.exists()


def test_output_cannot_be_overwritten(inputs):
    inputs[3].mkdir()
    sentinel = inputs[3]/'keep.txt'; sentinel.write_text('keep')
    with pytest.raises(FileExistsError):
        run(inputs)
    assert sentinel.read_text() == 'keep'
