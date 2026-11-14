"""Validate a private, freshly captured recruitment screenshot dataset (#43).

python -m src.ocr.real_dataset --dataset data/ocr_pairs/real
This checks recorded evidence and file integrity, not vacancy authenticity or
cloud access. It never opens project splits or contacts any website.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image

EXPECTED_IMAGES = 300  # real_001–real_300 (#43, nâng từ 30 lên 300 ngày 13/11/2026)
SOURCE_TYPES = {'public_facebook_recruitment_group', 'public_facebook_recruitment_page',
                'recruitment_website'}
REQUIRED = ('image_id', 'image_path', 'image_sha256', 'source_url', 'source_type',
            'source_public', 'captured_at', 'capture_date', 'capture_method',
            'capture_evidence_path', 'background', 'font_style', 'has_emoji',
            'emoji_evidence', 'has_obfuscated_text', 'obfuscation_evidence',
            'review_status', 'legacy_pilot_relation')


def parse_capture_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('Capture timestamp must include its timezone')
    return parsed


def local_path(root: Path, value: str) -> Path:
    relative = Path(value)
    if not value or relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Evidence/image path must be a non-empty relative path')
    resolved = (root/relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError('Evidence/image path escapes dataset root')
    return resolved


def obfuscation_pattern(value: str) -> bool:
    return bool(re.search(r'(?:[^\W\d_]\.){2,}[^\W\d_]|(?<!\d)(?:\d[ .-]){3,}\d', value, re.UNICODE))


def normalized_url(value: str) -> str:
    """So sánh URL nguồn: bỏ khoảng trắng, chữ hoa ở host và dấu / cuối."""
    parts = urlparse(value.strip())
    return parts._replace(netloc=parts.netloc.lower(), path=parts.path.rstrip('/') or '/').geturl()


def validate_dataset(root: Path, expected_count: int = EXPECTED_IMAGES) -> dict:
    root = Path(root)
    errors = []
    report = dict(valid=False, expected_images=expected_count, rows=0, image_ids=[],
                  emoji_image_ids=[], obfuscation_image_ids=[], duplicate_source_urls=0,
                  source_type_counts={}, captured_at_range=[], errors=errors,
                  source_review='Recorded manual review; not authenticated by this validator',
                  drive_verified=False)
    try:
        with (root/'real_meta.csv').open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            missing = sorted(set(REQUIRED)-set(reader.fieldnames or []))
            if missing:
                errors.append('Missing metadata columns: '+', '.join(missing))
                return report
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        errors.append(f'Cannot read metadata: {type(exc).__name__}')
        return report
    report['rows'] = len(rows)
    ids = [r['image_id'] for r in rows]
    report['image_ids'] = ids
    expected = [f'real_{i:03}' for i in range(1, expected_count+1)]
    if len(rows) != expected_count or sorted(ids) != expected:
        errors.append(f'Final dataset must contain exactly real_001 through real_{expected_count:03}')
    # Mỗi ảnh là một tin khác nhau: URL nguồn không được trùng (kể cả khác dấu / cuối)
    seen_urls, duplicate_ids = {}, []
    for row in rows:
        key = normalized_url(row['source_url'])
        if key in seen_urls:
            duplicate_ids.append(f"{row['image_id']} (same as {seen_urls[key]})")
        else:
            seen_urls[key] = row['image_id']
    report['duplicate_source_urls'] = len(duplicate_ids)
    if duplicate_ids:
        errors.append('Duplicate source_url: '+', '.join(duplicate_ids))
    counts = {}
    for row in rows:
        counts[row['source_type']] = counts.get(row['source_type'], 0)+1
    report['source_type_counts'] = dict(sorted(counts.items()))
    file_hashes, pixel_hashes, used_images, stamps = set(), set(), set(), []
    now = datetime.now(timezone.utc)
    for row in rows:
        ident = row['image_id']
        def fail(message):
            errors.append(f'{ident}: {message}')
        url = urlparse(row['source_url'])
        if url.scheme != 'https' or not url.hostname or url.username or url.password:
            fail('Source must be a credential-free HTTPS URL')
        if row['source_type'] not in SOURCE_TYPES or row['source_public'] != 'yes':
            fail('Source must be a publicly accessible recruitment group or recruitment website')
        if row['capture_method'] not in {'browser_screenshot', 'desktop_screenshot'}:
            fail('A fresh screenshot capture method is required; imported assets do not qualify')
        if row.get('capture_date_basis') in {'collection_date', 'download_date'} or row.get('capture_date_status') == 'user_defined_download_date_convention':
            fail('Download/collection date proxies are not capture evidence')
        if row['review_status'] != 'visually_checked':
            fail('Source, visible job content and date evidence must be visually checked')
        if row['legacy_pilot_relation'] not in {'new_capture_no_pilot_reference', 'verified_legacy_original'}:
            fail('Relation to the ten-image pilot must be recorded explicitly')
        if row['legacy_pilot_relation'] == 'verified_legacy_original' and not row.get('legacy_pilot_id'):
            fail('A reused pilot image needs its verified original pilot ID')
        try:
            timestamp = parse_capture_timestamp(row['captured_at'])
            stamps.append((timestamp, row['captured_at']))
            if date.fromisoformat(row['capture_date']) != timestamp.date():
                fail('capture_date differs from the local date of captured_at')
            if timestamp > now+timedelta(minutes=5):
                fail('Capture time is in the future')
        except ValueError:
            fail('A valid capture date and timezone-aware capture timestamp are required')
        try:
            image_path = local_path(root, row['image_path'])
            if image_path in used_images:
                fail('Image path is reused')
            used_images.add(image_path)
            raw = image_path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != row['image_sha256']:
                fail('Image SHA-256 does not match metadata')
            if digest in file_hashes:
                fail('Duplicate original file')
            file_hashes.add(digest)
            with Image.open(image_path) as im:
                im.load()
                if im.format not in {'PNG', 'JPEG', 'WEBP'}:
                    fail('Unsupported screenshot format')
                if min(im.size) < 300:
                    fail('Screenshot is too small for the collection protocol')
                pixel_digest = hashlib.sha256(str(im.size).encode()+im.convert('RGB').tobytes()).hexdigest()
                if pixel_digest in pixel_hashes:
                    fail('Duplicate screenshot pixels')
                pixel_hashes.add(pixel_digest)
            evidence_path = local_path(root, row['capture_evidence_path'])
            evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
            for key in ('image_id', 'source_url', 'captured_at', 'capture_method', 'image_sha256'):
                if evidence.get(key) != row[key]:
                    fail(f'Capture evidence does not match {key}')
            if evidence.get('status') != 'captured':
                fail('Capture evidence must record an executed capture, not a plan')
        except (OSError, ValueError, TypeError) as exc:
            fail(f'Invalid image/capture evidence: {type(exc).__name__}')
        for flag, evidence_key, list_key in (
            ('has_emoji', 'emoji_evidence', 'emoji_image_ids'),
            ('has_obfuscated_text', 'obfuscation_evidence', 'obfuscation_image_ids')):
            if row[flag] not in {'yes', 'no'}:
                fail(f'{flag} must be yes or no after review')
            if row[flag] == 'yes':
                report[list_key].append(ident)
                if not row[evidence_key].strip():
                    fail(f'{evidence_key} must quote visible evidence')
                if flag == 'has_obfuscated_text' and not obfuscation_pattern(row[evidence_key]):
                    fail('Obfuscation evidence must show dotted letters or spaced/delimited digits')
        if not row['background'].strip() or not row['font_style'].strip():
            fail('Background and font observations are required')
    if stamps:
        report['captured_at_range'] = [min(stamps)[1], max(stamps)[1]]
    if not report['emoji_image_ids']:
        errors.append('No visually checked emoji example')
    if not report['obfuscation_image_ids']:
        errors.append('No visually checked character-obfuscation example')
    if len({r['background'].strip() for r in rows}) < 2:
        errors.append('At least two background observations are required for diversity')
    if len({r['font_style'].strip() for r in rows}) < 2:
        errors.append('At least two font observations are required for diversity')
    report['valid'] = not errors
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--expected-count', type=int, default=EXPECTED_IMAGES)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args(argv)
    if args.expected_count <= 0:
        parser.error('--expected-count must be positive')
    report = validate_dataset(args.dataset, args.expected_count)
    text = json.dumps(report, ensure_ascii=False, indent=2)+'\n'
    if args.report:
        if args.report.resolve().is_relative_to((args.dataset/'originals').resolve()):
            parser.error('Report must not overwrite an original screenshot')
        if args.report.exists():
            parser.error('Report already exists; select a new report path')
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding='utf-8')
    print(text, end='')
    return 0 if report['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
