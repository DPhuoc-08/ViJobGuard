"""Private screenshot validation using self-created fixtures, not recruitment data."""
import csv
import hashlib
import json
from datetime import datetime, timezone

import pytest
from PIL import Image

from src.ocr.real_dataset import EXPECTED_IMAGES, REQUIRED, local_path, obfuscation_pattern, parse_capture_timestamp, validate_dataset


def make_dataset(root):
    (root/'originals').mkdir(parents=True)
    (root/'provenance').mkdir()
    rows=[]
    for i in [1,2]:
        ident=f'real_{i:03}'
        im=root/'originals'/f'{ident}.png'
        Image.new('RGB',(400,600),'white' if i==1 else 'black').save(im)
        stamp=datetime.now(timezone.utc).isoformat()
        row=dict.fromkeys(REQUIRED,'')
        row.update(image_id=ident,image_path=im.relative_to(root).as_posix(),
                   image_sha256=hashlib.sha256(im.read_bytes()).hexdigest(),
                   source_url=f'https://jobs.example.test/post/{i}',source_type='recruitment_website',
                   source_public='yes',captured_at=stamp,capture_date=stamp[:10],capture_method='browser_screenshot',
                   capture_evidence_path=f'provenance/{ident}.json',background='light' if i==1 else 'dark',
                   font_style='sans-serif' if i==1 else 'serif',has_emoji='yes' if i==1 else 'no',
                   emoji_evidence='📌' if i==1 else '',has_obfuscated_text='yes' if i==2 else 'no',
                   obfuscation_evidence='T.U.Y.Ể.N' if i==2 else '',review_status='visually_checked',
                   legacy_pilot_relation='new_capture_no_pilot_reference')
        evidence={k:row[k] for k in ['image_id','source_url','captured_at','capture_method','image_sha256']}
        evidence['status']='captured'
        (root/row['capture_evidence_path']).write_text(json.dumps(evidence))
        rows.append(row)
    write_rows(root,rows)
    return rows


def write_rows(root,rows):
    with (root/'real_meta.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=REQUIRED)
        writer.writeheader();writer.writerows(rows)


def test_recorded_valid_fixture_and_default_300_requirement(tmp_path):
    make_dataset(tmp_path)
    report=validate_dataset(tmp_path,2)
    assert report['valid'] and not report['drive_verified']
    assert report['emoji_image_ids']==['real_001']
    assert report['obfuscation_image_ids']==['real_002']
    assert report['duplicate_source_urls']==0
    assert report['source_type_counts']=={'recruitment_website':2}
    assert len(report['captured_at_range'])==2
    assert EXPECTED_IMAGES==300
    default=validate_dataset(tmp_path)
    assert not default['valid'] and default['expected_images']==300
    assert any('real_300' in e for e in default['errors'])


@pytest.mark.parametrize('second_url',['https://jobs.example.test/post/1','https://JOBS.example.test/post/1/',
                                       ' https://jobs.example.test/post/1'])
def test_duplicate_source_url_is_rejected(tmp_path,second_url):
    rows=make_dataset(tmp_path);rows[1]['source_url']=second_url;write_rows(tmp_path,rows)
    evidence_path=tmp_path/rows[1]['capture_evidence_path']
    evidence=json.loads(evidence_path.read_text());evidence['source_url']=second_url
    evidence_path.write_text(json.dumps(evidence))
    report=validate_dataset(tmp_path,2)
    assert not report['valid'] and report['duplicate_source_urls']==1
    assert any('Duplicate source_url: real_002 (same as real_001)' in e for e in report['errors'])


@pytest.mark.parametrize('field,value',[
 ('capture_date',''),('capture_date','2021-02-30'),('captured_at','2025-01-01T12:00:00'),
 ('source_type','newspaper_asset'),('capture_method','download_existing_public_image'),
 ('has_obfuscated_text','no'),('obfuscation_evidence','privacy masking'),
 ('source_url','https://user:secret@jobs.example.test/post'),('source_public','no'),
 ('review_status','pending'),('legacy_pilot_relation','unknown')])
def test_incomplete_or_wrong_evidence_is_not_accepted(tmp_path,field,value):
    rows=make_dataset(tmp_path);rows[1][field]=value;write_rows(tmp_path,rows)
    assert not validate_dataset(tmp_path,2)['valid']


@pytest.mark.parametrize('source_type',['public_facebook_recruitment_group','public_facebook_recruitment_page'])
def test_public_facebook_group_and_page_sources_are_accepted(tmp_path,source_type):
    rows=make_dataset(tmp_path)
    for row in rows:
        row['source_type']=source_type
    write_rows(tmp_path,rows)
    assert validate_dataset(tmp_path,2)['valid']


def test_image_replacement_is_detected(tmp_path):
    rows=make_dataset(tmp_path)
    Image.new('RGB',(400,600),'red').save(tmp_path/rows[0]['image_path'])
    assert any('SHA-256' in e for e in validate_dataset(tmp_path,2)['errors'])


def test_evidence_must_record_executed_capture(tmp_path):
    rows=make_dataset(tmp_path);p=tmp_path/rows[0]['capture_evidence_path']
    evidence=json.loads(p.read_text());evidence['status']='planned';p.write_text(json.dumps(evidence))
    assert not validate_dataset(tmp_path,2)['valid']


def test_download_date_proxy_is_rejected_even_with_complete_capture_record(tmp_path):
    rows = make_dataset(tmp_path)
    for row in rows:
        row['capture_date_basis'] = 'collection_date'
    with (tmp_path/'real_meta.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[*REQUIRED, 'capture_date_basis'])
        writer.writeheader()
        writer.writerows(rows)
    assert any('proxies' in e for e in validate_dataset(tmp_path, 2)['errors'])


def test_dotted_letters_and_spaced_digits_are_not_privacy_masking():
    assert obfuscation_pattern('z.a.l.o')
    assert obfuscation_pattern('T.U.Y.Ể.N')
    assert obfuscation_pattern('0 9 1 2 3')
    assert not obfuscation_pattern('[SỐ ĐIỆN THOẠI ĐÃ CHE]')


def test_timezone_and_path_escape_rejected(tmp_path):
    with pytest.raises(ValueError):parse_capture_timestamp('2026-11-10T12:00:00')
    for bad in ['../private','/etc/passwd','']:
        with pytest.raises(ValueError):local_path(tmp_path,bad)
    external=tmp_path.parent/'outside';external.mkdir(exist_ok=True)
    (tmp_path/'link').symlink_to(external,target_is_directory=True)
    with pytest.raises(ValueError):local_path(tmp_path,'link/secret')
