"""Từ gốc kho: python -m reports.final.notes.cer_blocks data/ocr_pairs

Đối chiếu bảng tab:cer-review-blocks với lượt B7 đã chốt. Không chạy lại OCR.
"""
from functools import partial
from pathlib import Path
import sys

from src.ocr import cer_table as b7


def check(root: Path):
    runs = [root / 'b7_runs/20261123T134033_006383Z']
    approved = b7.load_approved_inventory(root / 'b7_real_300_input_inventory.json')
    verify = partial(b7.verify_approved_run, approved=approved, data_root=root)
    rows, *_ = b7.load_runs(runs, root, verify_run=verify)
    b7.verify_approved_completeness(rows, approved, pipeline='vietocr:vgg_transformer')
    sources = b7.load_runs_source_types(runs, root)
    by_id = {r['image_id']: r for r in rows if r['pipeline'] == 'vietocr:vgg_transformer'}
    assert set(by_id) == {f'real_{i:03}' for i in range(1, 301)}
    final = Path(__file__).parents[1]
    tex = (final / 'sections/latex/6_7_rq3_protocol.tex').read_text(encoding='utf-8')
    table = (final / 'tables/cer_review_blocks.md').read_text(encoding='utf-8')
    for lo, hi in [(1, 30), (31, 120), (121, 210), (211, 300), (1, 300)]:
        block = [by_id[f'real_{i:03}'] for i in range(lo, hi + 1)]
        web = sum(sources[r['image_id']] == 'recruitment_website' for r in block)
        chars = sum(int(r['reference_chars']) for r in block)
        edits = sum(int(r['edits']) for r in block)
        label = 'Tổng' if len(block) == 300 else f'{lo:03}--{hi:03}'
        counts = f'{chars:,} & {edits:,}'.replace(',', '.')
        rate = f'{100 * edits / chars:.2f}'
        assert f'| {lo} | {hi} | {len(block)} | {web} | {chars} | {edits} | {rate} |' in table
        line = f'{label} & {len(block)} & {web} & {counts} & {rate.replace(".", ",")}'
        assert line in tex, line
        print(line)


if __name__ == '__main__':
    check(Path(sys.argv[1]))
