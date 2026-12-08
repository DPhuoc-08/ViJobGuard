"""Test cho phần kiểm app của QA (#219, A4): đầu vào ảnh sinh tự động, ca pending/upload của M7, phân vị."""
import struct
import zlib

import pytest

from qa.scripts import mech_check
from qa.scripts.app_bench import nearest_rank, to_markdown
from qa.scripts.app_inputs import OVERSIZED_BYTES, make_file, multipart, png


def _ihdr(data: bytes):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    length, kind = struct.unpack(">I4s", data[8:16])
    assert kind == b"IHDR" and length == 13
    return struct.unpack(">IIBBBBB", data[16:29])


def _chunks(data: bytes):
    i = 8
    while i < len(data):
        (n,) = struct.unpack(">I", data[i:i + 4])
        kind, body, crc = data[i + 4:i + 8], data[i + 8:i + 8 + n], data[i + 8 + n:i + 12 + n]
        assert struct.unpack(">I", crc)[0] == zlib.crc32(kind + body) & 0xFFFFFFFF
        yield kind, body
        i += 12 + n


def test_blank_png_is_valid_and_white():
    name, data, ctype = make_file("blank_png")
    assert name.endswith(".png") and ctype == "image/png"
    w, h, depth, color, *_ = _ihdr(data)
    assert (w, h, depth, color) == (800, 600, 8, 0)
    raw = zlib.decompress(b"".join(b for k, b in _chunks(data) if k == b"IDAT"))
    assert len(raw) == h * (1 + w) and set(raw) == {0, 255}      # byte lọc 0 + điểm ảnh trắng
    assert [k for k, _ in _chunks(data)][-1] == b"IEND"


def test_huge_pixels_png_exceeds_ocr_pixel_limit_but_is_small():
    _, data, _ = make_file("huge_pixels_png")
    w, h, depth, *_ = _ihdr(data)
    assert w * h > 25_000_000 and depth == 1
    assert len(data) < 200_000


def test_oversized_bytes_exceeds_ocr_size_limit_and_stays_valid():
    _, data, _ = make_file("oversized_bytes")
    assert len(data) >= OVERSIZED_BYTES > 20 * 1024 * 1024
    kinds = [k for k, _ in _chunks(data)]
    assert kinds[0] == b"IHDR" and kinds[-1] == b"IEND" and b"IDAT" in kinds
    assert all(k[:1].islower() for k in kinds if k not in (b"IHDR", b"IDAT", b"IEND"))   # chunk đệm là phụ


def test_not_image_and_unknown_kind():
    _, data, _ = make_file("not_image")
    assert not data.startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        make_file("gif")
    with pytest.raises(ValueError):
        png(2, 2, bit_depth=4)


def test_multipart_body_has_field_and_file():
    body, ctype = multipart("file", "a.png", b"DATA", "image/png")
    boundary = ctype.split("boundary=")[1]
    assert body.startswith(f"--{boundary}\r\n".encode()) and body.endswith(f"--{boundary}--\r\n".encode())
    assert b'name="file"; filename="a.png"' in body and b"\r\n\r\nDATA\r\n" in body


@pytest.mark.parametrize("p, expected", [(0.5, 50), (0.95, 95), (1.0, 100), (0.01, 1)])
def test_nearest_rank(p, expected):
    assert nearest_rank(list(range(100, 0, -1)), p) == expected


def test_nearest_rank_empty():
    with pytest.raises(ValueError):
        nearest_rank([], 0.5)


def _cases(tmp_path, monkeypatch, cases):
    f = tmp_path / "cases.yaml"
    import yaml
    f.write_text(yaml.safe_dump({"base_url": "http://app.test", "cases": cases}), encoding="utf-8")
    monkeypatch.setattr(mech_check, "APP_CASES", f)


def test_pending_case_makes_m7_unverified_not_pass(tmp_path, monkeypatch):
    _cases(tmp_path, monkeypatch, [
        {"name": "health", "method": "GET", "path": "/health", "expect_status": [200, 200]},
        {"name": "img", "method": "POST", "path": "/ocr", "upload": {"kind": "blank_png"}, "pending": "later"}])
    calls = []
    monkeypatch.setattr(mech_check, "_http", lambda m, u, b=None, h=None, timeout=60: calls.append(u) or (200, b"{}", 0.1))
    r = mech_check.check_app(None)
    assert r["status"] == "UNVERIFIED" and calls == ["http://app.test/health"]
    assert any("img: pending: later" in i for i in r["items"])


def test_fail_wins_over_pending(tmp_path, monkeypatch):
    _cases(tmp_path, monkeypatch, [
        {"name": "health", "method": "GET", "path": "/health", "expect_status": [200, 200]},
        {"name": "img", "path": "/ocr", "upload": {"kind": "blank_png"}, "pending": "later"}])
    monkeypatch.setattr(mech_check, "_http", lambda *a, **k: (500, b"", 0.1))
    assert mech_check.check_app(None)["status"] == "FAIL"


def test_upload_case_sends_multipart(tmp_path, monkeypatch):
    _cases(tmp_path, monkeypatch, [{"name": "img", "method": "POST", "path": "/ocr",
                                    "upload": {"field": "image", "kind": "not_image"}, "expect_status": [400, 422]}])
    seen = {}

    def fake(method, url, body=None, headers=None, timeout=60):
        seen.update(method=method, body=body, headers=headers)
        return 422, b'{"detail": "bad image"}', 0.1
    monkeypatch.setattr(mech_check, "_http", fake)
    r = mech_check.check_app(None)
    assert r["status"] == "PASS"
    assert seen["headers"]["Content-Type"].startswith("multipart/form-data; boundary=")
    assert b'name="image"; filename="not_image.png"' in seen["body"]


def test_markdown_has_rows_and_memory():
    md = to_markdown({"when": "t", "target": "local uvicorn", "url": "http://x", "client": "c",
                      "health": {"model_id": "m", "model_sha256": "s"}, "first_call_s": 0.1,
                      "rows": [{"kind": "short", "desc": "d", "chars": 10, "n": 3, "errors": 0,
                                "p50_ms": 4.0, "p95_ms": 9.0, "max_ms": 9.0}],
                      "memory": {"startup_s": 1.0, "rss_idle_mib": 200.0, "rss_peak_mib": 210.0}})
    assert "| short (d) | 10 | 3 | 0 | 4 | 9 | 9 |" in md and "| Peak RSS during the benchmark | 210 |" in md
    assert "wake-up" not in md
