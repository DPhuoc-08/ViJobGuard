"""Test cho phần kiểm app của QA (#219, A4): đầu vào ảnh sinh tự động, ca raw/warmup/detail của M7, phân vị và OCR bench."""
import struct
import zlib

import pytest

from qa.scripts import app_bench, mech_check
from qa.scripts.app_bench import nearest_rank, to_markdown
from qa.scripts.app_inputs import OVERSIZED_BYTES, make_file, png, sample_text_png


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
    assert name.endswith(".png") and ctype == "application/octet-stream"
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


def test_sample_text_png_valid_when_pillow_present():
    data = sample_text_png()
    if data is not None:
        w, h, *_ = _ihdr(data)
        assert (w, h) == (900, 260)


@pytest.mark.parametrize("p, expected", [(0.5, 50), (0.95, 95), (1.0, 100), (0.01, 1)])
def test_nearest_rank(p, expected):
    assert nearest_rank(list(range(100, 0, -1)), p) == expected


def test_nearest_rank_empty():
    with pytest.raises(ValueError):
        nearest_rank([], 0.5)


def _cases(tmp_path, monkeypatch, cases, warmup=None):
    f = tmp_path / "cases.yaml"
    import yaml
    doc = {"base_url": "http://app.test", "cases": cases}
    if warmup is not None:
        doc["warmup"] = warmup
    f.write_text(yaml.safe_dump(doc), encoding="utf-8")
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


def test_upload_case_sends_raw_bytes_and_checks_detail_and_values(tmp_path, monkeypatch):
    _cases(tmp_path, monkeypatch, [
        {"name": "huge", "method": "POST", "path": "/ocr", "upload": {"kind": "huge_pixels_png"},
         "expect_status": [422, 422], "expect_detail_contains": "too large"},
        {"name": "blank", "method": "POST", "path": "/ocr", "upload": {"kind": "blank_png"},
         "expect_status": [200, 200], "expect_keys": ["text", "needs_review"],
         "expect_values": {"text": "", "needs_review": True}}])
    seen = []

    def fake(method, url, body=None, headers=None, timeout=60):
        seen.append((method, body, headers))
        if len(seen) == 1:
            return 422, b'{"detail": "Decoded image is too large; reduce its dimensions or pixel count"}', 0.2
        return 200, b'{"text": "", "mean_conf": null, "needs_review": true}', 1.5
    monkeypatch.setattr(mech_check, "_http", fake)
    r = mech_check.check_app(None)
    assert r["status"] == "PASS"
    assert all(h["Content-Type"] == "application/octet-stream" for _, _, h in seen)
    assert seen[0][1].startswith(b"\x89PNG\r\n\x1a\n") and seen[1][1].startswith(b"\x89PNG\r\n\x1a\n")


def test_detail_mismatch_fails_huge_pixels_case(tmp_path, monkeypatch):
    _cases(tmp_path, monkeypatch, [
        {"name": "huge", "method": "POST", "path": "/ocr", "upload": {"kind": "huge_pixels_png"},
         "expect_status": [422, 422], "expect_detail_contains": "too large"}])
    monkeypatch.setattr(mech_check, "_http", lambda *a, **k: (422, b'{"detail": "Image is invalid or corrupt"}', 0.1))
    r = mech_check.check_app(None)
    assert r["status"] == "FAIL" and any("does not contain 'too large'" in i for i in r["items"])


def test_expect_values_rejects_wrong_value(tmp_path, monkeypatch):
    _cases(tmp_path, monkeypatch, [
        {"name": "blank", "method": "POST", "path": "/ocr", "upload": {"kind": "blank_png"},
         "expect_status": [200, 200], "expect_values": {"text": "", "needs_review": True}}])
    monkeypatch.setattr(mech_check, "_http", lambda *a, **k: (200, b'{"text": "", "needs_review": false}', 0.1))
    r = mech_check.check_app(None)
    assert r["status"] == "FAIL" and any("needs_review" in i for i in r["items"])


def test_warmup_wakes_app_before_timed_health(tmp_path, monkeypatch):
    _cases(tmp_path, monkeypatch, [
        {"name": "health", "method": "GET", "path": "/health", "expect_status": [200, 200], "max_seconds": 10}],
        warmup={"path": "/health", "timeout": 120})
    responses = iter([(200, b'{"status":"ok"}', 13.2), (200, b'{"status":"ok"}', 0.25)])
    monkeypatch.setattr(mech_check, "_http", lambda *a, **k: next(responses))
    r = mech_check.check_app(None)
    assert r["status"] == "PASS"
    assert r["warmup_seconds"] == 13.2
    assert "wake-up /health 13.20s" in r["detail"]


def test_bench_runs_ocr_with_separate_timeout_and_first_call(monkeypatch):
    timeouts = []

    def fake_call(method, url, payload=None, timeout=180, *, body=None, content_type=None):
        timeouts.append((url.rsplit("/", 1)[-1], timeout, body is not None))
        if url.endswith("/health"):
            return 200, 0.2, b'{"status":"ok","model_id":"b8_lr","model_sha256":"abc"}'
        if url.endswith("/predict"):
            return 200, 0.05, b'{"label":"clean","probs":{}}'
        return 200, 4.0, b'{"text":"","needs_review":true}'
    monkeypatch.setattr(app_bench, "call", fake_call)
    out = app_bench.bench("http://x", 2, ocr_n=2, ocr_timeout=240.0,
                          ocr_images=[("blank_png", "white", b"\x89PNG")])
    assert out["ocr_first_s"] == 4.0 and out["ocr_first_status"] == 200
    assert len(out["ocr_rows"]) == 1 and out["ocr_rows"][0]["n"] == 2
    ocr_calls = [t for t in timeouts if t[0] == "ocr"]
    assert len(ocr_calls) == 3 and all(to == 240.0 and is_raw for _, to, is_raw in ocr_calls)


def test_markdown_has_rows_ocr_and_memory():
    md = to_markdown({"when": "t", "target": "local uvicorn", "url": "http://x", "client": "c",
                      "health": {"model_id": "m", "model_sha256": "s"}, "first_call_s": 0.1,
                      "warm_health_s": 0.05, "reconnects": 2,
                      "rows": [{"kind": "short", "desc": "d", "chars": 10, "n": 3, "errors": 0, "reconnects": 1,
                                "p50_ms": 4.0, "p95_ms": 9.0, "max_ms": 9.0}],
                      "ocr_first_s": 12.3, "ocr_first_status": 200,
                      "ocr_rows": [{"kind": "blank_png", "desc": "white", "bytes": 2048, "n": 3, "errors": 0,
                                    "reconnects": 1, "p50_ms": 8000.0, "p95_ms": 9000.0, "max_ms": 9000.0}],
                      "memory": {"startup_s": 1.0, "rss_idle_mib": 200.0, "rss_peak_mib": 210.0}})
    assert "Reconnects (HTTP/1.1 keep-alive retries across entire run): 2" in md
    assert "| short (d) | 10 | 3 | 0 | 1 | 4 | 9 | 9 |" in md
    assert "| blank_png (white) | 2.0 | 3 | 0 | 1 | 8000 | 9000 | 9000 |" in md
    assert "First /ocr call" in md and "12.30 s" in md
    assert "| Peak RSS during the benchmark | 210 |" in md
    assert "wake-up" not in md


def test_call_counts_reconnect_and_retries_once(monkeypatch):
    import http.client

    monkeypatch.setattr(app_bench, "_CONNS", {})
    monkeypatch.setattr(app_bench, "_RECONNECTS", 0)
    attempts = {"n": 0}

    class FakeResp:
        status = 200

        def read(self):
            return b'{"status":"ok"}'

    class FakeConn:
        sock = None

        def __init__(self, host, port, timeout=None):
            self.timeout = timeout

        def request(self, method, path, body=None, headers=None):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise http.client.RemoteDisconnected("closed")

        def getresponse(self):
            return FakeResp()

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", FakeConn)
    st, _, raw = app_bench.call("GET", "http://127.0.0.1:9999/health")
    assert st == 200 and raw == b'{"status":"ok"}'
    assert attempts["n"] == 2 and app_bench._RECONNECTS == 1


def test_bench_records_reconnects_per_row(monkeypatch):
    monkeypatch.setattr(app_bench, "_RECONNECTS", 0)
    calls = {"predict": 0, "ocr": 0}

    def fake_call(method, url, payload=None, timeout=180, *, body=None, content_type=None):
        if url.endswith("/health"):
            return 200, 0.1, b'{"status":"ok","model_id":"b8_lr","model_sha256":"abc"}'
        if url.endswith("/predict"):
            calls["predict"] += 1
            if calls["predict"] == 2:      # lần đo đầu tiên của nhóm short
                app_bench._RECONNECTS += 1
            return 200, 0.05, b'{"label":"clean","probs":{}}'
        calls["ocr"] += 1
        if calls["ocr"] == 2:              # lần đo đầu tiên của ảnh
            app_bench._RECONNECTS += 1
        return 200, 1.0, b'{"text":"","needs_review":true}'

    monkeypatch.setattr(app_bench, "call", fake_call)
    out = app_bench.bench("http://x", 2, ocr_n=2, ocr_images=[("blank_png", "white", b"\x89PNG")])
    assert out["reconnects"] == 2
    assert out["rows"][0]["reconnects"] == 1 and out["rows"][1]["reconnects"] == 0
    assert out["ocr_rows"][0]["reconnects"] == 1
