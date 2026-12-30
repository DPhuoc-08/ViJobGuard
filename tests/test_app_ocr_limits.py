"""Giới hạn số yêu cầu POST /ocr cùng lúc: yêu cầu thừa bị trả 429 ngay, không giữ bộ nhớ và luồng."""
import asyncio
import threading

import pytest

pytest.importorskip("fastapi", reason="app deps not installed (pip install -r requirements-app.txt)")
from fastapi import HTTPException  # noqa: E402

from app import ocr  # noqa: E402


class FakeRequest:
    def __init__(self, delay=0.0):
        self.delay = delay

    async def stream(self):
        await asyncio.sleep(self.delay)
        yield b"image"


def test_extra_requests_are_refused_and_slots_are_released(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(ocr, "transcribe", lambda data: release.wait(5) and data)

    async def run():
        busy = [asyncio.create_task(ocr.read_image(FakeRequest())) for _ in range(ocr.MAX_ACTIVE)]
        await asyncio.sleep(0.05)
        with pytest.raises(HTTPException) as e:
            await ocr.read_image(FakeRequest())
        assert e.value.status_code == 429 and e.value.headers["Retry-After"]
        release.set()
        assert await asyncio.gather(*busy) == [b"image"] * ocr.MAX_ACTIVE
        assert await ocr.read_image(FakeRequest()) == b"image"

    asyncio.run(run())
    assert ocr._active == 0


def test_slow_upload_times_out_and_errors_release_the_slot(monkeypatch):
    monkeypatch.setattr(ocr, "BODY_TIMEOUT", 0.01)

    async def run():
        with pytest.raises(HTTPException) as e:
            await ocr.read_image(FakeRequest(delay=1))
        assert e.value.status_code == 408

    asyncio.run(run())
    assert ocr._active == 0
