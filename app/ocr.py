"""Image transcription with the frozen, classifier-specific B21 review rule."""
import asyncio
import json
from functools import lru_cache
from math import isfinite
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.model import ROOT, get_predictor
from src.ocr.pipeline import ImageLimits, OCRInputError, OCRRuntimeError, ocr_image

router = APIRouter()
MANIFEST = ROOT / "reports/progress2/b21_selection_manifest.json"
MAX_BYTES = ImageLimits().max_bytes
MAX_ACTIVE = 2          # POST /ocr requests in progress: one being read, one waiting
BODY_TIMEOUT = 60       # seconds to receive the image
_active = 0


class OCRResult(BaseModel):
    text: str
    mean_conf: float | None
    model_id: str
    threshold: float
    needs_review: bool


@lru_cache
def _threshold(path: Path, model_id: str) -> float:
    try:
        tau = json.loads(path.read_text(encoding="utf-8"))["taus"][model_id]
        if type(tau) not in (int, float) or not 0 <= tau <= 1:
            raise ValueError
        return tau
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "OCR threshold unavailable for this model") from None


def check_size(size: int) -> None:
    """Upload limit shared by POST /ocr and the Gradio page."""
    if size > MAX_BYTES:
        raise HTTPException(413, "Image exceeds the upload limit")


def transcribe(data: bytes) -> OCRResult:
    model_id = get_predictor().meta.get("model_id")
    tau = _threshold(MANIFEST, model_id)
    try:
        result = ocr_image(data)
    except OCRInputError as exc:
        raise HTTPException(422, str(exc)) from None
    except OCRRuntimeError:
        raise HTTPException(503, "OCR is unavailable") from None
    conf = result["mean_conf"]
    if conf is not None and not isfinite(conf):
        conf = None
    # Match src.ocr.rq3: a missing score is reviewed, equality is accepted.
    return OCRResult(text=result["text"], mean_conf=conf, model_id=model_id,
                     threshold=tau, needs_review=conf is None or conf < tau)


@router.post("/ocr", openapi_extra={"requestBody": {
    "required": True, "content": {"application/octet-stream": {
        "schema": {"type": "string", "format": "binary"}}}}},
    responses={408: {"description": "Image upload took too long"},
               429: {"description": "OCR is busy"},
               413: {"description": "Image exceeds 20 MiB"},
               422: {"description": "Invalid or unsupported image"},
               503: {"description": "OCR or model threshold unavailable"}})
async def read_image(request: Request) -> OCRResult:
    """Send a single PNG, JPEG, WebP or BMP as raw bytes. Review text before /predict."""
    global _active
    # Images are read one at a time. Waiting requests would each keep a decoded image (about 72 MiB) and a worker
    # thread shared with /health and /predict, so turn them away early. Only the event loop touches the counter.
    if _active >= MAX_ACTIVE:
        raise HTTPException(429, "OCR is busy, try again in a minute", headers={"Retry-After": "60"})
    _active += 1
    try:
        # Stream the raw body so oversized uploads can be stopped without spooling to disk.
        data = bytearray()
        try:
            async with asyncio.timeout(BODY_TIMEOUT):
                async for chunk in request.stream():
                    check_size(len(data) + len(chunk))
                    data.extend(chunk)
        except TimeoutError:
            raise HTTPException(408, "Image upload took too long") from None
        return await run_in_threadpool(transcribe, bytes(data))
    finally:
        _active -= 1
