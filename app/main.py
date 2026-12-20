"""ViJobGuard API (#115, A1): FastAPI + giao diện Gradio gắn vào cùng app.

    uvicorn app.main:app --port 7860          # chạy local; mở http://127.0.0.1:7860
    POST /ocr        raw image bytes → text, mean_conf, model_id, threshold, needs_review
    GET  /health     trạng thái + mô hình đang dùng (model_id, sha256)
    POST /predict    {"text": "..."} → {"label", "probs"}
    GET  /docs       tài liệu API (OpenAPI)
    GET  /ui         giao diện

Lỗi đầu vào trả 4xx kèm thông báo: thiếu trường hoặc rỗng → 422, quá dài → 413.
Không ghi log nội dung người dùng nhập và không trả văn bản ViReCAX.
"""
import os
from contextlib import asynccontextmanager

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # không gửi thống kê sử dụng ra ngoài

import gradio as gr  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from app.model import LABELS, MAX_CHARS, EmptyTextError, get_predictor  # noqa: E402
from app.ocr import router as ocr_router  # noqa: E402

DISCLAIMER = ("Phục vụ học tập, phi thương mại (đồ án CSC14005, HCMUS). Kết quả chỉ mang tính tham khảo, "
              "không thay thế việc tự xác minh nhà tuyển dụng. App không lưu văn bản bạn nhập.")
LABEL_VI = {"clean": "CLEAN (bình thường)", "warning": "WARNING (cần cảnh giác)",
            "seeding": "SEEDING (nghi tin mồi)"}


class PredictIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="Toàn bộ nội dung tin tuyển dụng (văn bản thường)",
                      examples=["Tuyển nhân viên bán hàng, lương 8-10 triệu/tháng, có BHXH."])


class PredictOut(BaseModel):
    label: str = Field(description="clean | warning | seeding")
    probs: dict[str, float] = Field(description="Xác suất của 3 nhãn, tổng bằng 1")


@asynccontextmanager
async def lifespan(_app):
    get_predictor()          # nạp mô hình ngay lúc khởi động: lỗi thì container dừng sớm, /health báo đúng
    yield


app = FastAPI(title="ViJobGuard API", version="0.1.0", lifespan=lifespan,
              description="Phân loại tin tuyển dụng tiếng Việt: CLEAN / WARNING / SEEDING. " + DISCLAIMER)
app.include_router(ocr_router)


@app.get("/health")
def health() -> dict:
    p = get_predictor()
    return {"status": "ok", "model_id": p.meta.get("model_id"), "model_sha256": p.meta.get("sha256")}


@app.post("/predict", response_model=PredictOut,
          responses={413: {"description": f"text longer than {MAX_CHARS} characters"},
                     422: {"description": "missing field, or no text left after cleaning"}})
def predict(body: PredictIn) -> dict:
    if len(body.text) > MAX_CHARS:
        raise HTTPException(413, f"text is longer than {MAX_CHARS} characters")
    if not body.text.strip():
        raise HTTPException(422, "text is empty")
    try:
        return get_predictor().predict(body.text)
    except EmptyTextError as e:
        raise HTTPException(422, str(e)) from None


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/ui")


def _ui_predict(text: str):
    """Hàm của giao diện: dùng cùng bước kiểm tra và dự đoán với POST /predict."""
    try:
        out = predict(PredictIn(text=text or ""))
    except HTTPException as e:
        raise gr.Error(e.detail) from None
    return {LABEL_VI[k]: out["probs"][k] for k in LABELS}


with gr.Blocks(title="ViJobGuard") as demo:
    gr.Markdown("# ViJobGuard\nDán nội dung tin tuyển dụng để xem mô hình phân loại. Dán **đủ cả tin** "
                "(tiêu đề, mô tả, lương, công ty, liên hệ): chỉ có tiêu đề và mô tả thì kết quả kém tin cậy hơn.\n\n"
                + DISCLAIMER)
    inp = gr.Textbox(label="Nội dung tin tuyển dụng", lines=12, max_length=MAX_CHARS)
    btn = gr.Button("Phân loại", variant="primary")
    out = gr.Label(label="Xác suất", num_top_classes=3)
    btn.click(_ui_predict, inputs=inp, outputs=out)
    gr.Markdown("Bản thử A1: mô hình TF-IDF + hồi quy logistic. API: [/docs](/docs).")

app = gr.mount_gradio_app(app, demo, path="/ui")
