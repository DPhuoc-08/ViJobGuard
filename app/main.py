"""ViJobGuard API (#115, A1): FastAPI + giao diện Gradio gắn vào cùng app.

    uvicorn app.main:app --port 7860          # chạy local; mở http://127.0.0.1:7860
    POST /ocr        raw image bytes → text, mean_conf, model_id, threshold, needs_review
    GET  /health     trạng thái + mô hình đang dùng (model_id, sha256)
    POST /predict    {"text": "..."} → {"label", "probs"}
    POST /explain    {"text": "..."} → {"signals": [{signal, title, quotes, advice, source, url}]}
    GET  /docs       tài liệu API (OpenAPI)
    GET  /ui         giao diện: dán văn bản, hoặc tải ảnh → OCR → sửa văn bản → bấm phân loại

Lỗi đầu vào trả 4xx kèm thông báo: thiếu trường hoặc rỗng → 422, quá dài → 413.
Không ghi log nội dung người dùng nhập và không trả văn bản ViReCAX.
"""
import asyncio
import json
import os
import tempfile
import time
from contextlib import asynccontextmanager, suppress
from html import escape
from pathlib import Path

# Gradio luôn ghi file tải lên ra đĩa (GRADIO_TEMP_DIR/<sha256>/<tên file>) trước khi gọi hàm của app, và mặc định
# không tự xóa. App dùng thư mục tạm riêng cho mỗi tiến trình và dọn ba lớp:
#   1. _ui_ocr xóa ảnh ngay sau khi đọc bytes, trước khi chạy OCR, kể cả khi ảnh lỗi;
#   2. _sweep_uploads xóa file quá UPLOAD_MAX_AGE (người dùng đóng trang hoặc mất mạng giữa chừng);
#   3. cả thư mục bị xóa khi app dừng bình thường.
# POST /ocr không đi qua Gradio, chỉ giữ ảnh trong RAM. Phải đặt biến trước khi import gradio.
_UPLOADS = tempfile.TemporaryDirectory(prefix="vijobguard-")
UPLOAD_DIR = Path(_UPLOADS.name).resolve()
os.environ["GRADIO_TEMP_DIR"] = str(UPLOAD_DIR)
UPLOAD_MAX_AGE = 15 * 60     # giây; đủ lâu để ảnh đang chờ trong hàng đợi OCR không bị xóa mất
SWEEP_EVERY = 60
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # không gửi thống kê sử dụng ra ngoài

import gradio as gr  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from app.explain import Signal, explain  # noqa: E402
from app.model import LABELS, MAX_CHARS, EmptyTextError, get_predictor  # noqa: E402
from app.ocr import MAX_BYTES, check_size, transcribe  # noqa: E402
from app.ocr import router as ocr_router  # noqa: E402

DISCLAIMER = ("Phục vụ học tập, phi thương mại (đồ án CSC14005, HCMUS). Kết quả chỉ mang tính tham khảo, "
              "không thay thế việc tự xác minh nhà tuyển dụng. App không lưu văn bản bạn nhập. Ảnh tải lên chỉ nằm "
              "tạm trên máy chủ để đọc chữ rồi bị xóa; nếu bạn rời trang giữa chừng, ảnh bị xóa sau khoảng 15 phút.")
LABEL_VI = {"clean": "CLEAN (bình thường)", "warning": "WARNING (cần cảnh giác)",
            "seeding": "SEEDING (nghi tin mồi)"}


class PredictIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="Toàn bộ nội dung tin tuyển dụng (văn bản thường)",
                      examples=["Tuyển nhân viên bán hàng, lương 8-10 triệu/tháng, có BHXH."])


class PredictOut(BaseModel):
    label: str = Field(description="clean | warning | seeding")
    probs: dict[str, float] = Field(description="Xác suất của 3 nhãn, tổng bằng 1")


class SignalOut(BaseModel):
    signal: str = Field(description="Khóa của dấu hiệu")
    title: str
    quotes: list[str] = Field(description="Đoạn nguyên văn trong văn bản gửi lên; rỗng nếu dấu hiệu là thiếu thông tin")
    advice: str = Field(description="Gợi ý tự kiểm tra")
    source: str = Field(description="Nguồn của gợi ý")
    url: str


class ExplainOut(BaseModel):
    signals: list[SignalOut] = Field(description="Gợi ý để tự kiểm tra, không phải kết luận và không phải lý do của nhãn")


def _sweep_uploads(max_age: float = UPLOAD_MAX_AGE) -> None:
    """Xóa ảnh bị bỏ lại. delete_cache của Gradio không thấy file tải lên dở dang nên app tự quét thư mục."""
    for folder, _, names in os.walk(UPLOAD_DIR):
        for path in (Path(folder, name) for name in names):
            with suppress(OSError):          # file vừa bị yêu cầu khác xóa
                if time.time() - path.stat().st_mtime > max_age:
                    path.unlink()


async def _sweep_forever() -> None:
    while True:
        await asyncio.sleep(SWEEP_EVERY)
        await asyncio.to_thread(_sweep_uploads)


@asynccontextmanager
async def lifespan(_app):
    get_predictor()          # nạp mô hình ngay lúc khởi động: lỗi thì container dừng sớm, /health báo đúng
    sweeper = asyncio.create_task(_sweep_forever())
    try:
        yield
    finally:
        sweeper.cancel()
        _UPLOADS.cleanup()


app = FastAPI(title="ViJobGuard API", version="0.1.0", lifespan=lifespan,
              description="Phân loại tin tuyển dụng tiếng Việt: CLEAN / WARNING / SEEDING. " + DISCLAIMER)
app.include_router(ocr_router)


@app.get("/health")
def health() -> dict:
    p = get_predictor()
    return {"status": "ok", "model_id": p.meta.get("model_id"), "model_sha256": p.meta.get("sha256")}


def _checked(text: str, run):
    """Kiểm tra đầu vào chung cho POST /predict và giao diện, rồi gọi `run(text)`."""
    if len(text) > MAX_CHARS:
        raise HTTPException(413, f"text is longer than {MAX_CHARS} characters")
    if not text.strip():
        raise HTTPException(422, "text is empty")
    try:
        return run(text)
    except EmptyTextError as e:
        raise HTTPException(422, str(e)) from None


@app.post("/predict", response_model=PredictOut,
          responses={413: {"description": f"text longer than {MAX_CHARS} characters"},
                     422: {"description": "missing field, or no text left after cleaning"}})
def predict(body: PredictIn) -> dict:
    return _checked(body.text, get_predictor().predict)


@app.post("/explain", response_model=ExplainOut,
          responses={413: {"description": f"text longer than {MAX_CHARS} characters"},
                     422: {"description": "missing field or empty text"}})
def explain_text(body: PredictIn) -> dict:
    return {"signals": [s._asdict() for s in _checked(body.text, explain)]}


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/ui")


PREDICT_ERRORS = {413: f"Văn bản dài quá {MAX_CHARS:,} ký tự. Hãy rút gọn rồi thử lại.".replace(",", "."),
                  422: "Chưa có nội dung để phân loại. Hãy nhập tin tuyển dụng bằng chữ (không chỉ có emoji)."}
MAX_MB = MAX_BYTES // 2**20
OCR_ERRORS = {
    410: "**Ảnh không còn trên máy chủ.** Hãy tải ảnh lên lại.",
    413: f"**Ảnh quá lớn.** Hãy dùng ảnh không quá {MAX_MB} MB, hoặc dán văn bản vào ô bên dưới.",
    422: "**Không đọc được ảnh này.** Hãy dùng một ảnh tĩnh PNG, JPEG, WebP hoặc BMP còn nguyên vẹn, không quá "
         "25 triệu điểm ảnh, hoặc dán văn bản vào ô bên dưới.",
    503: "**Chức năng đọc ảnh hiện không dùng được.** Bạn vẫn có thể dán văn bản vào ô bên dưới rồi bấm Phân loại.",
}
OCR_REVIEW = ("**Cần đọc lại kỹ: máy không chắc đã đọc đúng ảnh này.** Hãy so văn bản bên dưới với ảnh, sửa chỗ sai "
              "(nhất là lương, số điện thoại, tên công ty), rồi bấm Phân loại.")
OCR_HINT = ("Nếu tải ảnh, máy sẽ đọc chữ vào ô bên dưới để bạn sửa trước khi phân loại. "
            "Có thể mất khoảng một phút.")
OCR_DONE = "Đã đọc xong chữ trong ảnh. Hãy kiểm tra và sửa văn bản bên dưới nếu cần, rồi bấm Phân loại."
OCR_EMPTY = "**Không tìm thấy chữ trong ảnh.** Hãy thử ảnh rõ hơn, hoặc dán văn bản vào ô bên dưới."
REVIEW_YES = ("**Nên xem lại thủ công:** độ chắc của mô hình với tin này thấp hơn ngưỡng rà soát. "
              "Đừng chỉ dựa vào nhãn ở trên; hãy tự kiểm tra công ty, mức lương và cách liên hệ.")
REVIEW_NO = ("Độ chắc của mô hình không thấp hơn ngưỡng rà soát. Mô hình vẫn có thể sai, "
             "nên hãy tự xác minh nhà tuyển dụng.")


SIGNALS_INTRO = ("Các gợi ý dưới đây do luật tìm từ khóa đưa ra, tách riêng với mô hình: <b>không phải kết luận</b> về nhà tuyển "
                 "dụng và không phải lý do của nhãn ở trên. Nhiều tin bình thường cũng có các dấu hiệu này.")
SIGNALS_NONE = ("Không tìm thấy dấu hiệu nào trong danh sách từ khóa. Điều này <b>không có nghĩa tin là an toàn</b>; "
                "hãy tự xác minh nhà tuyển dụng.")


IF_SCAMMED = ("Nếu nghi bị lừa: ngừng giao dịch, lưu tin nhắn và chứng từ chuyển tiền, rồi báo Công an nơi gần nhất hoặc gửi tố "
              "giác qua ứng dụng VNeID.")


def _signals_html(signals: list[Signal]) -> str:
    """Mọi chữ lấy từ người dùng đều qua escape(): văn bản dán vào có thể chứa HTML."""
    head = "<h3>Điểm nên tự kiểm tra</h3>"
    if not signals:
        return f"{head}<p>{SIGNALS_NONE}</p>"
    items = []
    for s in signals:
        quotes = "".join(f"<blockquote style='margin:.4em 0;padding-left:.8em;border-left:3px solid #f97316'>{escape(q)}"
                         "</blockquote>" for q in s.quotes)
        items.append(f"<li style='margin-bottom:1em'><b>{escape(s.title)}</b>{quotes}<div>{escape(s.advice)}</div>"
                     f"<small>Nguồn: <a href='{escape(s.url)}' target='_blank' rel='noopener noreferrer'>{escape(s.source)}"
                     "</a></small></li>")
    return f"{head}<p>{SIGNALS_INTRO}</p><ul>{''.join(items)}</ul><p>{IF_SCAMMED}</p>"


def _ui_predict(text: str):
    """Hàm của giao diện: dùng cùng bước kiểm tra và dự đoán với POST /predict, thêm khuyến nghị rà soát P1 và các
    dấu hiệu nên tự kiểm tra (giống POST /explain)."""
    try:
        out, review = _checked(text or "", get_predictor().predict_with_review)
    except HTTPException as e:
        raise gr.Error(PREDICT_ERRORS[e.status_code]) from None
    note = "" if review is None else REVIEW_YES if review else REVIEW_NO
    return {LABEL_VI[k]: out["probs"][k] for k in LABELS}, note, _signals_html(explain(text))


def _raw_path(payload) -> str | None:
    """Thay cho gr.Image.preprocess: đưa thẳng đường dẫn file gốc cho hàm xử lý.

    Bản gốc mở ảnh bằng PIL trước: ảnh hỏng sẽ báo lỗi tiếng Anh và không bao giờ tới bước xóa file.
    Ở đây việc kiểm tra ảnh do transcribe() làm, giống POST /ocr. Gradio đã chặn đường dẫn ngoài thư mục tải lên.
    """
    return payload.path if payload else None


def _take_upload(path: str) -> bytes:
    """Đọc ảnh vào RAM rồi xóa khỏi đĩa, kể cả khi ảnh quá lớn."""
    file = Path(path)
    if not file.resolve().is_relative_to(UPLOAD_DIR):     # không bao giờ đọc hay xóa file ngoài thư mục tải lên
        raise HTTPException(422, "upload is outside the upload folder")
    try:
        check_size(file.stat().st_size)
        return file.read_bytes()
    except OSError:        # đã bị dọn vì quá hạn, hoặc người khác vừa gửi cùng ảnh (Gradio đặt chung một đường dẫn)
        raise HTTPException(410, "upload is no longer available") from None
    finally:
        with suppress(OSError):
            file.unlink()
            file.parent.rmdir()


def _ui_ocr(path: str | None):
    """Ảnh → văn bản để người dùng sửa. Không tự phân loại; khi lỗi thì giữ nguyên văn bản đang có."""
    keep = gr.skip()
    if not path:
        return keep, "", keep, keep, keep
    try:
        result = transcribe(_take_upload(path))
    except HTTPException as e:
        return keep, OCR_ERRORS[e.status_code], keep, keep, keep
    if not result.text.strip():
        return keep, OCR_EMPTY, keep, keep, keep
    # Văn bản đã đổi nên xóa kết quả phân loại cũ
    return result.text, OCR_REVIEW if result.needs_review else OCR_DONE, None, "", ""


# Khóa khung ảnh, nút Phân loại và ô văn bản trong lúc đọc ảnh (chữ gõ vào lúc đó sẽ bị văn bản OCR ghi đè). Nếu không, Gradio bỏ qua ảnh tải lên giữa chừng nhưng vẫn hiện
# ảnh đó: người dùng thấy ảnh mới cạnh văn bản của ảnh cũ, và ảnh mới nằm lại trên đĩa. Dùng thuộc tính `inert` thay
# cho interactive=False vì đổi interactive làm Gradio tải lại ảnh, mà file đã bị xóa.
LOCKED = ("ocr-image", "classify", "post-text")
_SET_LOCK = ("for (const id of %s) { const e = document.getElementById(id); "
             "if (e) { e.inert = %s; e.style.opacity = %s; } }")
JS_LOCK = "(x) => { " + _SET_LOCK % (list(LOCKED), "true", "'0.5'") + " return x; }"
JS_UNLOCK = "() => { " + _SET_LOCK % (list(LOCKED), "false", "''") + " }"

# Không dùng null cho gr.Label: Gradio 6 báo lỗi JavaScript và giữ nguyên kết quả cũ
JS_CLEAR = "() => [{label: null, confidences: null}, '', '']"
JS_HINT = f"() => {json.dumps(OCR_HINT)}"
# Màu cam mặc định của nút chính chỉ đạt tương phản 2,8:1 với chữ trắng; WCAG AA cần 4,5:1
THEME = gr.themes.Default().set(
    button_primary_background_fill="*primary_700", button_primary_background_fill_hover="*primary_800",
    button_primary_background_fill_dark="*primary_700", button_primary_background_fill_hover_dark="*primary_800")


with gr.Blocks(title="ViJobGuard") as demo:
    gr.Markdown("# ViJobGuard\nDán nội dung tin tuyển dụng, hoặc tải ảnh chụp màn hình, để xem mô hình phân loại. "
                "Cần **đủ cả tin** (tiêu đề, mô tả, lương, công ty, liên hệ): chỉ có tiêu đề và mô tả thì kết quả "
                "kém tin cậy hơn.\n\n" + DISCLAIMER)
    img = gr.Image(label=f"Ảnh chụp tin tuyển dụng (không bắt buộc; PNG, JPEG, WebP, BMP; tối đa {MAX_MB} MB)",
                   sources=["upload", "clipboard"], height=320, buttons=[], elem_id=LOCKED[0])
    img.preprocess = _raw_path       # gán trên đối tượng, không tạo lớp con: Gradio sẽ ghi file .pyi vào app/
    ocr_note = gr.Markdown(OCR_HINT)
    # Không đặt max_length: trình duyệt sẽ lặng lẽ cắt bớt thay vì để _checked() báo văn bản quá dài
    inp = gr.Textbox(label="Nội dung tin tuyển dụng", lines=12, interactive=True, elem_id=LOCKED[2])
    btn = gr.Button("Phân loại", variant="primary", elem_id=LOCKED[1])
    out = gr.Label(label="Xác suất", num_top_classes=3)
    review_note = gr.Markdown()
    signals = gr.HTML()
    # always_last: nếu vẫn có ảnh lọt qua khóa, ảnh cuối được đọc sau. .then() chạy cả khi bước đọc ảnh lỗi.
    img.upload(_ui_ocr, inputs=img, outputs=[inp, ocr_note, out, review_note, signals], api_visibility="private",
               js=JS_LOCK, trigger_mode="always_last").then(None, js=JS_UNLOCK)
    img.clear(None, js=JS_HINT, outputs=ocr_note)
    btn.click(_ui_predict, inputs=inp, outputs=[out, review_note, signals])
    # Sửa văn bản thì xóa kết quả cũ, để không hiểu nhầm là kết quả của văn bản mới. Chạy trong trình duyệt, không gọi máy chủ.
    inp.input(None, js=JS_CLEAR, outputs=[out, review_note, signals])
    gr.Markdown("Mô hình TF-IDF + hồi quy logistic. API: [/docs](/docs).")

# max_file_size gấp đôi giới hạn thật: ảnh vượt giới hạn vừa phải tới được _ui_ocr để báo lỗi tiếng Việt, ảnh lớn hơn
# nữa bị Gradio chặn ngay (thông báo tiếng Anh). run_history=False: mặc định Gradio lưu các lần chạy trong trình duyệt.
# Gradio chưa dịch chữ trong khung tải ảnh sang tiếng Việt; ghi đè cho cả trình duyệt để tiếng Anh.
UPLOAD_TEXT = {"upload_text.drop_image": "Kéo ảnh vào đây", "upload_text.click_to_upload": "Bấm để chọn ảnh",
               "common.or": "hoặc"}
app = gr.mount_gradio_app(app, demo, path="/ui", max_file_size=2 * MAX_BYTES, run_history=False, theme=THEME,
                          i18n=gr.I18n(vi=UPLOAD_TEXT, en=UPLOAD_TEXT))
