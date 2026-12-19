# ViJobGuard app (#115). Chạy trên Render (gói free, cổng lấy từ biến PORT) hoặc bất kỳ máy có Docker.
# Chỉ chép đúng các file app cần: không có data/, không có trọng số. Mô hình tải lúc khởi động
# từ repo private trên HF Hub (biến HF_MODEL_REPO, secret HF_TOKEN), xem app/README.md.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user requirements-app.txt .
RUN pip install --no-cache-dir --user -r requirements-app.txt

COPY --chown=user app/__init__.py app/main.py app/model.py app/ocr.py app/explain.py app/advice.yaml app/
COPY --chown=user src/__init__.py src/
COPY --chown=user src/data/__init__.py src/data/clean.py src/data/load.py src/data/text.py src/data/
COPY --chown=user src/features/__init__.py src/features/risk.py src/features/obfuscation.py src/features/
COPY --chown=user src/ocr/__init__.py src/ocr/engine.py src/ocr/pipeline.py src/ocr/prepare_models.py src/ocr/
COPY --chown=user reports/progress2/b21_selection_manifest.json reports/progress2/p1_thresholds.yaml reports/progress2/

EXPOSE 7860
# Dạng shell để đọc được $PORT (Render đặt sẵn); chạy local thì mặc định 7860
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}
