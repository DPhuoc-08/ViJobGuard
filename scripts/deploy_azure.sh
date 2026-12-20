#!/usr/bin/env bash
# Deploy app kèm OCR lên Azure Container Apps (#217, #220).
#
#   bash scripts/deploy_azure.sh [tag]     # tag của ảnh trong kho, ví dụ 20261219b-amd64
#
# Cần: `az login` vào gói Azure for Students; ảnh đã push lên kho. Build và push (amd64, một nền tảng):
#   az acr login -n vijobguardacr
#   docker buildx build --platform linux/amd64 --provenance=false --sbom=false -f Dockerfile.ocr \
#     -t vijobguardacr.azurecr.io/vijobguard-ocr:<tag> --push .
# Phải tắt provenance/sbom: môi trường Express không kéo được ảnh dạng OCI index và báo nhầm thành lỗi
# "Authentication failed" dù quyền đúng (gặp ngày 19/12/2026).
# Lần đầu script hỏi HF_TOKEN (token CHỈ ĐỌC của repo model private) và không hiện khi gõ; token chỉ lưu thành
# secret của app trên Azure, không ghi ra file. Các lần sau chỉ đổi ảnh, mô hình và giữ nguyên token.
# Đổi mô hình: MODEL_ID=b8_lr_mix bash scripts/deploy_azure.sh <tag>
set -euo pipefail

RG=vijobguard-rg
ENVIRONMENT=vijobguard-env
APP=vijobguard
REGISTRY=vijobguardacr.azurecr.io
PULL_IDENTITY=vijobguard-pull     # user-assigned, quyền AcrPull; Express không nhận system-assigned
TAG=${1:-20261219b-amd64}
MODEL_ID=${MODEL_ID:-b8_lr}
HF_MODEL_REPO=${HF_MODEL_REPO:-vijobguard/vijobguard-models}
IMAGE="$REGISTRY/vijobguard-ocr:$TAG"

if [ -n "$(az containerapp list -g "$RG" --query "[?name=='$APP'].name" -o tsv 2>/dev/null)" ]; then
  echo "Updating $APP to $IMAGE (model $MODEL_ID)"
  az containerapp update -g "$RG" -n "$APP" --image "$IMAGE" \
    --set-env-vars MODEL_ID="$MODEL_ID" HF_MODEL_REPO="$HF_MODEL_REPO" -o none
else
  read -r -s -p "Paste the read-only HF_TOKEN, then press Enter (hidden): " HF_TOKEN
  echo
  [[ "$HF_TOKEN" == hf_* ]] || { echo "That does not look like a Hugging Face token; nothing was created."; exit 1; }
  echo "Creating $APP from $IMAGE (model $MODEL_ID); this takes a few minutes"
  IDENTITY_ID=$(az identity show -g "$RG" -n "$PULL_IDENTITY" --query id -o tsv 2>/dev/null)
  # Ảnh được kéo bằng danh tính, không dùng mật khẩu kho. Tắt hẳn khi không ai dùng (min 0), tối đa 1 bản.
  az containerapp create -g "$RG" -n "$APP" --environment "$ENVIRONMENT" --image "$IMAGE" \
    --registry-server "$REGISTRY" --user-assigned "$IDENTITY_ID" --registry-identity "$IDENTITY_ID" \
    --cpu 2 --memory 4Gi --min-replicas 0 --max-replicas 1 \
    --ingress external --target-port 7860 \
    --secrets hf-token="$HF_TOKEN" \
    --env-vars HF_TOKEN=secretref:hf-token HF_MODEL_REPO="$HF_MODEL_REPO" MODEL_ID="$MODEL_ID" -o none
  unset HF_TOKEN
fi

URL="https://$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv 2>/dev/null)"
echo "URL: $URL"
echo "Waiting for $URL/health"
for _ in $(seq 1 36); do
  if curl -sf -m 10 "$URL/health"; then echo; echo "App is up"; exit 0; fi
  sleep 5
done
echo "Health check did not pass in 3 minutes. See: az containerapp logs show -g $RG -n $APP --tail 50"
exit 1
