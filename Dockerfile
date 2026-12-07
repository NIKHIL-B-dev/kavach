# Kavach gateway image. Deployed on SnapDeploy's free tier (see docs/SETUP_FREE_TIER.md).
# SnapDeploy builds it for linux/arm64; every dependency ships arm64 wheels.
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip \
 && pip wheel --no-cache-dir --wheel-dir /wheels .

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080
WORKDIR /app
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels \
 && useradd --create-home --uid 10001 kavach
COPY config ./config
ENV KAVACH_MODELS_FILE=/app/config/models.yaml \
    KAVACH_QUOTA_STATE_FILE=/tmp/kavach/quota_state.json
USER kavach
EXPOSE 8080
# The platform may set PORT at runtime, overriding the 8080 above; set the port to
# 8080 in SnapDeploy's form to match. The platform terminates TLS and forwards plain
# HTTP; --proxy-headers lets rate limiting see the real client address.
CMD exec uvicorn kavach.api.app:create_app --factory --host 0.0.0.0 --port ${PORT} \
    --proxy-headers --forwarded-allow-ips="*" --no-server-header
