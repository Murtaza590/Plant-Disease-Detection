# ---- Plant Disease API image (small: TensorFlow Lite runtime, no full TensorFlow) ----
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /code

# 1) Install dependencies first: Docker caches this layer.
#    The pip cache is kept on your PC between builds, so a retry never re-downloads finished files.
COPY serving/requirements.txt ./requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=300 --retries 10 -r requirements.txt

# 2) Copy the application code and the exported champion model
COPY app ./app
COPY serving ./serving

# 3) Run as a normal (non-root) user, with a writable folder for prediction logs
RUN useradd --uid 1000 --create-home appuser \
    && mkdir -p /code/logs \
    && chown -R appuser /code
USER appuser

ENV SERVING_DIR=/code/serving \
    LOG_DIR=/code/logs \
    PORT=8000

EXPOSE 8000

# Docker marks the container "healthy" when /health answers
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.getenv('PORT', '8000'))"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]