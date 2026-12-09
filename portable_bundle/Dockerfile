FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=4

WORKDIR /app

# rasterio wheels include GDAL for the supported Python version.
COPY requirements-api.txt ./
COPY wildfire-07546/requirements.txt ./wildfire-07546/requirements.txt
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libexpat1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --upgrade pip \
    && pip install -r requirements-api.txt

COPY service.py ./service.py
COPY upload_pipeline.py ./upload_pipeline.py
COPY analytics.py ./analytics.py
COPY wildfire-07546 ./wildfire-07546
COPY service_models ./service_models

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /tmp/wildfire \
    && chown -R appuser:appuser /app /tmp/wildfire
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"

CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
