# --- Build stage ---
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# --- Runtime stage ---
FROM python:3.12-slim
WORKDIR /app

# Run as a non-root user (principle of least privilege)
RUN groupadd -r sentinelai && useradd -r -g sentinelai sentinelai

COPY --from=builder /root/.local /home/sentinelai/.local
COPY src/ ./src/
COPY models/ ./models/
COPY data/network_traffic.csv ./data/network_traffic.csv

ENV PATH=/home/sentinelai/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN mkdir -p logs && chown -R sentinelai:sentinelai /app
USER sentinelai

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
