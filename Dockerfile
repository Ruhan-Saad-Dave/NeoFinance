FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    PORT=7860 \
    ALLOW_SERVER_KEYS=false \
    GRADIO_SHARE=false

WORKDIR /app

# Install system audio dependency for soundfile / Whisper
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && grep -v -E '^torch$' requirements.txt > /tmp/req_no_torch.txt \
    && pip install --no-cache-dir -r /tmp/req_no_torch.txt \
    && rm -f /tmp/req_no_torch.txt

COPY app.py config.json ./
COPY neofinance/ ./neofinance/
COPY models/ ./models/
COPY data/ ./data/

# Run as non-root user for container security
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["python", "app.py"]
