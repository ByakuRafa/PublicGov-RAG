FROM python:3.12-slim

# Permite alternar entre imagem leve CPU-only (padrao) e CUDA via build-arg:
#   docker build -f .dockerfile --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 .
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV TOKENIZERS_PARALLELISM=false \
    EMBEDDING_DEVICE=auto \
    EMBEDDING_DTYPE=auto \
    EMBEDDING_TEXT_ONLY=true

# Instala Poppler e Tesseract com suporte a Português
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-por \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url "${TORCH_INDEX_URL}" \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
