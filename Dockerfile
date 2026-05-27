FROM python:3.11-slim

WORKDIR /app

# hnswlib (usado pelo chromadb) precisa de compilador C++; curl é usado no healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Instala PyTorch CPU-only ANTES do requirements.txt.
# Sem isso, pip puxa o wheel GPU (~2 GB) como dependência do sentence-transformers.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Dependências Python (torch já está instalado; pip não reinstala)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pré-baixa o modelo de embedding para que o primeiro start seja rápido.
# Passe --build-arg EMBEDDING_MODEL=outro-modelo se quiser trocar.
ARG EMBEDDING_MODEL=all-MiniLM-L6-v2
ENV HF_HOME=/app/.cache/huggingface
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

# Código da aplicação
COPY . .

# Garante que os diretórios de runtime existem
RUN mkdir -p data/docs data/chroma logs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=40s \
    CMD curl -f http://localhost:8000/health || exit 1

# 1 worker: o modelo de embedding é singleton via lru_cache;
# múltiplos workers carregariam uma cópia por processo.
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
