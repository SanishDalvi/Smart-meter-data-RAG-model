FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HF_HOME=/opt/hf_cache \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    TOKENIZERS_PARALLELISM=false

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && mkdir -p /opt/hf_cache \
    && python -c "from huggingface_hub import hf_hub_download; hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', 'tokenizer.json'); hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', 'onnx/model_quint8_avx2.onnx')" \
    && chmod -R a+rX /opt/hf_cache

COPY api.py .
COPY src/ ./src/
COPY web/ ./web/
COPY Data/energy.txt ./Data/energy.txt
COPY Data/energy_guide.txt ./Data/energy_guide.txt
COPY vector_store/energy.index ./vector_store/energy.index
COPY vector_store/chunks.pkl ./vector_store/chunks.pkl
COPY vector_store/metadata.json ./vector_store/metadata.json
COPY vector_store/energy_summary.db ./vector_store/energy_summary.db

EXPOSE 7860

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860}"]
