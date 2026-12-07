FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STREAMLIT_SERVER_HEADLESS=true
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home --uid 1000 vidwise \
    && install -d -o vidwise -g vidwise /app/data /app/data/transcripts /app/logs
ENV HOME=/home/vidwise HF_HOME=/home/vidwise/.cache/huggingface
COPY --chown=vidwise:vidwise config/ ./config/
USER vidwise
RUN python -c 'from config.settings import EMBEDDING_MODEL_ID, RERANKER_MODEL_ID; from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer(EMBEDDING_MODEL_ID, device="cpu"); CrossEncoder(RERANKER_MODEL_ID, device="cpu")'
COPY --chown=vidwise:vidwise . .
EXPOSE 7860
HEALTHCHECK CMD curl --fail http://localhost:7860/_stcore/health || exit 1
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]

