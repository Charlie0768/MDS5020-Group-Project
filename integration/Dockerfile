# 集成模板：主题负责人完成 topic_adapter.py 和 topic_model/ 后再构建验收。
FROM python:3.12-slim
ARG SENTIMENT_TIER=high
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    SENTIMENT_DIR=/app/sentiment TOPIC_MODEL_DIR=/app/topic_model
WORKDIR /app
COPY deploy/sentiment_${SENTIMENT_TIER}/ /app/sentiment/
COPY integration/topic-requirements.txt /app/topic-requirements.txt
RUN python -m pip install --no-cache-dir -r /app/sentiment/requirements.txt -r /app/topic-requirements.txt
COPY integration/ /app/integration/
COPY topic_model/ /app/topic_model/
COPY scripts/check_api.py /app/scripts/check_api.py
EXPOSE 5020
CMD ["python", "-m", "uvicorn", "integration.app:app", "--host", "0.0.0.0", "--port", "5020", "--workers", "1"]
