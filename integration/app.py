"""单进程双任务 API 模板；主题适配器实现后才能完整启动。"""
from contextlib import asynccontextmanager
import math
import os
from pathlib import Path
import sys
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StrictStr
from integration.topic_adapter import TopicPredictor

ROOT = Path(__file__).resolve().parents[1]
SENTIMENT_DIR = Path(os.environ.get('SENTIMENT_DIR', ROOT/'deploy/sentiment_high')).resolve()
sys.path.insert(0, str(SENTIMENT_DIR))
from predict import Round2Predictor


@asynccontextmanager
async def lifespan(app):
    app.state.sentiment = Round2Predictor()
    app.state.topic = TopicPredictor(Path(os.environ.get('TOPIC_MODEL_DIR', ROOT/'topic_model')))
    yield


app = FastAPI(lifespan=lifespan)


class NewsRequest(BaseModel):
    news_text: StrictStr


@app.post('/predict_sentiment')
def sentiment(request: NewsRequest):
    try:
        return app.state.sentiment.predict(request.news_text)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post('/predict_topic')
def topic(request: NewsRequest):
    if not request.news_text.strip():
        raise HTTPException(status_code=422, detail='news_text 不能为空')
    result = app.state.topic.predict(request.news_text)
    if not isinstance(result.get('topic'), str) or result['topic'] not in {str(i) for i in range(1, 19)}:
        raise RuntimeError('主题模型返回了无效的字符串 ID')
    probability = float(result['probability'])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise RuntimeError('主题模型返回了无效的概率')
    return {'topic': result['topic'], 'probability': probability}
