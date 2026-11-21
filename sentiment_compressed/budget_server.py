"""Local resource probe only; not included in sentiment deployment packages."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel,StrictStr
from predict import Round2Predictor

TOPICS=['上市保荐书','保荐/核查意见','公司章程','公司章程修订','关联交易','分配方案决议公告',
        '分配方案实施','分配预案','半年度报告全文','发行保荐书','年度报告全文','年度报告摘要',
        '独立董事候选人声明','独立董事提名人声明','独立董事述职报告','股东大会决议公告','诉讼仲裁','高管人员任职变动']
@asynccontextmanager
async def lifespan(app):
    profile=os.environ.get('SENTIMENT_PROFILE','best')
    if profile!='none':
        app.state.sentiment=Round2Predictor(profile=profile)
    topic=os.environ.get('TOPIC_PROBE','none')
    if topic!='none':
        app.state.topic=joblib.load(Path(__file__).parent/f'models/topic_probe/{topic}.joblib')
        app.state.topic.predict_proba(['公司年度报告全文'])
    yield
app=FastAPI(lifespan=lifespan)
class Request(BaseModel):
    news_text:StrictStr
@app.post('/predict_sentiment')
def sentiment(request:Request):
    try:
        return app.state.sentiment.predict(request.news_text)
    except ValueError as error:
        raise HTTPException(status_code=422,detail=str(error)) from error
@app.post('/predict_topic')
def topic(request:Request):
    if not request.news_text.strip():
        raise HTTPException(status_code=422,detail='Empty text')
    p=app.state.topic.predict_proba([request.news_text])[0];index=int(p.argmax())
    return {'topic':str(TOPICS.index(str(app.state.topic.classes_[index]))+1),'probability':float(p[index])}
