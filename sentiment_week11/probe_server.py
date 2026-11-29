"""Local resource probe, excluded from the deployable sentiment bundle."""
from contextlib import asynccontextmanager
import os
import sys
sys.path.insert(0,os.environ['WEEK11_DEPLOY_DIR'])
from app import app
from pydantic import BaseModel,StrictStr
original_lifespan=app.router.lifespan_context
TOPICS=['上市保荐书','保荐/核查意见','公司章程','公司章程修订','关联交易','分配方案决议公告',
        '分配方案实施','分配预案','半年度报告全文','发行保荐书','年度报告全文','年度报告摘要',
        '独立董事候选人声明','独立董事提名人声明','独立董事述职报告','股东大会决议公告','诉讼仲裁','高管人员任职变动']
@asynccontextmanager
async def lifespan(app):
    async with original_lifespan(app):
        if os.environ.get('WEEK11_TOPIC_MODEL'):
            import joblib
            app.state.topic=joblib.load(os.environ['WEEK11_TOPIC_MODEL'])
            app.state.topic.predict_proba(['公司年度报告全文'])
        yield
app.router.lifespan_context=lifespan
class News(BaseModel):news_text:StrictStr
@app.post('/predict_topic')
def predict_topic(request:News):
    p=app.state.topic.predict_proba([request.news_text])[0];index=int(p.argmax())
    return {'topic':str(TOPICS.index(str(app.state.topic.classes_[index]))+1),'probability':float(p[index])}
