from contextlib import asynccontextmanager
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StrictStr
from predict import Round2Predictor


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = Round2Predictor(profile=os.environ.get("SENTIMENT_PROFILE", "best"))
    yield


app = FastAPI(lifespan=lifespan)


class NewsRequest(BaseModel):
    news_text: StrictStr


@app.post("/predict_sentiment")
def predict_sentiment(request: NewsRequest):
    try:
        return app.state.predictor.predict(request.news_text)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
