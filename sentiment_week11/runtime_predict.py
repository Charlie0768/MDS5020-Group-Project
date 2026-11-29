"""Offline predictor for the Week11 optimized sentiment candidate."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse
import json
from pathlib import Path
import joblib
from candidate_model import predict_probabilities
from inference_runtime import CompactSemanticEncoder
from features import processed,lexicon

ROOT=Path(__file__).resolve().parent

class Round2Predictor:
    """Keep the existing integration call Round2Predictor().predict(text)."""
    def __init__(self,profile=None):
        if profile not in (None,'week11','best'):
            raise ValueError('This package contains only the week11 profile')
        self.payload=joblib.load(ROOT/'models/candidate.joblib')
        self.threshold=self.payload['selection']['threshold']
        self.encoder=CompactSemanticEncoder(ROOT/'assets/encoder')
        # Load POS tagger, WordNet, stopwords, LM entries and ONNX kernels at startup.
        self.predict('Company profits were rising but costs did not increase. 公司净利润增长。')

    def predict(self,news_text):
        if not isinstance(news_text,str) or not news_text.strip():
            raise ValueError('news_text must be a non-empty string')
        positive=float(predict_probabilities(self.payload,[news_text],self.encoder.encode([news_text]))[0])
        label=1 if positive>self.threshold else -1
        return {'sentiment':label,'probability':positive if label==1 else 1-positive}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('news_text');args=parser.parse_args()
    print(json.dumps(Round2Predictor().predict(args.news_text),ensure_ascii=False))
