"""Offline round-two inference. Initialize once at API startup."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from r2_models import positive_probability
from inference_runtime import CompactSemanticEncoder

ROOT = Path(__file__).resolve().parent


class Round2Predictor:
    def __init__(self, model_path=None, encoder_dir=ROOT / "assets/encoder", profile=None):
        if profile is None:
            config = ROOT / 'deployment.json'
            profile = json.loads(config.read_text())['profile'] if config.exists() else 'best'
        if profile not in ("best", "lightweight", "medium"):
            raise ValueError("profile must be best, medium or lightweight")
        if model_path is None:
            filename = {"best": "sentiment_round2.joblib", "medium": "sentiment_medium.joblib", "lightweight": "sentiment_lightweight.joblib"}[profile]
            model_path = ROOT / "models" / filename
        self.payload = joblib.load(model_path)
        self.selection = self.payload["selection"]
        self.threshold = self.selection["threshold"]
        self.encoder = None
        if self.selection["stage"] in ("R4_semantic", "R5_blend"):
            self.encoder = CompactSemanticEncoder(encoder_dir)
        # Load dictionaries and execute ONNX kernels before accepting requests.
        self.positive_probabilities(["公司净利润增长。 Company reports a profit increase."])

    def positive_probabilities(self, texts):
        if self.selection["stage"] == "R5_blend":
            lexical = positive_probability(self.payload["lexical"], texts)
            semantic = positive_probability(self.payload["semantic"], self.encoder.encode(texts))
            weight = self.selection["semantic_weight"]
            probabilities = (1-weight)*lexical + weight*semantic
        else:
            X = self.encoder.encode(texts) if self.encoder is not None else texts
            probabilities = positive_probability(self.payload["model"], X)
        if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("Invalid model probability")
        return probabilities

    def predict(self, news_text):
        if not isinstance(news_text, str) or not news_text.strip():
            raise ValueError("news_text must be a non-empty string")
        positive = float(self.positive_probabilities([news_text])[0])
        sentiment = 1 if positive > self.threshold else -1
        return {"sentiment": sentiment, "probability": positive if sentiment == 1 else 1-positive}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("news_text")
    parser.add_argument("--profile", choices=("best", "medium", "lightweight"), default=None)
    args = parser.parse_args()
    print(json.dumps(Round2Predictor(profile=args.profile).predict(args.news_text), ensure_ascii=False))
