"""Offline features, estimators, and inference for the second experiment round."""
import json
import re
import tempfile
from pathlib import Path

import jieba
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from sentiment_features import normalize_text, tokenize_words

FINANCE_TERMS = ("收窄", "扭亏为盈", "转亏", "净利润", "同比增长", "同比下降", "业绩预增", "业绩预减",
                 "资产减值", "回购", "增持", "减持", "违约", "诉讼", "成本下降", "成本上升", "利润下滑")
_FINANCE_TOKENIZER = jieba.Tokenizer()
_FINANCE_TOKENIZER.tmp_dir = tempfile.gettempdir()
_FINANCE_READY = False
_PARTS = re.compile(r"[\u3400-\u9fff]+|[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[%+−-]|[.,;:!?，。；：！？]")
_BOUNDARIES = set(".,;:!?，。；：！？") | {"but", "however", "although", "但", "但是", "然而"}


def finance_normalize(text):
    text = normalize_text(text).replace("’", "'")
    text = re.sub(r"\bcan\s*'?t\b", "can not", text)
    text = re.sub(r"\bwon\s*'?t\b", "will not", text)
    text = re.sub(r"\bcannot\b", "can not", text)
    return re.sub(r"\b(\w+?)\s*n['’]t\b", r"\1 not", text)


def finance_tokens(text):
    global _FINANCE_READY
    if not _FINANCE_READY:
        _FINANCE_TOKENIZER.initialize()
        for word in FINANCE_TERMS:
            _FINANCE_TOKENIZER.add_word(word, freq=1_000_000)
        _FINANCE_READY = True
    tokens = []
    for part in _PARTS.findall(finance_normalize(text)):
        if re.search(r"[\u3400-\u9fff]", part):
            tokens.extend(_FINANCE_TOKENIZER.cut(part, HMM=False))
        else:
            tokens.append(part)
    return tokens


def negation_tokens(text):
    tokens = finance_tokens(text)
    result, remaining = [], 0
    for i, token in enumerate(tokens):
        if token in _BOUNDARIES:
            remaining = 0
        if remaining and token not in _BOUNDARIES:
            result.append("NEG_" + token)
            remaining -= 1
        else:
            result.append(token)
        if token in {"not", "no", "never", "without", "不", "未", "没有", "无"}:
            remaining = 0 if i + 1 < len(tokens) and tokens[i + 1] == "only" else 3
    return result


class NBWeight(BaseEstimator, TransformerMixin):
    """Supervised NB log-count ratios, learned strictly within training folds."""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        y = np.asarray(y)
        positive = np.asarray(X[y == 1].sum(axis=0)).ravel() + self.alpha
        negative = np.asarray(X[y == -1].sum(axis=0)).ravel() + self.alpha
        self.ratio_ = np.log(positive / positive.sum()) - np.log(negative / negative.sum())
        return self

    def transform(self, X):
        return X.multiply(self.ratio_).tocsr()


class FinancialSignals(BaseEstimator, TransformerMixin):
    """Prespecified relation flags; their class effects are learned from each training fold."""
    patterns = (
        r"\b(narrow\w*|reduc\w*)\b.{0,25}\bloss\w*\b|亏损.{0,4}收窄|扭亏",
        r"\b(profit\w*|earning\w*)\b.{0,20}\b(fall\w*|drop\w*|declin\w*)\b|利润.{0,8}(下[降滑]|减少)",
        r"\b(profit\w*|earning\w*)\b.{0,20}\b(ris\w*|grow\w*|increas\w*)\b|利润.{0,8}(增长|上升)",
        r"\b(lower\w*|reduc\w*|cut\w*)\b.{0,25}\b(cost\w*|expense\w*)\b|成本.{0,4}(下降|降低)",
        r"\b(cost\w*|expense\w*)\b.{0,25}\b(up|ris\w*|increas\w*)\b|成本.{0,4}(上升|增加)",
        r"\b(not|no|never|without)\b|不|未|没有",
        r"\b(but|however|although|despite)\b|但是|然而|尽管",
        r"\b(may|might|expect\w*|forecast\w*)\b|预计|预期|可能",
        r"\b(lawsuit\w*|fraud|litigation|default\w*)\b|诉讼|违约|欺诈",
        r"\bright\w* issue\b|\bshare\w* (issue|placement)\b|增发|配股",
    )

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = [[float(bool(re.search(pattern, normalize_text(text)))) for pattern in self.patterns] for text in X]
        return sparse.csr_matrix(values, dtype=np.float32)


def text_features(style):
    binary = style == "nb"
    vectorizer = CountVectorizer if binary else TfidfVectorizer
    options = {"binary": True, "dtype": np.float64} if binary else {"sublinear_tf": True, "dtype": np.float32}
    tokenizer = tokenize_words if style == "base" else finance_tokens
    if style in ("negation", "trigram"):
        tokenizer = negation_tokens
    char = vectorizer(preprocessor=normalize_text, lowercase=False, analyzer="char", ngram_range=(2, 5),
                      min_df=2, max_features=120_000, **options)
    word = vectorizer(tokenizer=tokenizer, token_pattern=None, lowercase=False,
                      ngram_range=(1, 3 if style == "trigram" else 2), min_df=2, max_features=50_000, **options)
    branches = [("char", char), ("word", word)]
    if style == "signals":
        branches.append(("financial_signals", FinancialSignals()))
    return FeatureUnion(branches)


def make_model(config, cache=None, seed=20261121):
    weight = config["weight"]
    if weight == "none":
        weight = None
    elif weight.startswith("neg"):
        weight = {-1: float(weight[3:]), 1: 1.0}
    common = {"C": config["C"], "class_weight": weight, "random_state": seed}
    classifier = LogisticRegression(solver="liblinear", max_iter=3000, **common)
    if config["style"] == "semantic":
        return classifier
    if config["model"] == "svm":
        classifier = LinearSVC(dual="auto", max_iter=10000, **common)
    steps = [("features", text_features(config["style"]))]
    if config["style"] == "nb":
        steps.append(("nb_weight", NBWeight(config["alpha"])))
    steps.append(("classifier", classifier))
    pipeline = Pipeline(steps, memory=cache)
    if config["model"] == "svm":
        return CalibratedClassifierCV(pipeline, method="sigmoid", ensemble=False,
            cv=StratifiedKFold(3, shuffle=True, random_state=seed), n_jobs=1)
    return pipeline


def positive_probability(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def clear_model_cache(model):
    if isinstance(model, Pipeline):
        model.memory = None
    if isinstance(model, CalibratedClassifierCV):
        clear_model_cache(model.estimator)
        for calibrated in model.calibrated_classifiers_:
            clear_model_cache(calibrated.estimator)


class SemanticEncoder:
    """Frozen local ONNX model, masked mean pooling, and row L2 normalization."""
    def __init__(self, directory, threads=2):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        directory = Path(directory)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        token_config = json.loads((directory / "tokenizer_config.json").read_text())
        pad_token = token_config["pad_token"]
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(pad_token), pad_token=pad_token)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / "onnx/model_qint8_arm64.onnx"), options,
                                           providers=["CPUExecutionProvider"])
        self.input_names = [node.name for node in self.session.get_inputs()]

    def encode(self, texts, batch_size=1):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer.encode_batch(list(texts[start:start + batch_size]))
            inputs = {"input_ids": np.asarray([x.ids for x in batch], dtype=np.int64),
                      "attention_mask": np.asarray([x.attention_mask for x in batch], dtype=np.int64),
                      "token_type_ids": np.asarray([x.type_ids for x in batch], dtype=np.int64)}
            hidden = self.session.run(None, {name: inputs[name] for name in self.input_names})[0]
            mask = inputs["attention_mask"][..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            vectors.append(pooled)
        return np.concatenate(vectors).astype(np.float32)
