"""Shared, offline text processing used during both training and inference."""

import logging
import re
import tempfile
import unicodedata

import jieba


jieba.setLogLevel(logging.ERROR)
_TOKENIZER = jieba.Tokenizer()
_TOKENIZER.tmp_dir = tempfile.gettempdir()
_TOKEN_PATTERN = re.compile(r"[\u3400-\u9fff]+|[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[%+−-]")
_CJK = re.compile(r"[\u3400-\u9fff]")


def normalize_text(text):
    """Preserve numbers and negation while normalizing spacing and case."""
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def tokenize_words(text):
    """Use a bundled Chinese dictionary and regex tokens for English/numbers."""
    tokens = []
    for part in _TOKEN_PATTERN.findall(normalize_text(text)):
        if _CJK.search(part):
            tokens.extend(_TOKENIZER.cut(part, HMM=False))
        else:
            tokens.append(part)
    return tokens


def warmup_tokenizer():
    _TOKENIZER.initialize()
