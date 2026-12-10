"""Sparse binary text recipes with a deterministic transport normalization ablation."""

from dataclasses import dataclass
from html import unescape
import re
from unicodedata import normalize

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression


ESCAPED_BYTES = re.compile(r"(?:\\x[0-9a-fA-F]{2})+")
ESCAPES = re.compile(r'\\[nrt"]')
PUNCTUATION = re.compile(r"[^\w]+", re.UNICODE)


def decode_text(value):
    def decode_bytes(match):
        source = match.group()
        payload = bytes.fromhex(source.replace(r"\x", ""))
        try:
            return payload.decode("utf-8")
        except UnicodeDecodeError:
            return source

    value = ESCAPES.sub(lambda match: '"' if match.group() == r'\"' else " ", value)
    value = ESCAPED_BYTES.sub(decode_bytes, value)
    return " ".join(normalize("NFKC", unescape(value)).split())


def text_group(value):
    decoded = decode_text(value).casefold()
    return PUNCTUATION.sub(" ", decoded).strip() or decoded


def encoded_inputs(vectorizers, values, decode):
    texts = [decode_text(value) for value in values] if decode else values
    return hstack([encoder.transform(texts) for encoder in vectorizers], format="csr")


@dataclass
class TextModel:
    vectorizers: list
    decode: bool
    model: LogisticRegression
    tfidf: TfidfTransformer | None
    ratio: np.ndarray | None

    def predict(self, values):
        features = encoded_inputs(self.vectorizers, values, self.decode)
        if self.tfidf is not None:
            features = self.tfidf.transform(features)
        if self.ratio is not None:
            features = features.multiply(self.ratio).tocsr()
        return self.model.predict_proba(features)[:, 1]


def learn(values, labels, recipe, options, seed):
    normalize_input = recipe["decode"]
    texts = [decode_text(value) for value in values] if normalize_input else values
    binary = recipe["weight"] != "tfidf"
    vectorizers = [
        CountVectorizer(ngram_range=(1, 2), max_features=options["word_max_features"],
                        min_df=options["min_df"], binary=binary),
        CountVectorizer(analyzer="char", ngram_range=(3, 5), max_features=options["char_max_features"],
                        min_df=options["min_df"], binary=binary),
    ]
    features = hstack([encoder.fit_transform(texts) for encoder in vectorizers], format="csr")
    tfidf = ratio = None
    if recipe["weight"] == "tfidf":
        tfidf = TfidfTransformer().fit(features)
        features = tfidf.transform(features)
    elif recipe["weight"] == "nb":
        counts = [np.asarray(features[labels == value].sum(axis=0)).ravel() + 1 for value in (0, 1)]
        negative, positive = (values / values.sum() for values in counts)
        ratio = np.log(positive / negative)
        features = features.multiply(ratio).tocsr()
    model = LogisticRegression(C=options["C"], max_iter=500, random_state=seed).fit(features, labels)
    return TextModel(vectorizers, normalize_input, model, tfidf, ratio)
