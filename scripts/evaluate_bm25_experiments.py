"""Select BM25 improvements on ViHealthQA Dev and evaluate the selection on Test."""

import argparse
import itertools
import json
import re
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from scripts.evaluate_bm25_data_variants import ALIASES
from scripts.evaluate_bm25_test import B, K1, RESULTS, read_split, segment


@dataclass(frozen=True)
class Features:
    aliases: bool = False
    keep_negation: bool = False
    bigrams: bool = False

    @property
    def label(self):
        return "+".join(name for name, enabled in asdict(self).items() if enabled) or "baseline"


BASELINE = Features()
FEATURE_SETS = sorted(
    (Features(*flags) for flags in itertools.product((False, True), repeat=3)),
    key=lambda features: sum(asdict(features).values()),
)
DEFAULT_PARAMS = (K1, B)
PARAMETERS = [DEFAULT_PARAMS] + [
    pair for pair in itertools.product((0.6, 0.9, 1.2, 1.5, 2.0), (0.0, 0.25, 0.5, 0.75, 1.0))
    if pair != DEFAULT_PARAMS
]


def feature_terms(text, words, stopwords, features):
    terms = [word for word in words if word not in stopwords]
    if features.bigrams:
        terms.extend(
            f"bigram:{left}:{right}"
            for left, right in zip(words, words[1:])
            if left not in stopwords and right not in stopwords
        )
    if features.aliases:
        text = unicodedata.normalize("NFC", text).lower()
        for pattern, tag in ALIASES:
            terms.extend(tag for _ in re.finditer(pattern, text))
    return terms


class Corpus:
    def __init__(self, rows, words):
        self.size = len(rows)
        assert len({row["id"] for row in rows}) == self.size
        self.texts = [row["answer"] for row in rows] + [row["question"] for row in rows]
        self.words = words


class BM25Index:
    def __init__(self, corpus, stopwords, features):
        self.size = corpus.size
        self.stopwords = stopwords - {"không"} if features.keep_negation else stopwords
        terms = [
            feature_terms(text, words, self.stopwords, features)
            for text, words in zip(corpus.texts, corpus.words, strict=True)
        ]
        self.query_terms = terms[self.size:]
        self.vocabulary = CountVectorizer(analyzer=lambda tokens: tokens)
        documents = self.vocabulary.fit_transform(terms[:self.size]).astype(float)
        self.queries = self.vocabulary.transform(self.query_terms)
        lengths = np.asarray(documents.sum(axis=1)).ravel()
        self.relative_lengths = lengths / lengths.mean()
        df = np.bincount(documents.indices, minlength=documents.shape[1])
        self.idf = np.log((self.size - df + 0.5) / (df + 0.5))
        self.documents = documents.tocoo()

    def weights(self, k1, b):
        norm = k1 * (1 - b + b * self.relative_lengths)
        weights = self.documents.copy()
        tf = weights.data
        weights.data = self.idf[weights.col] * (k1 + 1) * tf / (tf + norm[weights.row])
        return weights.tocsr().T

    def ranks(self, k1, b):
        scores = (self.queries @ self.weights(k1, b)).toarray()
        # Count the rows ranked ahead of gold. Tied scores keep CSV order.
        gold = np.arange(self.size)
        gold_scores = scores[gold, gold][:, None]
        ahead = (scores > gold_scores) | ((scores == gold_scores) & (gold < gold[:, None]))
        return ahead.sum(axis=1) + 1

    def benchmark(self, k1, b, query_ids):
        weights = self.weights(k1, b)
        times = []
        for query_id in query_ids:
            started = time.perf_counter_ns()
            query = self.vocabulary.transform([self.query_terms[query_id]])
            scores = (query @ weights).toarray()[0]
            np.argsort(-scores, kind="stable")[:10]
            times.append((time.perf_counter_ns() - started) / 1e6)
        p50, p95 = np.percentile(times[10:], [50, 95])
        return {"queries": len(times) - 10, "warmup": 10, "p50_ms": p50, "p95_ms": p95}


def evaluate(index, features, k1, b):
    ranks = index.ranks(k1, b)
    return {
        "features": features.label,
        "k1": k1,
        "b": b,
        "hit1_count": int((ranks == 1).sum()),
        "hit10_count": int((ranks <= 10).sum()),
        "hit1": float((ranks == 1).mean()),
        "hit10": float((ranks <= 10).mean()),
        "map": float((1 / ranks).mean()),
    }


def evaluation_key(result):
    return round(result["map"], 12), result["hit1_count"], result["hit10_count"]


def print_result(prefix, result):
    print(
        f"{prefix} {result['features']:<31} k1={result['k1']:g} b={result['b']:g} "
        f"Hit@1={result['hit1']:.4%} Hit@10={result['hit10']:.4%} MAP={result['map']:.4%}",
        flush=True,
    )


def load_corpus(split):
    rows = read_split(split)
    fields = [row[key] for key in ("answer", "question") for row in rows]
    return Corpus(rows, segment(fields))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "bm25_experiment_results.json")
    args = parser.parse_args()

    train_words = segment([row["answer"] for row in read_split("train")])
    df = Counter(term for words in train_words for term in set(words))
    stopwords = {term for term, count in df.items() if count >= len(train_words) / 2}
    dev = load_corpus("val")
    dev_runs = []
    for features in FEATURE_SETS:
        index = BM25Index(dev, stopwords, features)
        runs = [evaluate(index, features, *params) for params in PARAMETERS]
        dev_runs.extend(runs)
        print_result("Dev default  ", runs[0])
        print_result("Dev best grid", max(runs, key=evaluation_key))

    # Evaluation order breaks exact ties in favor of fewer features and default parameters.
    best = max(dev_runs, key=evaluation_key)
    print_result("Selected     ", best)
    chosen = next(features for features in FEATURE_SETS if features.label == best["features"])
    test = load_corpus("test")
    query_ids = np.random.default_rng(419).choice(test.size, size=110, replace=False)
    test_results = []
    for features, params in dict.fromkeys(((BASELINE, DEFAULT_PARAMS), (chosen, (best["k1"], best["b"])))):
        index = BM25Index(test, stopwords, features)
        result = evaluate(index, features, *params)
        result["pretokenized_latency"] = index.benchmark(*params, query_ids)
        test_results.append(result)
        print_result("Test         ", result)
        print("Pretokenized latency", result["pretokenized_latency"], flush=True)

    report = {
        "protocol": "One gold answer row per query; retain duplicate answer rows; ties follow CSV order.",
        "selection": "Dev MAP, then Hit@1, then Hit@10; exact ties favor fewer features and default parameters.",
        "latency_protocol": "CPU, pretokenized and feature-expanded queries, resident index; includes vectorization, sparse scoring and top 10 sorting.",
        "train_stopwords": sorted(stopwords),
        "dev_questions": dev.size,
        "test_questions": test.size,
        "dev_selected": best,
        "dev_runs": dev_runs,
        "test_results": test_results,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Results saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
