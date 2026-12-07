"""Evaluate offline document expansion using questions paired with similar Train answers."""
import json

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from scripts.evaluate_bm25_experiments import BM25Index, Features, load_corpus
from scripts.evaluate_bm25_test import RESULTS, read_split


def canonical(text):
    return " ".join(text.lower().split())


def metrics(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = (order == np.arange(len(order))[:, None]).argmax(axis=1) + 1
    return dict(hit1=float(np.mean(ranks == 1)), hit10=float(np.mean(ranks <= 10)),
                map=float(np.mean(1 / ranks)))


def main():
    previous = json.loads((RESULTS / "bm25_experiment_results.json").read_text(encoding="utf8"))
    train = read_split("train")
    answers = [canonical(row["answer"]) for row in train]
    questions = [row["question"] for row in train]
    answer_vocab = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    question_vocab = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    train_answers = answer_vocab.fit_transform(answers)
    train_questions = question_vocab.fit_transform(questions)
    configurations = [(k, w) for k in (3, 10, 30) for w in (.05, .1, .2, .35)]
    report = {}
    for split in ("val", "test"):
        corpus = load_corpus(split)
        n = corpus.size
        docs = [canonical(text) for text in corpus.texts[:n]]
        bm = BM25Index(corpus, set(previous["train_stopwords"]), Features(aliases=True))
        base = (bm.queries @ bm.weights(.9, 1)).toarray()
        base /= np.maximum(base.max(axis=1, keepdims=True), 1e-12)
        similarities = (answer_vocab.transform(docs) @ train_answers.T).toarray()
        # Exclude exact train answer duplicates from neighbors.
        ids = {}
        for i, answer in enumerate(answers):
            ids.setdefault(answer, []).append(i)
        for i, doc in enumerate(docs):
            similarities[i, ids.get(doc, [])] = 0
        neighbor_ids = np.argsort(-similarities, axis=1, kind="stable")[:, :30].copy()
        query_matrix = question_vocab.transform(corpus.texts[n:])
        runs = []
        for k in sorted({k for k, _ in configurations}):
            neighbors = neighbor_ids[:, :k]
            weights = np.take_along_axis(similarities, neighbors, axis=1)
            mapping = csr_matrix((weights.ravel(), (np.repeat(np.arange(n), k), neighbors.ravel())),
                                 shape=(n, len(train)))
            expansion = normalize(mapping @ train_questions)
            extra = (query_matrix @ expansion.T).toarray()
            extra /= np.maximum(extra.max(axis=1, keepdims=True), 1e-12)
            for count, weight in configurations:
                if count == k:
                    runs.append(dict(k=k, weight=weight, **metrics((1-weight)*base + weight*extra)))
        best = max(runs, key=lambda row: row["map"])
        report[split] = dict(base=metrics(base), runs=runs, best=best)
        print(split, report[split]["base"], best, flush=True)
        configurations = [(best["k"], best["weight"])]
    (RESULTS / "bm25_expansion_results.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
