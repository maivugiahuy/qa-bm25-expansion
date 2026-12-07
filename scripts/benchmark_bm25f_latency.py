"""Measure raw-query to top-10 latency for the selected ViHealthQA BM25F model."""
import argparse
import re
import subprocess
import tempfile
import time
import unicodedata
from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from scripts.evaluate_bm25_expansion import canonical, metrics
from scripts.evaluate_bm25_experiments import Features, feature_terms
from scripts.evaluate_bm25_fields import length_norm, postings, read
from scripts.evaluate_bm25_test import QUERY_SEGMENTER_JAVA, RESULTS, SEGMENTER, read_split, segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    split = parser.parse_args().split
    started_build = time.perf_counter()
    stop = set(read(RESULTS / "bm25_experiment_results.json")["train_stopwords"])
    report = read(RESULTS / "bm25_fields_idf_check.json")
    weight, field_b = report["dev_selected"]["positive_bm25f"]
    train = read_split("train")
    rows = read_split(split)
    n = len(rows)
    train_answers = [canonical(row["answer"]) for row in train]
    answers = [row["answer"] for row in rows]
    test_answers = [canonical(answer) for answer in answers]
    input_texts = answers + [row["question"] for row in train]
    features = Features(aliases=True)
    input_terms = [feature_terms(text, words, stop, features)
                   for text, words in zip(input_texts, segment(input_texts), strict=True)]
    document_terms, train_questions = input_terms[:n], input_terms[n:]
    prepared = time.perf_counter()

    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    train_vectors = tfidf.fit_transform(train_answers)
    similarities = (tfidf.transform(test_answers) @ train_vectors.T).toarray()
    duplicates = defaultdict(list)
    for i, answer in enumerate(train_answers):
        duplicates[answer].append(i)
    for i, answer in enumerate(test_answers):
        similarities[i, duplicates[answer]] = 0
    neighbors = np.argsort(-similarities, axis=1, kind="stable")[:, :30]
    owner, position = np.nonzero(np.take_along_axis(similarities, neighbors, axis=1) > 0)
    mapping = csr_matrix((np.ones(len(owner)), (owner, neighbors[owner, position])),
                         shape=(n, len(train)))
    joined = time.perf_counter()
    vocabulary = CountVectorizer(analyzer=lambda x: x)
    documents = vocabulary.fit_transform(chain(document_terms, train_questions))[:n]
    field = mapping @ vocabulary.transform(train_questions)
    index = postings(length_norm(documents, 1) + weight * length_norm(field, field_b),
                     documents + field, positive_idf=True)
    finished = time.perf_counter()
    print(f"Read and preprocess: {prepared-started_build:.3f} s", flush=True)
    print(f"TF-IDF and neighbor lookup: {joined-prepared:.3f} s", flush=True)
    print(f"BM25F postings: {finished-joined:.3f} s", flush=True)
    print(f"Index build total: {finished-started_build:.3f} s", flush=True)

    queries = [row["question"] for row in rows]
    query_terms = [feature_terms(text, words, stop, features)
                   for text, words in zip(queries, segment(queries), strict=True)]
    scores = (vocabulary.transform(query_terms) @ index).toarray()
    expected = next(row for row in report[split]["runs"]
                    if row["method"] == "positive_bm25f" and row["param"] == [weight, field_b])
    results = metrics(scores)
    for metric, score in results.items():
        np.testing.assert_allclose(score, expected[metric], rtol=0, atol=1e-5)
    print(f"{split}: field weight {weight}, field b {field_b}, {n} indexed answers", flush=True)
    print(f"Hit@1: {results['hit1']:.4%}, Hit@10: {results['hit10']:.4%}, "
          f"MAP: {results['map']:.4%}", flush=True)

    measurements = []
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "QuerySeg.java"
        source.write_text(QUERY_SEGMENTER_JAVA, encoding="ascii")
        command = ["java", "-Dfile.encoding=UTF-8", "-cp", "VnCoreNLP-1.2.jar", str(source)]
        with subprocess.Popen(command, cwd=SEGMENTER, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, encoding="utf-8") as process:
            try:
                for i, row_id in enumerate(np.random.default_rng(419).choice(n, 120, replace=False)):
                    question = queries[row_id]
                    started = time.perf_counter_ns()
                    process.stdin.write(" ".join(unicodedata.normalize("NFC", question).lower().split()) + "\n")
                    process.stdin.flush()
                    for line in process.stdout:
                        if line.startswith("TOK "):
                            words = re.findall(r"\w+", line[4:])
                            break
                    else:
                        raise RuntimeError("VnCoreNLP stopped")
                    segmented = time.perf_counter_ns()
                    tokens = feature_terms(question, words, stop, Features(aliases=True))
                    row_scores = (vocabulary.transform([tokens]) @ index).toarray()[0]
                    top10 = np.argsort(-row_scores, kind="stable")[:10]
                    ended = time.perf_counter_ns()
                    assert tokens == query_terms[row_id]
                    np.testing.assert_array_equal(top10, np.argsort(-scores[row_id], kind="stable")[:10])
                    if i >= 20:
                        measurements.append([segmented - started, ended - segmented, ended - started])
            finally:
                process.stdin.close()
    print(f"Measured queries: {len(measurements)} (20 warmups)")
    stats = np.percentile(np.asarray(measurements) / 1e6, (50, 95), axis=0).T
    for name, (p50, p95) in zip(("VnCoreNLP", "BM25F + top 10", "End to end"), stats, strict=True):
        print(f"{name}: p50={p50:.3f} ms, p95={p95:.3f} ms")


if __name__ == "__main__":
    main()
