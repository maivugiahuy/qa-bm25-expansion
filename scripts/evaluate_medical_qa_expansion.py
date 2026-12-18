"""Compare BM25 and the two ViHealthQA expansion configurations on a new 50/50 split."""
import json
import unicodedata
from itertools import chain

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from scripts.evaluate_bm25_expansion import canonical
from scripts.evaluate_bm25_experiments import BM25Index, Corpus, Features, feature_terms
from scripts.evaluate_bm25_fields import length_norm, postings, read, scale_scores, write_json
from scripts.evaluate_bm25_test import RESULTS, ROOT, segment
from scripts.retrieval_metrics import single_gold_metrics


DATA = ROOT / "data" / "medical-vietnamese-qa"
SEED = 419
BATCH = 128
METHODS = ("bm25_classic_idf", "bm25_positive_idf", "bm25_tfidf_fusion", "bm25f_positive_idf")


def split_rows(rows):
    """Keep identical normalized questions or answers on the same side."""
    source, target = [], []
    for field in ("question", "answer"):
        seen = {}
        for i, row in enumerate(rows):
            key = canonical(unicodedata.normalize("NFKC", row[field]))
            first = seen.setdefault(key, i)
            if i != first:
                source.append(i)
                target.append(first)
    graph = csr_matrix((np.ones(len(source)), (source, target)), shape=(len(rows), len(rows)))
    count, labels = connected_components(graph, directed=False)
    groups = [[] for _ in range(count)]
    for i, label in enumerate(labels):
        groups[label].append(i)
    quota = len(rows) // 2
    train = []
    for label in np.random.default_rng(SEED).permutation(count):
        if len(groups[label]) <= quota - len(train):
            train.extend(groups[label])
        if len(train) == quota:
            break
    if len(train) != quota:
        raise RuntimeError("Could not construct the requested half split with duplicate grouping.")
    in_train = set(train)
    return ([rows[i] for i in sorted(train)],
            [row for i, row in enumerate(rows) if i not in in_train])


def as_jsonl(rows, path):
    with path.open("w", encoding="utf8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def gold_ranks(scores, start):
    gold = np.arange(start, start + scores.shape[0])
    at_gold = scores[np.arange(len(gold)), gold][:, None]
    ahead = (scores > at_gold) | ((scores == at_gold) & (np.arange(scores.shape[1]) < gold[:, None]))
    return ahead.sum(axis=1) + 1


def main():
    source = DATA / "medical-vietnamese-Q&A.jsonl"
    with source.open(encoding="utf-8-sig") as stream:
        rows = [{"id": i, **json.loads(line)} for i, line in enumerate(stream) if line.strip()]
    train, test = split_rows(rows)
    for field in ("question", "answer"):
        train_text = {canonical(unicodedata.normalize("NFKC", row[field])) for row in train}
        test_text = {canonical(unicodedata.normalize("NFKC", row[field])) for row in test}
        assert not (train_text & test_text)
    as_jsonl(train, DATA / "train_50.jsonl")
    as_jsonl(test, DATA / "test_50.jsonl")
    print(f"Loaded {len(rows)} rows. Train={len(train)}, Test={len(test)}", flush=True)

    n = len(test)
    stop = set(read(RESULTS / "bm25_experiment_results.json")["train_stopwords"])
    features = Features(aliases=True)
    dev_config = read(RESULTS / "bm25_fields_idf_check.json")["dev_selected"]
    field_weight, field_b = dev_config["positive_bm25f"]
    previous_fusion = read(RESULTS / "bm25_expansion_results.json")["val"]["best"]
    k, fusion_weight = previous_fusion["k"], previous_fusion["weight"]
    train_answers = [canonical(row["answer"]) for row in train]
    train_questions = [row["question"] for row in train]
    docs = [row["answer"] for row in test]
    queries = [row["question"] for row in test]
    texts = docs + queries + train_questions
    words = segment(texts)
    terms = [feature_terms(text, tokens, stop, features)
             for text, tokens in zip(texts, words, strict=True)]
    base = BM25Index(Corpus(test, words[:2*n]), stop, features)
    base_weights = base.weights(.9, 1)
    base_documents = base.documents.tocsr()
    positive_weights = postings(length_norm(base_documents, 1), base_documents, positive_idf=True)
    print("Segmentation and baseline index complete", flush=True)

    av = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    train_vectors = av.fit_transform(train_answers)
    test_vectors = av.transform([canonical(doc) for doc in docs])
    neighbor_ids, neighbor_scores = [], []
    for start in range(0, n, BATCH):
        similarities = (test_vectors[start:start+BATCH] @ train_vectors.T).toarray()
        top = np.argsort(-similarities, axis=1, kind="stable")[:, :k].copy()
        neighbor_ids.append(top)
        neighbor_scores.append(np.take_along_axis(similarities, top, axis=1))
    ids = np.concatenate(neighbor_ids).ravel()
    values = np.concatenate(neighbor_scores).ravel()
    mapping = csr_matrix((values, (np.repeat(np.arange(n), k), ids)), shape=(n, len(train)))
    mapping.eliminate_zeros()

    question_vocab = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    fusion_index = normalize(mapping @ question_vocab.fit_transform(train_questions)).T.tocsr()
    fusion_queries = question_vocab.transform(queries)
    vocabulary = CountVectorizer(analyzer=lambda tokens: tokens)
    vocabulary.fit(chain(terms[:n], terms[2*n:]))
    documents = vocabulary.transform(terms[:n])
    membership = mapping.copy()
    membership.data.fill(1)
    field = membership @ vocabulary.transform(terms[2*n:])
    bm25f_index = postings(length_norm(documents, 1) + field_weight * length_norm(field, field_b),
                           documents + field, positive_idf=True)
    bm25f_queries = vocabulary.transform(terms[n:2*n])
    print("Both expanded indexes ready", flush=True)

    ranks_by_method = {name: [] for name in METHODS}
    positive_by_method = {name: [] for name in METHODS}

    def record(name, scores, start):
        ranks_by_method[name].extend(gold_ranks(scores, start))
        positive_by_method[name].extend((scores > 0).sum(axis=1))

    for start in range(0, n, BATCH):
        block = slice(start, start + BATCH)
        scores = (base.queries[block] @ base_weights).toarray()
        record("bm25_classic_idf", scores, start)
        record("bm25_positive_idf", (base.queries[block] @ positive_weights).toarray(), start)
        extra = (fusion_queries[block] @ fusion_index).toarray()
        fused = (1 - fusion_weight) * scale_scores(scores) + fusion_weight * scale_scores(extra)
        record("bm25_tfidf_fusion", fused, start)
        record("bm25f_positive_idf", (bm25f_queries[block] @ bm25f_index).toarray(), start)

    results = {}
    for name in METHODS:
        ranks, positive = np.asarray(ranks_by_method[name]), positive_by_method[name]
        assert len(ranks) == n and np.all((1 <= ranks) & (ranks <= n))
        results[name] = {
            "hit1_count": int((ranks == 1).sum()), "hit10_count": int((ranks <= 10).sum()),
            "hit1": float((ranks == 1).mean()), "hit10": float((ranks <= 10).mean()),
            **single_gold_metrics(ranks, positive),
        }
    write_json(RESULTS / "results_50.json", {
        "dataset": "Dqdung205/medical-vietnamese-qa",
        "revision": "a86c207f99512f15601da81071c21d2abf53303a",
        "seed": SEED, "train": len(train), "test": n,
        "unique_test_answers": len({canonical(doc) for doc in docs}),
        "protocol": "Group exact normalized questions and answers before splitting. "
                    "One gold row per query; retain duplicate rows; ties follow source order.",
        "parameters": {"k1": .9, "answer_b": 1, "neighbors": k,
                       "fusion_tfidf_weight": fusion_weight, "bm25f_field_weight": field_weight,
                       "bm25f_field_b": field_b},
        "results": results,
    })
    write_json(RESULTS / "medical_qa_test_ranks.json", {
        "dataset": "Dqdung205/medical-vietnamese-qa", "seed": SEED, "test": n,
        "ranks": {name: np.asarray(ranks).tolist() for name, ranks in ranks_by_method.items()},
    })
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
