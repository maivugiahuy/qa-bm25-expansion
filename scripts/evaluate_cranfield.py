"""Evaluate the two reference-question methods on Cranfield's held-out queries."""

import argparse
import re
from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from scripts.evaluate_bm25_fields import length_norm, postings, read, scale_scores, write_json
from scripts.evaluate_bm25_test import RESULTS, ROOT
from scripts.retrieval_metrics import per_query_ranked, ranked_metrics


def records(path):
    text = path.read_text(encoding="latin1")
    for block in re.split(r"(?m)^\.I[ \t]+", text)[1:]:
        identifier, *lines = block.splitlines()
        fields = defaultdict(list)
        field = ""
        for line in lines:
            if re.fullmatch(r"\.[A-Z]", line.strip()):
                field = line.strip()[1:]
            else:
                fields[field].append(line)
        yield int(identifier), {key: " ".join(value) for key, value in fields.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/Cranfield")
    args = parser.parse_args()
    docs = dict(records(args.data / "cran.all.1400"))
    queries = [fields["W"] for _, fields in records(args.data / "cran.qry")]
    assert len(docs) == 1400 and len(queries) == 225
    doc_ids = sorted(docs)
    positions = {number: i for i, number in enumerate(doc_ids)}
    texts = [f"{docs[number].get('T', '')} {docs[number].get('W', '')}" for number in doc_ids]
    relevance = np.zeros((len(queries), len(texts)), dtype=bool)
    for row in (args.data / "cranqrel").read_text(encoding="ascii").splitlines():
        if row.strip():
            query_id, document_id, grade = map(int, row.split())
            if 1 <= grade <= 4:
                # Glasgow qrels use the 1-based query order, rather than the .I tag.
                relevance[query_id - 1, positions[document_id]] = True
    assert relevance.sum() == 1612 and np.all(relevance.any(axis=1))

    permuted = np.random.default_rng(419).permutation(len(queries))
    train, test = np.sort(permuted[:112]), np.sort(permuted[112:])
    training_queries = [queries[i] for i in train]
    aliases = defaultdict(set)
    for train_row, doc_row in zip(*np.nonzero(relevance[train]), strict=True):
        aliases[doc_row].add(train_row)
    bank = sorted(aliases)
    answer_vocab = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    neighbors = read(RESULTS / "bm25_expansion_results.json")["val"]["best"]["k"]
    bank_vectors = answer_vocab.fit_transform([texts[i] for i in bank])
    similarities = (answer_vocab.transform(texts) @ bank_vectors.T).toarray()
    similarities[bank, np.arange(len(bank))] = 0.0
    top = np.argsort(-similarities, kind="stable")[:, :neighbors]
    values = np.take_along_axis(similarities, top, axis=1)
    source, slot = np.nonzero(values > 0)
    mapping = csr_matrix((values[source, slot], (source, top[source, slot])),
                         shape=(len(texts), len(bank)))
    owners = [(bank_row, query_row) for bank_row, doc_row in enumerate(bank)
              for query_row in sorted(aliases[doc_row])]
    bank_row, query_row = zip(*owners)
    links = csr_matrix((np.ones(len(owners)), (bank_row, query_row)),
                       shape=(len(bank), len(train)))

    def tokenize(value):
        return [term for term in re.findall(r"[a-z0-9]+", value.lower()) if term not in ENGLISH_STOP_WORDS]

    term_vocab = CountVectorizer(analyzer=tokenize)
    term_vocab.fit(chain(texts, training_queries))
    document_terms = term_vocab.transform(texts)
    q = term_vocab.transform(queries)
    normal = length_norm(document_terms, 1)
    plain = (q @ postings(normal, document_terms, positive_idf=True)).toarray()
    base = (q[test] @ postings(normal, document_terms)).toarray()

    question_vocab = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    extra_index = normalize((mapping @ links) @ question_vocab.fit_transform(training_queries))
    extra = (question_vocab.transform([queries[i] for i in test]) @ extra_index.T).toarray()
    fusion_weight = read(RESULTS / "bm25_expansion_results.json")["val"]["best"]["weight"]
    fusion = (1 - fusion_weight) * scale_scores(base) + fusion_weight * scale_scores(extra)

    membership = mapping.copy()
    membership.data.fill(1)
    question_counts = (membership @ links) @ term_vocab.transform(training_queries)
    field_weight, field_b = read(RESULTS / "bm25_fields_idf_check.json")["dev_selected"]["positive_bm25f"]
    field_index = postings(normal + field_weight * length_norm(question_counts, field_b),
                           document_terms + question_counts, positive_idf=True)
    bm25f = (q[test] @ field_index).toarray()
    report = {
        "documents": len(docs), "queries": len(queries), "relevant_pairs": int(relevance.sum()),
        "seed": 419, "train_queries": len(train), "test_queries": len(test),
        "test_query_ids": (test + 1).tolist(), "cutoff": 10,
        "protocol": "Binary grades 1–4. Train qrels only for reference questions. "
                    "A document is excluded from its own TF-IDF neighbors. Ties use ascending document ID.",
        "full_bm25_positive": ranked_metrics(relevance, plain),
        "held_out": {
            "bm25_positive": ranked_metrics(relevance[test], plain[test]),
            "bm25_tfidf_fusion": ranked_metrics(relevance[test], fusion),
            "bm25f_positive_idf": ranked_metrics(relevance[test], bm25f),
        },
    }
    write_json(RESULTS / "cranfield_results.json", report)
    write_json(RESULTS / "cranfield_test_per_query.json", {
        "test_query_ids": (test + 1).tolist(),
        "per_query": {
            "bm25_positive": per_query_ranked(relevance[test], plain[test]),
            "bm25_tfidf_fusion": per_query_ranked(relevance[test], fusion),
            "bm25f_positive_idf": per_query_ranked(relevance[test], bm25f),
        },
    })
    print(report["full_bm25_positive"])
    for name, values in report["held_out"].items():
        print(name, values)


if __name__ == "__main__":
    main()
