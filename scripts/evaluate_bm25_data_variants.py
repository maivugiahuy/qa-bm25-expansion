"""Compare index preprocessing variants on ViHealthQA validation."""
import re
import unicodedata
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from scripts.evaluate_bm25_test import B, K1, read_split, segment


ALIASES = [
    (r"\b(?:vắc[\s-]*xin|vắc[\s-]*cin|vac[\s-]*xin|vaccin(?:e)?)\b", "med_vaccine"),
    (r"\bcovid[\s-]*19\b", "med_covid19"),
    (r"\b(?:ivf|thụ tinh (?:trong )?ống nghiệm)\b", "med_ivf"),
    (r"\b(?:iui|bơm tinh trùng vào buồng tử cung)\b", "med_iui"),
]


def measure(label, rows, n, gold):
    vocab = CountVectorizer(analyzer=lambda row: row)
    docs = vocab.fit_transform(rows[:n]).astype(float)
    queries = vocab.transform(rows[n:])
    lengths = np.asarray(docs.sum(axis=1)).ravel()
    norm = K1 * (1-B + B*lengths/lengths.mean())
    df = np.bincount(docs.indices, minlength=docs.shape[1])
    weights = docs.tocoo()
    weights.data = (np.log((n-df+.5)/(df+.5))[weights.col] * (K1+1)
                    * weights.data / (weights.data + norm[weights.row]))
    scores = (queries @ weights.tocsr().T).toarray()
    ranks = (np.argsort(-scores, kind="stable", axis=1) == gold[:, None]).argmax(axis=1)+1
    print(label, (ranks==1).sum(), (ranks<=10).sum(), np.mean(1/ranks), flush=True)


def main():
    train, val = read_split("train"), read_split("val")
    answers = list(dict.fromkeys(r["answer"].strip() for r in val))
    lookup = {s:i for i,s in enumerate(answers)}
    gold = np.array([lookup[r["answer"].strip()] for r in val])
    texts = answers + [r["question"] for r in val]
    all_terms = segment([r["answer"] for r in train] + texts)
    df = Counter(t for row in all_terms[:len(train)] for t in set(row))
    base = [[t for t in row if df[t] < len(train)/2] for row in all_terms[len(train):]]
    aliases, syllables = [], []
    for raw, row in zip(texts, base):
        raw = unicodedata.normalize("NFC", raw).lower()
        aliases.append([tag for pattern, tag in ALIASES for _ in re.finditer(pattern, raw)])
        syllables.append([part for term in row if "_" in term for part in term.split("_") if part])
    for label, extra in [("baseline", [[] for _ in base]), ("aliases",aliases),
                         ("syllables",syllables), ("both",[a+s for a,s in zip(aliases,syllables)])]:
        measure(label,[r+e for r,e in zip(base,extra)],len(answers),gold)


if __name__ == "__main__":
    main()
