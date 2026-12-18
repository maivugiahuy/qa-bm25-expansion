"""Paired significance tests for the main comparisons on ViHealthQA, Medical QA and Cranfield.

Run after evaluate_medical_qa_expansion and evaluate_cranfield, which save per-query results.
ViHealthQA Test ranks are rebuilt here and checked against results/bm25_fields_idf_check.json.
"""
import argparse
from collections import defaultdict
from itertools import chain

import numpy as np
from scipy import stats
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from scripts.evaluate_bm25_expansion import canonical
from scripts.evaluate_bm25_experiments import load_corpus
from scripts.evaluate_bm25_fields import length_norm, postings, read, scale_scores, terms, write_json
from scripts.evaluate_bm25_test import RESULTS


SEED = 419
PERMUTATIONS = 100_000
BOOTSTRAPS = 10_000
VIHEALTHQA_RANKS = RESULTS / "vihealthqa_test_ranks.json"
# Each pair is (better candidate, reference).
SINGLE_GOLD_PAIRS = [
    ("bm25f_positive_idf", "bm25_tfidf_fusion"),
    ("bm25f_positive_idf", "bm25_positive_idf"),
    ("bm25f_positive_idf", "bm25_classic_idf"),
    ("bm25_tfidf_fusion", "bm25_positive_idf"),
    ("bm25_tfidf_fusion", "bm25_classic_idf"),
    ("bm25_positive_idf", "bm25_classic_idf"),
]
CRANFIELD_PAIRS = [
    ("bm25_tfidf_fusion", "bm25_positive"),
    ("bm25f_positive_idf", "bm25_positive"),
    ("bm25_tfidf_fusion", "bm25f_positive_idf"),
]


def ranks_from_scores(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    return (order == np.arange(len(order))[:, None]).argmax(axis=1) + 1


def vihealthqa_ranks():
    """Rebuild the Test runs of evaluate_bm25_fields --idf-check without the Dev grid."""
    stop = set(read(RESULTS / "bm25_experiment_results.json")["train_stopwords"])
    train = load_corpus("train")
    ta = [canonical(t) for t in train.texts[:train.size]]
    tq = train.texts[train.size:]
    av = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    qv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    avec, qvec = av.fit_transform(ta), qv.fit_transform(tq)
    duplicates = defaultdict(list)
    for i, doc in enumerate(ta):
        duplicates[doc].append(i)
    train_qterms = terms(train, stop)[train.size:]

    corpus = load_corpus("test")
    n = corpus.size
    docs, raw_queries = corpus.texts[:n], corpus.texts[n:]
    all_terms = terms(corpus, stop)
    dt, qt = all_terms[:n], all_terms[n:]
    vocab = CountVectorizer(analyzer=lambda x: x)
    vocab.fit(chain(dt, train_qterms))
    d, q = vocab.transform(dt), vocab.transform(qt)
    norm = length_norm(d, 1)
    base = postings(norm, d)

    sim = (av.transform([canonical(s) for s in docs]) @ avec.T).toarray()
    for i, doc in enumerate(docs):
        sim[i, duplicates[canonical(doc)]] = 0
    neighbors = np.argsort(-sim, axis=1, kind="stable")[:, :30].copy()
    values = np.take_along_axis(sim, neighbors, axis=1).ravel()
    mapping = csr_matrix((values, (np.repeat(np.arange(n), 30), neighbors.ravel())), shape=(n, train.size))
    reference = normalize(mapping @ qvec).T.tocsr()
    fused = (.65 * scale_scores((q @ base).toarray())
             + .35 * scale_scores((qv.transform(raw_queries) @ reference).toarray()))
    mapping.data = (mapping.data > 0).astype(float)
    field = (mapping @ vocab.transform(train_qterms)).tocsr()
    weight, field_b = read(RESULTS / "bm25_fields_idf_check.json")["dev_selected"]["positive_bm25f"]
    bm25f = postings(norm + weight * length_norm(field, field_b), d + field, positive_idf=True)

    ranks = {
        "bm25_classic_idf": ranks_from_scores((q @ base).toarray()),
        "bm25_positive_idf": ranks_from_scores((q @ postings(norm, d, positive_idf=True)).toarray()),
        "bm25_tfidf_fusion": ranks_from_scores(fused),
        "bm25f_positive_idf": ranks_from_scores((q @ bm25f).toarray()),
    }
    stored = {row["method"]: row["map"] for row in read(RESULTS / "bm25_fields_idf_check.json")["test"]["runs"]}
    names = {"bm25_classic_idf": "baseline", "bm25_positive_idf": "positive_baseline",
             "bm25_tfidf_fusion": "train_fusion", "bm25f_positive_idf": "positive_bm25f"}
    for name, stored_name in names.items():
        assert abs(np.mean(1 / ranks[name]) - stored[stored_name]) < 1e-12, name
    return {name: value.tolist() for name, value in ranks.items()}


def randomization_test(diff, rng):
    """Two-sided paired sign-flip test on the mean difference (Smucker et al., 2007)."""
    observed = abs(diff.mean())
    extreme = 0
    for start in range(0, PERMUTATIONS, 2_000):
        size = min(2_000, PERMUTATIONS - start)
        signs = rng.integers(0, 2, size=(size, len(diff)), dtype=np.int8) * 2 - 1
        extreme += int((np.abs(signs @ diff) / len(diff) >= observed - 1e-15).sum())
    return (extreme + 1) / (PERMUTATIONS + 1)


def bootstrap_ci(diff, rng):
    means = np.empty(BOOTSTRAPS)
    for start in range(0, BOOTSTRAPS, 1_000):
        size = min(1_000, BOOTSTRAPS - start)
        means[start:start+size] = diff[rng.integers(0, len(diff), size=(size, len(diff)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def mcnemar(a, b):
    """Exact McNemar test on a binary success measure such as Hit@10."""
    wins, losses = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(wins, wins + losses, .5).pvalue if wins + losses else 1.0
    return {"wins": wins, "losses": losses, "p": float(p)}


def compare(a, b, rng):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return {
        "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "diff": float(diff.mean()),
        "ci95": bootstrap_ci(diff, rng),
        "randomization_p": randomization_test(diff, rng),
        "t_test_p": float(stats.ttest_rel(a, b).pvalue),
        "better": int((diff > 0).sum()), "worse": int((diff < 0).sum()), "tied": int((diff == 0).sum()),
    }


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["randomization_p"])
    running = 0.0
    for position, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - position) * rows[i]["randomization_p"]))
        rows[i]["holm_p"] = running


def single_gold_report(dataset, ranks, rng):
    rows = []
    for a, b in SINGLE_GOLD_PAIRS:
        ra, rb = np.asarray(ranks[a]), np.asarray(ranks[b])
        row = {"dataset": dataset, "a": a, "b": b, "metric": "MAP", **compare(1 / ra, 1 / rb, rng)}
        row["hit1_mcnemar"] = mcnemar(ra == 1, rb == 1)
        row["hit10_mcnemar"] = mcnemar(ra <= 10, rb <= 10)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Recompute the ViHealthQA Test ranks.")
    args = parser.parse_args()
    if args.rebuild or not VIHEALTHQA_RANKS.exists():
        write_json(VIHEALTHQA_RANKS, {"split": "test", "ranks": vihealthqa_ranks()})
    rng = np.random.default_rng(SEED)
    rows = single_gold_report("ViHealthQA", read(VIHEALTHQA_RANKS)["ranks"], rng)
    rows += single_gold_report("Medical QA", read(RESULTS / "medical_qa_test_ranks.json")["ranks"], rng)
    cranfield = read(RESULTS / "cranfield_test_per_query.json")["per_query"]
    for a, b in CRANFIELD_PAIRS:
        for metric, key in (("MAP", "ap"), ("P@10", "p_at_10")):
            rows.append({"dataset": "Cranfield", "a": a, "b": b, "metric": metric,
                         **compare(cranfield[a][key], cranfield[b][key], rng)})
    holm(rows)
    write_json(RESULTS / "significance_tests.json", {
        "protocol": f"Paired two-sided randomization (sign-flip) test, {PERMUTATIONS} permutations; "
                    f"paired t-test; percentile bootstrap 95% CI of the mean difference, {BOOTSTRAPS} resamples; "
                    "exact McNemar test for Hit@1 and Hit@10; Holm correction over all rows. "
                    "Per-query values: reciprocal rank (single gold) or average precision (Cranfield).",
        "seed": SEED,
        "comparisons": rows,
    })
    print(f"{'Dataset':<11} {'A':<19} {'B':<19} {'Metric':<5} {'diff':>7} {'95% CI':>17} "
          f"{'p_rand':>8} {'p_holm':>8} {'p_t':>8}")
    for row in rows:
        low, high = row["ci95"]
        print(f"{row['dataset']:<11} {row['a']:<19} {row['b']:<19} {row['metric']:<5} "
              f"{100*row['diff']:+7.2f} [{100*low:+6.2f},{100*high:+6.2f}] "
              f"{row['randomization_p']:8.4f} {row['holm_p']:8.4f} {row['t_test_p']:8.4f}")


if __name__ == "__main__":
    main()
