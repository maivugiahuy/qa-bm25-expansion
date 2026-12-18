"""Macro-averaged binary retrieval metrics."""

import numpy as np


def macro_at_counts(hits, returned, relevant):
    hits, returned, relevant = np.broadcast_arrays(hits, returned, relevant)
    return {
        "precision": float(np.mean(hits / np.maximum(returned, 1))),
        "recall": float(np.mean(hits / np.maximum(relevant, 1))),
        "f1": float(np.mean(2 * hits / np.maximum(returned + relevant, 1))),
    }


def single_gold_metrics(ranks, positive_counts, cutoff=10):
    ranks = np.asarray(ranks)
    hits = ranks <= cutoff
    return {
        "map": float(np.mean(1 / ranks)),
        "map_at_10": float(np.mean(hits / ranks)),
        "top10": macro_at_counts(hits, cutoff, 1),
        "all_positive": macro_at_counts(ranks <= positive_counts, positive_counts, 1),
    }


def ranked_found(relevance, scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    found = np.take_along_axis(relevance, order, axis=1)
    precision_by_rank = np.cumsum(found, axis=1) / np.arange(1, found.shape[1] + 1)
    return found, precision_by_rank * found


def per_query_ranked(relevance, scores, cutoff=10):
    found, ap_terms = ranked_found(relevance, scores)
    counts = np.maximum(relevance.sum(axis=1), 1)
    return {"ap": (ap_terms.sum(axis=1) / counts).tolist(),
            "p_at_10": (found[:, :cutoff].sum(axis=1) / cutoff).tolist()}


def ranked_metrics(relevance, scores, cutoff=10):
    found, ap_terms = ranked_found(relevance, scores)
    counts = relevance.sum(axis=1)
    positive = (scores > 0).sum(axis=1)
    return {
        "map": float(np.mean(ap_terms.sum(axis=1) / np.maximum(counts, 1))),
        "map_at_10": float(np.mean(ap_terms[:, :cutoff].sum(axis=1) / np.maximum(counts, 1))),
        "top10": macro_at_counts(found[:, :cutoff].sum(axis=1), cutoff, counts),
        "all_positive": macro_at_counts((relevance & (scores > 0)).sum(axis=1), positive, counts),
    }
