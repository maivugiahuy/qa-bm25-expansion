"""ViHealthQA field weighting and offline expansion experiments. Run from the project root."""
import argparse
import json
import time
from collections import defaultdict
from itertools import chain

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from scripts.evaluate_bm25_expansion import canonical
from scripts.evaluate_bm25_experiments import Features, feature_terms, load_corpus
from scripts.evaluate_bm25_test import RESULTS, ROOT, read_split, segment
from scripts.retrieval_metrics import single_gold_metrics


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)


def terms(corpus, stop):
    return [feature_terms(s, w, stop, Features(aliases=True))
            for s, w in zip(corpus.texts, corpus.words, strict=True)]


def length_norm(matrix, b):
    lengths = np.asarray(matrix.sum(axis=1)).ravel()
    scale = 1 - b + b * lengths / max(lengths.mean(), 1e-12)
    return matrix.multiply((1 / np.maximum(scale, 1e-12))[:, None]).tocsr()


def postings(normalized_tf, counts, delta=0, positive_idf=False):
    presence = counts.tocsr().copy()
    presence.eliminate_zeros()
    n = presence.shape[0]
    df = np.bincount(presence.indices, minlength=presence.shape[1])
    odds = (n - df + .5) / (df + .5)
    idf = np.log1p(odds) if positive_idf else np.log(odds)
    w = normalized_tf.tocoo(copy=True)
    w.data = (1.9 * w.data / (.9 + w.data) + delta) * idf[w.col]
    return w.T.tocsr()


def token_batches(words, tokenizer, model):
    import torch

    order = sorted(range(len(words)), key=lambda i: len(words[i]))
    for start in range(0, len(order), 8):
        ids = order[start:start+8]
        inputs = tokenizer([words[i] for i in ids], is_split_into_words=True,
                           padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**inputs.to("cuda")).last_hidden_state
        for j, i in enumerate(ids):
            mapping = inputs.word_ids(j)
            positions = [p for p, word in enumerate(mapping) if word is not None
                         and (p == 0 or mapping[p-1] != word)]
            yield i, [mapping[p] for p in positions], hidden[j, positions].float()


def train_term_head(corpus, tokenizer, model):
    import torch

    # Predict occurrence in the paired Train question from contextual first-subtoken vectors.
    width = model.config.hidden_size
    gram = torch.zeros((width, width), device="cuda")
    rhs = torch.zeros(width, device="cuda")
    for i, positions, features in token_batches(corpus.words[:corpus.size], tokenizer, model):
        query = set(corpus.words[corpus.size+i])
        labels = torch.tensor([float(corpus.words[i][p] in query) for p in positions], device="cuda")
        gram.addmm_(features.T, features)
        rhs.addmv_(features.T, labels)
    gram.diagonal().add_(10)
    return torch.linalg.solve(gram, rhs)


def scale_scores(x):
    return x / np.maximum(x.max(axis=-1, keepdims=True), 1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idf-check", action="store_true")
    idf_check = parser.parse_args().idf_check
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
    if not idf_check:
        import torch
        from transformers import AutoModel, AutoTokenizer
        from temp.evaluate_bgem3_dense_test import encode
        from temp.evaluate_bm25_paper_methods import generated_groups

        path = ROOT / "temp/models/bge-m3"
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModel.from_pretrained(path, dtype=torch.float16, attn_implementation="sdpa",
                                          add_pooling_layer=False).to("cuda").eval()
        head = train_term_head(train, tokenizer, model)
        print("Contextual term regression fitted on Train", flush=True)
    report = {}
    selected = {}
    for split in ("val", "test"):
        corpus = load_corpus(split)
        n = corpus.size
        docs, raw_queries = corpus.texts[:n], corpus.texts[n:]
        all_terms = terms(corpus, stop)
        dt, qt = all_terms[:n], all_terms[n:]
        generated = []
        if not idf_check:
            groups = generated_groups(docs, read(f"temp/data/ViHealthQA/doc2query/{split}.json"))
            flat = list(chain.from_iterable(groups))
            generated = [feature_terms(s, words, stop, Features(aliases=True))
                         for s, words in zip(flat, segment(flat), strict=True)]
        vocab = CountVectorizer(analyzer=lambda x: x)
        vocab.fit(chain(dt, train_qterms, generated))
        d, q = vocab.transform(dt), vocab.transform(qt)
        sizes = np.asarray(d.sum(axis=1)).ravel()
        lo, hi = np.quantile(sizes, [1/3, 2/3])
        bins = [sizes <= lo, (sizes > lo) & (sizes <= hi), sizes > hi]
        results = []
        examples = {}
        trace = {}
        example_row = next((i for i, row in enumerate(read_split(split)) if row["id"] == "437"), None)
        norm = length_norm(d, 1)
        base = postings(norm, d)
        sample = np.random.default_rng(419).choice(n, 120, replace=False)

        def wanted(name, param):
            return split == "val" or param == selected[name]

        def measure(name, param, weights, extra=None, retained=None):
            scores = (q @ weights).toarray()
            if extra is not None:
                lexical = scale_scores(scores)
                reference = scale_scores((qv.transform(raw_queries) @ extra).toarray())
                scores = .65 * lexical + .35 * reference
                if idf_check and split == "test" and example_row is not None:
                    trace["fusion"] = {
                        "bm25_normalized": float(lexical[example_row, example_row]),
                        "tfidf_normalized": float(reference[example_row, example_row]),
                        "total": float(scores[example_row, example_row]),
                    }
            order = np.argsort(-scores, axis=1, kind="stable")
            ranks = (order == np.arange(n)[:, None]).argmax(axis=1) + 1
            row = dict(method=name, param=param, map=float(np.mean(1/ranks)),
                       hit1=float(np.mean(ranks==1)), hit10=float(np.mean(ranks<=10)),
                       length_map=[float(np.mean(1/ranks[b])) for b in bins])
            row.update(single_gold_metrics(ranks, (scores > 0).sum(axis=1)))
            if idf_check and split == "test" and name in ("positive_baseline", "positive_bm25f", "train_fusion"):
                examples[name] = (ranks, order[:, 0])
                if name == "positive_bm25f" and example_row is not None:
                    trace["bm25f_total"] = float(scores[example_row, example_row])
                    trace["term_postings"] = {}
                    for token in dict.fromkeys(qt[example_row]):
                        column = vocab.vocabulary_.get(token)
                        entries = weights.getrow(column) if column is not None else None
                        if entries is not None and entries.nnz:
                            trace["term_postings"][token] = {
                                "df": entries.nnz,
                                "gold_score": float(entries[0, example_row]),
                                "examples": list(zip(entries.indices[:3].tolist(), entries.data[:3].tolist())),
                            }
            if retained is not None:
                row["retained"] = retained
            if split == "test":
                times = []
                for i in sample:
                    start = time.perf_counter()
                    s = (vocab.transform([qt[i]]) @ weights).toarray()
                    if extra is not None:
                        s = .65 * scale_scores(s) + .35 * scale_scores((qv.transform([raw_queries[i]]) @ extra).toarray())
                    np.argsort(-s[0], kind="stable")[:10]
                    times.append(1000*(time.perf_counter()-start))
                row["pretokenized_p50_p95_ms"] = np.percentile(times[20:], [50,95]).tolist()
            results.append(row)

        measure("baseline", None, base)
        for delta in (.1, .25, .5, 1):
            if wanted("bm25plus", delta):
                measure("bm25plus", delta, postings(norm, d, delta))
        sim = (av.transform([canonical(s) for s in docs]) @ avec.T).toarray()
        for i, doc in enumerate(docs):
            sim[i, duplicates[canonical(doc)]] = 0
        neighbors = np.argsort(-sim, axis=1, kind="stable")[:, :30].copy()
        vals = np.take_along_axis(sim, neighbors, axis=1).ravel()
        del sim
        mapping = csr_matrix((vals, (np.repeat(np.arange(n),30), neighbors.ravel())), shape=(n, train.size))
        measure("train_fusion", None, base, normalize(mapping @ qvec).T.tocsr())
        mapping.data = (mapping.data > 0).astype(float)
        field = (mapping @ vocab.transform(train_qterms)).tocsr()
        combined = d + field
        measure("train_concat", None, postings(length_norm(combined, 1), combined))
        for weight in (.01,.03,.1,.3,1):
            for b in (0,.5,1):
                param = [weight,b]
                if wanted("train_bm25f", param):
                    measure("train_bm25f", param, postings(norm + weight*length_norm(field,b), combined))

        if idf_check:
            measure("positive_baseline", None, postings(norm,d,positive_idf=True))
            measure("positive_concat", None, postings(length_norm(combined,1),combined,positive_idf=True))
            for weight in (.01,.03,.1,.3,1):
                for b in (0,.5,1):
                    if wanted("positive_bm25f",[weight,b]):
                        measure("positive_bm25f",[weight,b],postings(
                            norm + weight*length_norm(field,b),combined,positive_idf=True))
            if split == "val":
                for row in sorted(results,key=lambda r:r["map"]):
                    selected[row["method"]] = row["param"]
            report[split] = dict(rows=n,runs=results)
            report["dev_selected"] = selected
            write_json(RESULTS / "bm25_fields_idf_check.json", report)
            if split == "test" and example_row is not None:
                raw_rows = read_split(split)
                old, _ = examples["positive_baseline"]
                new, _ = examples["positive_bm25f"]
                better = np.flatnonzero((old > 1) & (new == 1))
                worse = np.flatnonzero((old == 1) & (new > 1))
                best_cases = sorted(better, key=lambda i: (-old[i], i))[:8]
                worst_cases = sorted(worse, key=lambda i: (-new[i], i))[:8]
                trace["segmented"] = corpus.words[n + example_row]
                trace["terms"] = qt[example_row]
                for item in trace["term_postings"].values():
                    item["examples"] = [[raw_rows[i]["id"], score] for i, score in item["examples"]]
                rows = []
                for i in dict.fromkeys([example_row, *best_cases, *worst_cases]):
                    rows.append({
                        "id": raw_rows[i]["id"], "question": raw_queries[i],
                        "answer_excerpt": docs[i][:230],
                        "train_references": [{"question": tq[j], "answer_excerpt": ta[j][:230]}
                                             for j in neighbors[i, :2]],
                        "rank": {name: int(ranks[i]) for name, (ranks, _) in examples.items()},
                        "bm25f_top1_id": raw_rows[examples["positive_bm25f"][1][i]]["id"],
                        "bm25f_top1_excerpt": docs[examples["positive_bm25f"][1][i]][:230],
                    })
                archive = ROOT / "temp"
                archive.mkdir(exist_ok=True)
                write_json(archive / "vihealthqa_examples.json", {"trace_437": trace, "examples": rows})
            continue
        gv = encode(flat, tokenizer, model)
        dv = encode(docs, tokenizer, model)
        owners = np.repeat(np.arange(n), [len(g) for g in groups])
        relevance = np.einsum("ij,ij->i", gv, dv[owners])
        gcounts = vocab.transform(generated)
        for threshold in (-1,.35,.45,.55,.65,.75):
            name = "doc2query" if threshold == -1 else "doc2query_filter"
            if wanted(name, threshold):
                kept = np.flatnonzero(relevance >= threshold)
                assignment = csr_matrix((np.ones(len(kept)), (owners[kept], kept)), shape=(n,len(flat)))
                counts = d + assignment @ gcounts
                measure(name, threshold, postings(length_norm(counts,1), counts), retained=len(kept))

        # Blend ordinary TF with predicted term importance, preserving the original length normalization.
        important = d.astype(float).tolil()
        for i, positions, features in token_batches(corpus.words[:n], tokenizer, model):
            predicted = (features @ head).clamp(0,1).cpu().numpy()
            for p, value in zip(positions,predicted):
                word = corpus.words[i][p]
                if word not in stop:
                    important[i,vocab.vocabulary_[word]] += 4*float(value)-1
        important = important.tocsr()
        important.data = np.maximum(important.data,0)
        for mix in (.25,.5,.75,1):
            if wanted("context_tf",mix):
                tf = (1-mix)*d + mix*important
                adjusted = tf.multiply((sizes.mean()/np.maximum(sizes,1))[:,None])
                measure("context_tf",mix,postings(adjusted,d))
        if split == "val":
            for row in sorted(results,key=lambda r:r["map"]):
                selected[row["method"]] = row["param"]
        report[split] = dict(rows=n, length_cutoffs=[lo,hi], runs=results)
        report["dev_selected"] = selected
        write_json(ROOT/"temp/bm25_fields_results.json",report)
        for row in results:
            if row["param"] == selected[row["method"]]:
                print(split,row,flush=True)


if __name__ == "__main__":
    main()
