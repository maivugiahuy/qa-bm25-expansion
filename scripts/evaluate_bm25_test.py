"""Evaluate Eq. (2) of SPBERTQA on every ViHealthQA test row using Java 17+."""

import csv
import math
import re
import subprocess
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SEGMENTER = ROOT / "models" / "VnCoreNLP"
K1, B = 1.5, 0.75

QUERY_SEGMENTER_JAVA = """
import java.io.*;
import vn.pipeline.*;
class QuerySeg {
    public static void main(String[] args) throws Exception {
        var pipeline = new VnCoreNLP(new String[]{"wseg"});
        var input = new BufferedReader(new InputStreamReader(System.in, "UTF-8"));
        for (String line; (line = input.readLine()) != null;) {
            var ann = new Annotation(line);
            pipeline.annotate(ann);
            var output = new StringBuilder("TOK ");
            for (var word : ann.getWords()) output.append(word.getForm()).append(' ');
            System.out.println(output);
            System.out.flush();
        }
    }
}
"""


def read_split(name):
    with (ROOT / "data" / "ViHealthQA" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def segment(texts):
    # One annotation per CSV field so that sentence splitting preserves row IDs.
    java_source = """
import java.nio.file.*;
import java.io.*;
import vn.pipeline.*;

class SegmentRows {
    public static void main(String[] args) throws Exception {
        VnCoreNLP pipeline = new VnCoreNLP(new String[]{"wseg"});
        try (var reader = Files.newBufferedReader(Path.of(args[0]));
             var writer = Files.newBufferedWriter(Path.of(args[1]))) {
            for (String line; (line = reader.readLine()) != null;) {
                var a = new Annotation(line);
                pipeline.annotate(a);
                for (var word : a.getWords()) {
                    writer.write(word.getForm());
                    writer.write(' ');
                }
                writer.newLine();
            }
        }
    }
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        java, src, out = [folder / p for p in ("SegmentRows.java", "in.txt", "out.txt")]
        java.write_text(java_source, encoding="ascii")
        lines = [" ".join(unicodedata.normalize("NFC", t).lower().split()) for t in texts]
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run(["java", "-Xmx1g", "-cp", "VnCoreNLP-1.2.jar", str(java), str(src), str(out)],
                       cwd=SEGMENTER, check=True)
        result = [re.findall(r"\w+", line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(result) == len(texts)
    return result


def main():
    train, test = read_split("train"), read_split("test")
    n = len(test)
    assert n == 2013 and len({r["id"] for r in test}) == n
    fields = [r["answer"] for r in train + test] + [r["question"] for r in test]
    words = segment(fields)
    # Approximate the paper's unspecified TF-IDF stopword cutoff with low train IDF.
    train_df = Counter(t for row in words[:len(train)] for t in set(row))
    stop = {t for t, freq in train_df.items() if freq >= len(train) / 2}
    corpus = [[t for t in row if t not in stop] for row in words[len(train):]]
    counts = CountVectorizer(analyzer=lambda terms: terms)
    docs = counts.fit_transform(corpus[:n]).astype(float)
    queries = counts.transform(corpus[n:])
    lengths = np.asarray(docs.sum(axis=1)).ravel()
    length_norm = K1 * (1 - B + B * lengths / lengths.mean())
    df = np.bincount(docs.indices, minlength=docs.shape[1])
    idf = np.log((n - df + 0.5) / (df + 0.5))
    weights = docs.tocoo()
    tf = weights.data
    weights.data = idf[weights.col] * (K1 + 1) * tf / (tf + length_norm[weights.row])
    scores = (queries @ weights.tocsr().T).toarray()
    # Independently check several direct formula scores against the sparse calculation.
    for i in (0, n//2, n-1):
        direct = 0.0
        doc = Counter(corpus[i])
        for t in corpus[n+i]:
            if t in doc:
                freq = doc[t]
                direct += idf[counts.vocabulary_[t]] * (K1+1)*freq/(freq + length_norm[i])
        assert math.isclose(direct, scores[i, i], abs_tol=1e-9)
    ranks = (np.argsort(-scores, axis=1, kind="stable") == np.arange(n)[:, None]).argmax(axis=1) + 1
    print(f"questions={n}, answer rows={len(lengths)}, terms={len(df)}, train stopwords={sorted(stop)}")
    for k in (1, 10):
        hits = (ranks <= k).sum()
        print(f"Hit@{k}: {hits}/{n} = {100*hits/n:.4f}%")
    print(f"MAP (one gold row per question): {100*np.mean(1/ranks):.4f}%")


if __name__ == "__main__":
    main()
