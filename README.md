# Vietnamese Medical Answer Retrieval with BM25 and Reference Questions

**English** · [Tiếng Việt](README-vi.md)

This project evaluates whether questions from existing training pairs improve retrieval of Vietnamese medical answers. For each passage in the index, it uses TF-IDF cosine similarity to find up to 30 similar training answers and attaches their paired questions as reference questions. Search results return the original answer passages.

## Ranking methods

| Method | How it scores a passage |
| --- | --- |
| **BM25 + TF-IDF score fusion** | Scores the original passage with BM25 and the reference questions with TF-IDF cosine similarity. Each score is divided by its per-query maximum, then combined at **65% BM25 and 35% TF-IDF**. Each reference question is weighted by its source answer’s similarity to the indexed passage. |
| **BM25F + reference questions** | Uses separate fields for the original passage and the reference questions. It normalizes term frequency by field length and combines the two fields with weights of **1.0** and **0.1**. It uses positive IDF. |

## Datasets and evaluation

- **ViHealthQA** contains 7,009 training pairs, 993 development pairs, and 2,013 test pairs. Hyperparameters were selected on the development split. [Dataset](https://huggingface.co/datasets/tarudesu/ViHealthQA)
- **Medical Vietnamese QA** was split into 6,797 training and 6,797 test pairs using seed 419. Rows with identical normalized questions or answers were kept on the same side. The ViHealthQA hyperparameters were reused. [Dataset](https://huggingface.co/datasets/Dqdung205/medical-vietnamese-qa)

Each test query ranks all answer rows in its own test split. Evaluation uses one labeled answer row per query and retains duplicate answer rows. Hit@1 and Hit@10 measure how often the labeled row is found within the first 1 or 10 results. MAP rewards higher placement of that row.

## Results

| Test set | Method | Hit@1 | Hit@10 | MAP |
| --- | --- | ---: | ---: | ---: |
| ViHealthQA | BM25 baseline | 46.50% | 72.08% | 55.70% |
| ViHealthQA | BM25 with positive IDF, original passage only | 47.44% | 72.23% | 56.39% |
| ViHealthQA | BM25 + TF-IDF score fusion | 49.33% | 76.25% | 58.81% |
| ViHealthQA | **BM25F + reference questions** | **49.78%** | **76.70%** | **59.18%** |
| Medical Vietnamese QA | BM25 + TF-IDF score fusion | 39.78% | 68.06% | 49.43% |
| Medical Vietnamese QA | **BM25F + reference questions** | **45.01%** | **74.62%** | **55.30%** |

BM25F improved MAP over score fusion by **0.37 percentage points** on ViHealthQA and **5.88 percentage points** on Medical Vietnamese QA in these runs. [ViHealthQA baseline](results/bm25_experiment_results.json) · [Score fusion](results/bm25_expansion_results.json) · [BM25F](results/bm25_fields_idf_check.json) · [Medical Vietnamese QA results](results/results_50.json)

On the **113 held-out Cranfield queries**, original-text BM25 with positive IDF reached **28.99% MAP**, score fusion reached **30.99%**, and BM25F reached **22.98%**. The output files also report MAP@10, precision, recall, and F1. [Cranfield results](results/cranfield_results.json)

On an Intel Core i7-1195G7 CPU, building the BM25F index for 2,013 passages took **8.15 seconds** in one run. A separate 100-query run measured **0.90 ms p50** and **2.48 ms p95**, including word segmentation, scoring, and top-10 selection.

## Reproduce the experiments

Use **Python 3.11** and **Java 17**. Both retrieval configurations run on CPU. Prepare these local assets after cloning.

- Place the VnCoreNLP 1.2 JAR and its tokenizer model directory under `models/VnCoreNLP/`.
- Place `train.csv`, `val.csv`, and `test.csv` under `data/ViHealthQA/`. [Download ViHealthQA](https://huggingface.co/datasets/tarudesu/ViHealthQA)
- Place `medical-vietnamese-Q&A.jsonl` under `data/medical-vietnamese-qa/`. The evaluation script will create the 50/50 split. [Download Medical Vietnamese QA](https://huggingface.co/datasets/Dqdung205/medical-vietnamese-qa)
- Extract `cran.all.1400`, `cran.qry`, and `cranqrel` into `data/Cranfield/`. [Download Cranfield](https://ir.dcs.gla.ac.uk/resources/test_collections/cran/)

Run these commands from the repository root.

```powershell
python -m pip install -r requirements.txt
python -m scripts.evaluate_bm25_experiments
python -m scripts.evaluate_bm25_expansion
python -m scripts.evaluate_bm25_fields --idf-check
python -m scripts.evaluate_medical_qa_expansion
python -m scripts.evaluate_cranfield
python -m scripts.benchmark_bm25f_latency --split test
python -m scripts.significance_tests
```

## Source files

| File | Role |
| --- | --- |
| [evaluate_bm25_test.py](scripts/evaluate_bm25_test.py) | Reads ViHealthQA, normalizes text, and segments Vietnamese words with VnCoreNLP. Running it directly as a module evaluates the baseline BM25 on the test split. |
| [evaluate_bm25_data_variants.py](scripts/evaluate_bm25_data_variants.py) | Compares preprocessing options on the development split and defines the shared rules for matching alternate spellings such as “vắc xin” and “vaccine”. |
| [evaluate_bm25_experiments.py](scripts/evaluate_bm25_experiments.py) | Builds the BM25 index, selects hyperparameters and preprocessing on the development split, and evaluates the selected configuration on the test split. |
| [evaluate_bm25_expansion.py](scripts/evaluate_bm25_expansion.py) | Implements **BM25 + TF-IDF score fusion**. It retrieves similar training answers, uses their questions to build reference vectors, and combines the normalized BM25 and cosine scores at 65% and 35%. |
| [evaluate_bm25_fields.py](scripts/evaluate_bm25_fields.py) | Implements **BM25F with reference questions**. With `--idf-check`, it evaluates positive IDF and the controls on ViHealthQA. |
| [evaluate_medical_qa_expansion.py](scripts/evaluate_medical_qa_expansion.py) | Creates the 50/50 split of Medical Vietnamese QA and evaluates both methods with the settings selected on ViHealthQA. |
| [benchmark_bm25f_latency.py](scripts/benchmark_bm25f_latency.py) | Measures index build time and end-to-end query latency, including word segmentation, scoring, and top-10 selection. |
| [evaluate_cranfield.py](scripts/evaluate_cranfield.py) | Evaluates the BM25 control on all 225 queries and compares the two expansion methods on 113 held-out queries. |
| [retrieval_metrics.py](scripts/retrieval_metrics.py) | Computes MAP, MAP@10, precision, recall, and F1 for data with one or more relevant answers per query. |
| [significance_tests.py](scripts/significance_tests.py) | Paired significance tests (randomization test, t-test, bootstrap CI, McNemar) for the main comparisons on all three datasets. |

Both methods use TF-IDF to find similar training answers during indexing. At query time, score fusion also computes cosine similarity with the reference questions, while BM25F scores the original passage and the reference questions as weighted fields.

## References

- Robertson, Zaragoza, and Taylor (2004). [Simple BM25 Extension to Multiple Weighted Fields](https://doi.org/10.1145/1031171.1031181)
- Nogueira et al. (2019). [Document Expansion by Query Prediction](https://arxiv.org/abs/1904.08375)
- Sakata et al. (2019). [FAQ Retrieval using Query-Question Similarity and BERT-Based Query-Answer Relevance](https://arxiv.org/abs/1905.02851)
- Apache Lucene. [BM25Similarity IDF formula](https://lucene.apache.org/core/9_12_3/core/org/apache/lucene/search/similarities/BM25Similarity.html)
