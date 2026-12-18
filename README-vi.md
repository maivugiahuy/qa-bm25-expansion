# Cải thiện tìm kiếm câu trả lời y tế tiếng Việt bằng BM25 và câu hỏi tham khảo

[English](README.md) · **Tiếng Việt**

Đồ án nghiên cứu cách dùng **câu hỏi có sẵn trong tập Train** để tìm đoạn trả lời y tế khi người dùng diễn đạt khác với nội dung đoạn gốc. Ví dụ, người dùng có thể hỏi bằng từ “chích ngừa” trong khi đoạn trả lời dùng “tiêm vắc xin”.

## Phương pháp

Khi xây chỉ mục, với mỗi đoạn trả lời cần tìm, hệ thống dùng **TF-IDF và cosine** để chọn tối đa **30 đoạn trả lời tương tự trong Train**. Các câu hỏi đi kèm trở thành câu hỏi tham khảo của đoạn đó. Khi truy vấn, người dùng nhận các **đoạn trả lời gốc** theo thứ hạng.

Đồ án so sánh hai cách dùng cùng nguồn câu hỏi tham khảo.

| Cấu hình | Cách tính điểm |
| --- | --- |
| **BM25 + điểm TF-IDF từ câu hỏi tham khảo** | Tính BM25 trên đoạn gốc và cosine TF-IDF trên nhóm câu hỏi tham khảo. Chuẩn hóa từng loại điểm theo điểm cao nhất của lượt truy vấn rồi cộng **65% BM25 + 35% cosine TF-IDF**. Vector tổng hợp của nhóm câu hỏi dùng độ tương đồng của các đoạn Train làm trọng số. |
| **BM25F + trường câu hỏi tham khảo, IDF dương** | Giữ đoạn gốc và câu hỏi tham khảo thành hai trường. Chuẩn hóa tần suất từ theo độ dài từng trường, rồi kết hợp với trọng số **1,0** và **0,1** trước khi tính điểm. Dùng IDF dương để từ phổ biến chỉ cộng ít điểm. |

## Dữ liệu và cách đánh giá

- **ViHealthQA** gồm 7.009 cặp Train, 993 cặp Dev và 2.013 cặp Test. Các tham số được chọn trên Dev. Mỗi câu Test được xếp hạng trên toàn bộ 2.013 đoạn trả lời Test. [Bộ ViHealthQA](https://huggingface.co/datasets/tarudesu/ViHealthQA)
- **Medical Vietnamese QA** gồm 13.594 cặp, chia đều thành 6.797 Train và 6.797 Test với seed 419. Các dòng có câu hỏi hoặc câu trả lời trùng sau chuẩn hóa nằm cùng phía. Thực nghiệm dùng nguyên tham số đã chọn trên ViHealthQA. [Bộ Medical Vietnamese QA](https://huggingface.co/datasets/Dqdung205/medical-vietnamese-qa)
- **Hit@1** và **Hit@10** là tỷ lệ tìm được đoạn chuẩn trong top 1 và top 10. **MAP** phản ánh thứ hạng của đoạn chuẩn. Phép chấm dùng một dòng đáp án chuẩn cho mỗi câu và giữ các dòng đáp án trùng nội dung trong kho.

## Kết quả

| Tập | Cấu hình | Hit@1 | Hit@10 | MAP |
| --- | --- | ---: | ---: | ---: |
| ViHealthQA Test | BM25 cơ sở | 46,50% | 72,08% | 55,70% |
| ViHealthQA Test | BM25 với IDF dương, chỉ dùng đoạn gốc | 47,44% | 72,23% | 56,39% |
| ViHealthQA Test | BM25 + điểm TF-IDF từ câu hỏi tham khảo | 49,33% | 76,25% | 58,81% |
| ViHealthQA Test | **BM25F + trường câu hỏi tham khảo, IDF dương** | **49,78%** | **76,70%** | **59,18%** |
| Medical Vietnamese QA Test | BM25 + điểm TF-IDF từ câu hỏi tham khảo | 39,78% | 68,06% | 49,43% |
| Medical Vietnamese QA Test | **BM25F + trường câu hỏi tham khảo, IDF dương** | **45,01%** | **74,62%** | **55,30%** |

BM25F cao hơn cách cộng điểm trên cả hai tập. Chênh lệch MAP là **0,37 điểm phần trăm** trên ViHealthQA và **5,88 điểm phần trăm** trên Medical Vietnamese QA. Các số liệu là kết quả của những phép chia đã nêu.

Trên **113 truy vấn Test Cranfield**, BM25 với IDF dương chỉ dùng tài liệu gốc đạt MAP **28,99%**, BM25 kết hợp TF-IDF đạt **30,99%**, và BM25F đạt **22,98%**. Các tệp kết quả lưu thêm MAP@10, Precision, Recall và F1. [Kết quả Cranfield](results/cranfield_results.json)

Trên ViHealthQA Test, BM25F xây chỉ mục trong RAM mất **8,15 giây** trên CPU i7-1195G7. Khi chỉ mục sẵn sàng, phép đo 100 câu hỏi thô cho **p50 0,90 ms** và **p95 2,48 ms**, gồm tách từ, tính điểm và lấy top 10. Thời gian xây chỉ mục và thời gian truy vấn được đo ở hai lần chạy.

## Chạy lại

Cần **Python 3.11**, **Java 17** và bộ tách từ tại `models/VnCoreNLP/`. Hai cấu hình trong đồ án chạy trên CPU.

Sau khi clone repo, chuẩn bị các tài nguyên cục bộ theo cấu trúc sau.

- Đặt `VnCoreNLP-1.2.jar` và thư mục mô hình tách từ `models/` của VnCoreNLP vào `models/VnCoreNLP/`.
- Đặt ba tệp `train.csv`, `val.csv` và `test.csv` vào `data/ViHealthQA/`. [Tải ViHealthQA](https://huggingface.co/datasets/tarudesu/ViHealthQA)
- Đặt `medical-vietnamese-Q&A.jsonl` vào `data/medical-vietnamese-qa/`. Script đánh giá sẽ tạo hai tệp chia Train và Test. [Tải Medical Vietnamese QA](https://huggingface.co/datasets/Dqdung205/medical-vietnamese-qa)
- Giải nén `cran.all.1400`, `cran.qry` và `cranqrel` vào `data/Cranfield/`. [Tải Cranfield](https://ir.dcs.gla.ac.uk/resources/test_collections/cran/)

Chạy các lệnh sau từ thư mục gốc.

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

Dữ liệu và kết quả chính có tại các đường dẫn sau.

| Tệp hoặc thư mục | Nội dung |
| --- | --- |
| [scripts](scripts/) | Các script đánh giá BM25, hai cấu hình mở rộng và đo tốc độ |
| [results/bm25_experiment_results.json](results/bm25_experiment_results.json) | Kết quả BM25 cơ sở và quá trình chọn cấu hình |
| [results/bm25_expansion_results.json](results/bm25_expansion_results.json) | Kết quả cộng điểm BM25 và TF-IDF trên ViHealthQA |
| [results/bm25_fields_idf_check.json](results/bm25_fields_idf_check.json) | Kết quả BM25F và các cấu hình đối chứng về IDF |
| [results/results_50.json](results/results_50.json) | Kết quả hai cấu hình trên Medical Vietnamese QA |

## Giải thích các tệp mã nguồn

| Tệp | Vai trò |
| --- | --- |
| [evaluate_bm25_test.py](scripts/evaluate_bm25_test.py) | Đọc ViHealthQA, chuẩn hóa văn bản và tách từ bằng VnCoreNLP. Chạy riêng tệp này dưới dạng module để đo BM25 cơ sở trên Test. |
| [evaluate_bm25_data_variants.py](scripts/evaluate_bm25_data_variants.py) | So sánh các cách tiền xử lý trên Dev và định nghĩa quy tắc nhận diện những cách viết như “vắc xin” và “vaccine” để các script khác dùng chung. |
| [evaluate_bm25_experiments.py](scripts/evaluate_bm25_experiments.py) | Xây chỉ mục BM25, chọn tham số và cách tiền xử lý trên Dev, rồi đánh giá cấu hình đã chọn trên Test. |
| [evaluate_bm25_expansion.py](scripts/evaluate_bm25_expansion.py) | Triển khai **BM25 + điểm TF-IDF**. Tìm các đoạn Train tương tự, dùng câu hỏi đi kèm để lập vector tham khảo, rồi kết hợp điểm BM25 và cosine đã chuẩn hóa theo tỷ lệ 65% và 35%. |
| [evaluate_bm25_fields.py](scripts/evaluate_bm25_fields.py) | Triển khai **BM25F với trường câu hỏi tham khảo**. Tham số `--idf-check` chạy cấu hình IDF dương và các đối chứng trên ViHealthQA. |
| [evaluate_medical_qa_expansion.py](scripts/evaluate_medical_qa_expansion.py) | Chia Medical Vietnamese QA thành 50% Train và 50% Test, rồi đánh giá hai phương pháp với cấu hình đã chọn trên ViHealthQA. |
| [benchmark_bm25f_latency.py](scripts/benchmark_bm25f_latency.py) | Đo thời gian xây chỉ mục và độ trễ từ câu hỏi thô tới top 10, gồm tách từ, tính điểm và chọn kết quả. |
| [evaluate_cranfield.py](scripts/evaluate_cranfield.py) | Đánh giá BM25 trên 225 truy vấn và so sánh hai cấu hình mở rộng trên 113 truy vấn Test. |
| [retrieval_metrics.py](scripts/retrieval_metrics.py) | Tính MAP, MAP@10, Precision, Recall và F1 cho dữ liệu một hoặc nhiều đáp án. |
| [significance_tests.py](scripts/significance_tests.py) | Kiểm định ý nghĩa thống kê theo cặp (randomization test, t-test, bootstrap CI, McNemar) cho các so sánh chính trên ba tập. |

Cả hai phương pháp đều dùng TF-IDF để tìm các đoạn Train tương tự khi xây chỉ mục. Khi truy vấn, cách cộng điểm tính thêm cosine với các câu hỏi tham khảo, còn BM25F chấm đoạn gốc và câu hỏi tham khảo theo trọng số của từng trường.

## Tài liệu tham khảo

- Robertson, Zaragoza và Taylor (2004). Phương pháp đặt trọng số cho nhiều trường trong BM25. [Simple BM25 Extension to Multiple Weighted Fields](https://doi.org/10.1145/1031171.1031181)
- Nogueira và cộng sự (2019). Ý tưởng bổ sung câu hỏi vào tài liệu để cải thiện so khớp khi truy xuất. [Document Expansion by Query Prediction](https://arxiv.org/abs/1904.08375)
- Sakata và cộng sự (2019). Kết hợp tín hiệu khớp với câu hỏi có sẵn và nội dung câu trả lời trong truy xuất FAQ. [FAQ Retrieval using Query-Question Similarity and BERT-Based Query-Answer Relevance](https://arxiv.org/abs/1905.02851)
- Apache Lucene. Công thức IDF dương trong BM25. [BM25Similarity](https://lucene.apache.org/core/9_12_3/core/org/apache/lucene/search/similarities/BM25Similarity.html)
