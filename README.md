# Phát hiện Email Spam bằng LSTM, GRU và BiLSTM

Dự án xây dựng và so sánh các mô hình mạng hồi quy trên PyTorch cho bài toán phân loại email thành `Spam` và `Not Spam`. Ba hướng tiếp cận được thực nghiệm riêng trong các notebook:

* `LSTM_EMAIL_SPAM.ipynb`: mô hình LSTM tùy biến, có hỗ trợ Bidirectional.
* `GRU_EMAIL_SPAM.ipynb`: mô hình GRU tùy biến, nhẹ hơn LSTM.
* `BILSTM_EMAIL_SPAM.ipynb`: mô hình BiLSTM đọc chuỗi theo hai chiều.

Mục tiêu của dự án là xây dựng pipeline tiền xử lý email, huấn luyện các mô hình RNN, tối ưu một số siêu tham số và so sánh hiệu năng dựa trên Accuracy, Precision, Recall, F1 Score và Confusion Matrix.

---

# Dữ liệu

File dữ liệu chính là `combined_data.csv`.

| Thuộc tính                 |         Giá trị |
| -------------------------- | --------------: |
| Số dòng                    |          83,448 |
| Cột                        | `label`, `text` |
| Số mẫu nhãn `0` - Not Spam |          39,538 |
| Số mẫu nhãn `1` - Spam     |          43,910 |
| Tỷ lệ chia train/test      |       70% / 30% |
| Số mẫu test                |          25,035 |
| `random_state`             |               1 |
| Chia stratify theo nhãn    |              Có |

Trong notebook, nhãn `0` được hiển thị là `Not Spam`, nhãn `1` là `Spam`.

---

# Pipeline xử lý

Pipeline trong các notebook gồm các bước:

1. Tải và đọc `combined_data.csv`.
2. Tiền xử lý văn bản:

   * chuyển về chữ thường;
   * xóa dấu câu bằng `string.punctuation`;
   * xóa stop words tiếng Anh bằng NLTK;
   * xóa hyperlink có dạng `http...`.
3. Tokenize bằng `CustomTokenizer` tự viết, giữ tối đa 5,000 từ phổ biến nhất.
4. Chuyển email thành chuỗi chỉ số token.
5. Padding/truncation chuỗi về `maxlen = 426`, lấy theo percentile 95 của độ dài chuỗi train.
6. Mã hóa nhãn bằng `LabelEncoder`.
7. Huấn luyện bằng PyTorch với:

   * `BCELoss`;
   * `Adam`;
   * `batch_size = 512`;
   * tối đa `20` epoch;
   * early stopping với `patience = 3`;
   * checkpoint theo F1 tốt nhất.
8. Xuất kết quả ra file Excel gồm metric, confusion matrix và dự đoán trên tập test.

---

# Mô hình đã thử nghiệm

## LSTM

Notebook: `LSTM_EMAIL_SPAM.ipynb`

* Kiến trúc: Embedding → custom LSTM → Dense 16 → Dropout 0.1 → Dense 1 → Sigmoid.
* Backend tốt nhất: `custom_fast`.
* Cấu hình tốt nhất từ checkpoint:

  * `vocab_size = 5000`
  * `embedding_dim = 64`
  * `hidden_size = 64`
  * `bidirectional = True`
  * `lr = 0.001`
* Checkpoint F1 tốt nhất: epoch 10.
* Số tham số trong checkpoint tốt nhất: 388,641.

## GRU

Notebook: `GRU_EMAIL_SPAM.ipynb`

* Kiến trúc: Embedding → custom GRU → Dense 16 → Dropout 0.1 → Dense 1 → Sigmoid.
* Backend tốt nhất: `gru_fast`.
* Cấu hình tốt nhất từ checkpoint:

  * `vocab_size = 5000`
  * `embedding_dim = 32`
  * `hidden_size = 64`
  * `bidirectional = False`
  * `lr = 0.001`
* Checkpoint F1 tốt nhất: epoch 10.
* Số tham số trong checkpoint tốt nhất: 179,873.

## BiLSTM

Notebook: `BILSTM_EMAIL_SPAM.ipynb`

* Kiến trúc: Embedding → custom BiLSTM → Dense 16 → Dropout 0.1 → Dense 1 → Sigmoid.
* Backend tốt nhất: `bilstm_fast`.
* Cấu hình tốt nhất từ checkpoint:

  * `vocab_size = 5000`
  * `embedding_dim = 64`
  * `hidden_size = 64`
  * `bidirectional = True`
  * `lr = 0.001`
* Checkpoint F1 tốt nhất: epoch 15.
* Số tham số trong checkpoint tốt nhất: 388,641.

---

# So sánh kết quả

Kết quả được tổng hợp từ các file:

* `spam_classifier_results.xlsx` cho LSTM.
* `spam_classifier_gru_results.xlsx` cho GRU.
* `spam_classifier_bilstm_results.xlsx` cho BiLSTM.

| Mô hình | Accuracy | Precision | Recall | F1 Score |     TN |  FP |  FN |     TP |
| ------- | -------: | --------: | -----: | -------: | -----: | --: | --: | -----: |
| LSTM    |   98.11% |    98.17% | 98.24% |   98.21% | 11,621 | 241 | 232 | 12,941 |
| GRU     |   96.42% |    96.04% | 97.20% |   96.62% | 11,334 | 528 | 369 | 12,804 |
| BiLSTM  |   98.23% |    98.16% | 98.47% |   98.32% | 11,619 | 243 | 201 | 12,972 |

---

# Nhận xét

BiLSTM cho kết quả tốt nhất trên tập test với F1 Score đạt 98.32% và Recall đạt 98.47%. Đây là mô hình phù hợp nhất nếu mục tiêu ưu tiên là phát hiện được nhiều email spam nhất, do số lượng false negative thấp nhất trong ba mô hình.

LSTM sử dụng `bidirectional=True` cũng cho kết quả rất gần với BiLSTM, đạt F1 Score 98.21%. Chênh lệch giữa hai mô hình là không lớn, do đó LSTM vẫn là lựa chọn tốt nếu cần mô hình ổn định và đơn giản hơn trong quá trình triển khai.

GRU đạt F1 Score 96.62%, thấp hơn hai mô hình còn lại. Tuy nhiên, GRU có số lượng tham số ít hơn đáng kể nên phù hợp hơn trong các môi trường yêu cầu tốc độ xử lý hoặc tiết kiệm tài nguyên.

Khi sử dụng đoạn email thử nghiệm có nội dung yêu cầu người dùng cung cấp thông tin cá nhân để xác minh và nhận diện spam, các mô hình cho kết quả như sau:

* LSTM dự đoán email thuộc loại `Spam`.
* BiLSTM dự đoán email thuộc loại `Spam`.
* GRU cho xác suất khoảng `55% Spam` và `45% Not Spam`.

Kết quả này cho thấy LSTM và BiLSTM nhạy hơn với các đặc trưng thường xuất hiện trong email spam, đặc biệt là các email yêu cầu cung cấp thông tin cá nhân hoặc chứa nội dung mang tính xác minh. Trong khi đó, GRU vẫn nhận diện email có xu hướng là spam nhưng mức độ tin cậy thấp hơn.

Điều này cũng phù hợp với kết quả đánh giá tổng thể trên tập kiểm tra, khi LSTM và BiLSTM đạt F1 Score cao hơn GRU.

Xếp hạng tổng quát theo F1 Score:

1. BiLSTM: 98.32%
2. LSTM: 98.21%
3. GRU: 96.62%

---

# Cấu trúc file quan trọng

| File/thư mục                                                        | Vai trò                                |
| ------------------------------------------------------------------- | -------------------------------------- |
| `combined_data.csv`                                                 | Dữ liệu email đã gán nhãn              |
| `LSTM_EMAIL_SPAM.ipynb`                                             | Notebook huấn luyện và đánh giá LSTM   |
| `GRU_EMAIL_SPAM.ipynb`                                              | Notebook huấn luyện và đánh giá GRU    |
| `BILSTM_EMAIL_SPAM.ipynb`                                           | Notebook huấn luyện và đánh giá BiLSTM |
| `spam_classifier_results.xlsx`                                      | Kết quả đánh giá LSTM                  |
| `spam_classifier_gru_results.xlsx`                                  | Kết quả đánh giá GRU                   |
| `spam_classifier_bilstm_results.xlsx`                               | Kết quả đánh giá BiLSTM                |
| `spam_classifier_checkpoints/`                                      | Checkpoint LSTM                        |
| `spam_classifier_checkpoints_gru/`                                  | Checkpoint GRU                         |
| `spam_classifier_checkpoints_bilstm/`                               | Checkpoint BiLSTM                      |
| `final_spam_model.pth`                                              | Model LSTM đã lưu                      |
| `final_spam_gru_model.pth`                                          | Model GRU đã lưu                       |
| `final_spam_bilstm_model.pth`                                       | Model BiLSTM đã lưu                    |
| `tokenizer.pkl`, `gru_tokenizer.pkl`, `bilstm_bilstm_tokenizer.pkl` | Tokenizer đã lưu cho từng notebook     |

---

# Cài đặt môi trường

Dự án yêu cầu Python từ phiên bản 3.10 trở lên. Các dependency nằm trong `pyproject.toml`:

```bash
pip install -e .
```

Nếu chạy trực tiếp trên Google Colab, các notebook sẽ cài đặt thêm thư viện cần thiết và tải PyTorch CUDA:

```bash
pip install numpy pandas nltk matplotlib scikit-learn wordcloud seaborn
pip install torch==2.3.1+cu118 -f https://download.pytorch.org/whl/torch_stable.html
```

---

# Cách chạy

Chạy từng notebook theo thứ tự các cell:

1. Tải hoặc nạp `combined_data.csv`.
2. Mount Google Drive nếu chạy trên Colab.
3. Cài đặt dependency.
4. Tiền xử lý dữ liệu.
5. Khởi tạo tokenizer và padding.
6. Khởi tạo mô hình.
7. Benchmark backend tùy biến.
8. Tuning siêu tham số.
9. Train tiếp với cấu hình tốt nhất.
10. Đánh giá và xuất Excel.
11. Lưu model và tokenizer.
12. Chạy demo Gradio để thử dự đoán.

---

# Lưu ý về đánh giá

Pipeline hiện tại chỉ chia dữ liệu thành train/test. Trong quá trình train tiếp, `test_loader` được dùng để tính F1 Score và early stopping, sau đó cũng được dùng để báo cáo metric cuối cùng. Cách làm này phù hợp cho thực nghiệm môn học, tuy nhiên nếu muốn đánh giá nghiêm ngặt hơn nên tách thêm validation set riêng:

* Train: huấn luyện mô hình.
* Validation: tuning và early stopping.
* Test: chỉ dùng một lần để báo cáo kết quả cuối cùng.

Ngoài ra, checkpoint tốt nhất của GRU ghi `embedding_dim = 32`, trong khi file `final_spam_gru_model.pth` hiện tại có tensor embedding kích thước `(5000, 64)`. Khi tải lại model GRU để inference, nên ưu tiên sử dụng checkpoint `spam_classifier_checkpoints_gru/best_model_f1.pth` kèm cấu hình bên trong checkpoint, hoặc đảm bảo file model cuối cùng và config được lưu từ cùng một lần chạy.
