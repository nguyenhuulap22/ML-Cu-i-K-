# Heart Disease Research

## 1. Giới thiệu

Dự án phân tích và dự đoán bệnh tim mạch bằng các thuật toán học máy trên bộ dữ liệu Cleveland Heart Disease.

## 2. Nội dung nghiên cứu

- Phân tích khám phá và tiền xử lý dữ liệu.
- Trực quan hóa phân bố và mối tương quan giữa các đặc trưng.
- So sánh 8 thuật toán trên 2 bộ đặc trưng:
  - Original: Bộ đặc trưng ban đầu.
  - Original + DT: Bộ đặc trưng được lựa chọn bằng Decision Tree.
- Đánh giá bằng Stratified 5-Fold Cross-Validation và tập kiểm thử độc lập.
- Giải thích kết quả dự đoán bằng SHAP.

## 3. Các mô hình học máy

| STT | Mô hình |
|---|---|
| 1 | Logistic Regression |
| 2 | K-Nearest Neighbors |
| 3 | Gaussian Naive Bayes |
| 4 | Support Vector Machine |
| 5 | Random Forest |
| 6 | AdaBoost |
| 7 | Gradient Boosting |
| 8 | XGBoost |

Tổng cộng 16 cấu hình thực nghiệm được xây dựng từ 8 mô hình và 2 bộ đặc trưng.

## 4. Bộ dữ liệu

- Nguồn: UCI Machine Learning Repository – Cleveland Heart Disease.
- Số lượng: 303 hồ sơ bệnh nhân.
- Số đặc trưng đầu vào: 13.
- Tỷ lệ Train/Test: 80/20.
- Nhãn 0: Không mắc bệnh.
- Nhãn 1: Mắc bệnh.

Nguồn dữ liệu: https://doi.org/10.24432/C52P4X

## 5. Yêu cầu môi trường

- Windows 10 hoặc Windows 11.
- Python 3.11.
- pip.

## 6. Cài đặt và chạy chương trình

**Bước 1: Tải mã nguồn**

```powershell
git clone https://github.com/nguyenhuulap22/ML-Cu-i-K-.git
cd "ML-Cu-i-K-/ML_CuoiKy/Heart-Disease-Research"
```

**Bước 2: Tạo môi trường ảo và cài đặt thư viện**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường ảo:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**Bước 3: Chạy chương trình**

```powershell
python main.py
```

## 7. Các chỉ số đánh giá

- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision (AP)

Quá trình Cross-Validation sử dụng 5 fold phân tầng với seed 42.

## 8. Kết quả thực nghiệm

Kết quả được lưu trong thư mục `results/` sau mỗi lần chạy.

| Tệp kết quả | Nội dung |
|---|---|
| `cv_metrics_*.csv` | Kết quả Cross-Validation |
| `test_metrics_*.csv` | Kết quả trên tập kiểm thử |
| `test_confusion_matrices_*.csv` | Ma trận nhầm lẫn |
| `shap_summary_beeswarm_*.png` | Biểu đồ giải thích mô hình được lựa chọn theo CV ROC-AUC |
| `figures/*.png` | Biểu đồ so sánh hiệu suất mô hình |

## 9. Lưu ý

Dự án phục vụ mục đích học tập và nghiên cứu. Kết quả dự đoán không thay thế chẩn đoán của bác sĩ.
