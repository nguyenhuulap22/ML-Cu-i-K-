# Heart Disease Research

Du an Python phan tich va danh gia cac mo hinh hoc may du doan benh tim tren bo du lieu Cleveland Heart Disease. Chuong trinh:

- Kiem tra va tien xu ly du lieu.
- Truc quan hoa phan phoi, ngoai lai va moi quan he giua cac dac trung.
- So sanh 8 mo hinh voi 2 bo dac trung:
  - `Original`: cac dac trung goc.
  - `Original + DT`: bo dac trung goc sau khi lua chon bang Decision Tree.
- Danh gia bang Stratified 5-Fold Cross-Validation.
- Danh gia tren tap Test va giai thich mo hinh bang SHAP.

## Mo hinh su dung

| Mo hinh |
|---|
| Logistic Regression |
| K-Nearest Neighbors |
| Gaussian Naive Bayes |
| Support Vector Machine |
| Random Forest |
| AdaBoost |
| Gradient Boosting |
| XGBoost |

Moi mo hinh duoc kich hoat voi hai bo dac trung nen du an thuc hien tong cong 16 thí nghiem.

## Cau truc thu muc

```text
Heart-Disease-Research/
|-- main.py
|-- requirements.txt
|-- README.md
|-- data/
|   `-- raw/
|       `-- processed.cleveland.data
|-- results/
|   |-- cv_metrics_*.csv
|   |-- test_metrics_*.csv
|   |-- test_confusion_matrices_*.csv
|   `-- shap_summary_*.png
`-- .venv/
```

## Yeu cau

- Windows 10 hoac Windows 11
- Python 3.11
- pip

Ma du an da duoc kiem tra voi Python 3.11.0.

## Cai dat tren Windows

Mo PowerShell, di chuyen den thu muc project va tao moi truong ao:

```powershell
cd "C:\Users\Asus\Downloads\ML_CuoiKy\ML_CuoiKy\Heart-Disease-Research"

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Neu Windows hien thong bao cam chay script khi kich hoat moi truong ao, chay lenh sau trong PowerShell roi thu lai:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Chay chuong trinh

Sau khi da kich hoat `.venv`:

```powershell
python main.py
```

Co the chay truc tiep bang Python trong moi truong ao ma khong can kich hoat:

```powershell
.\.venv\Scripts\python.exe .\main.py
```

Neu may khong co giao dien do hoa hoac muon chay khong mo cua so bieu do:

```powershell
$env:MPLBACKEND="Agg"
.\.venv\Scripts\python.exe .\main.py
```

Khi chay o che do thong thuong, cac cua so Matplotlib se mo trong tung buoc truc quan hoa.

## Du lieu

Bo du lieu duoc doc tu:

```text
data/raw/processed.cleveland.data
```

Bien muc tieu la `target`, duoc tao tu bien goc `num`:

- `target = 0`: khong mac benh tim.
- `target = 1`: mac benh tim.

Du lieu duoc chia theo ti le 80% cho Train va 20% cho Test, co su dung phan lop phan tang.

## Chi so danh gia

Chuong trinh tinh cac chi so:

- ROC-AUC
- Average Precision
- F1-score
- Precision
- Recall

Cross-Validation su dung 5 fold phan tang voi seed `42`.

## Ket qua

Moi lan chay se tao cac file moi trong thu muc `results/` ma khong ghi de ket qua cu:

| Loai file | Noi dung |
|---|---|
| `cv_metrics_with_average_precision_*.csv` | KET qua trung binh va do lech chuan cua cac thí nghiem CV |
| `test_metrics_*.csv` | Ket qua danh gia tren tap Test |
| `test_confusion_matrices_*.csv` | Ma tran nham lan tren tap Test |
| `shap_summary_beeswarm_*.png` | Bieu do SHAP cua mo hinh tot nhat theo CV ROC-AUC |
| `results/figures/*.png` | Bieu do so sanh cac mo hinh va duong ROC/Precision-Recall |

Phan mem chi ho tro nghien cuu va day hoc; ket qua khong duoc su dung thay the chan doan cua bac si.
