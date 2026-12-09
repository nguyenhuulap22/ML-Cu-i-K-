# 1. Nạp thư viện và cấu hình chung
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from matplotlib.patches import Patch

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_curve,
    roc_auc_score
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "raw" / "processed.cleveland.data"

print(DATA_PATH)
print(DATA_PATH.exists())

# 2. Khai báo cấu trúc dữ liệu và các đặc trưng
columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]
# Phân loại các đặc trưng
numerical_features = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]


# 3. Nạp và kiểm tra dữ liệu đầu vào
df = pd.read_csv(
    DATA_PATH,
    header=None,
    names=columns,
    na_values="?"
)
# Kiểm tra kích thước dữ liệu
print("Dataset shape:", df.shape)
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# Kiểm tra dữ liệu
print("\nFirst 5 rows:")
print(df.head())

print("\nLast 5 rows:")
print(df.tail())

# Kiểm tra kiểu dữ liệu
print("\nData information:")
df.info()

# Kiểm tra giá trị thiếu
print("\nMissing values:")
print(df.isnull().sum())

print("\nTotal missing values:", df.isnull().sum().sum())

# Kiểm tra dữ liệu trùng lặp
print("\nDuplicate rows:", df.duplicated().sum())

# Thống kê mô tả dữ liệu
print("\nDescriptive statistics:")
print(df.describe().T) 

# 4. Khám phá dữ liệu và trực quan hóa ban đầu
# Phân phối các biến liên tục
df[numerical_features].hist(
    bins=20,
    figsize=(14, 10),
    edgecolor="black"
)

plt.suptitle("Distribution of Numerical Features", fontsize=16)
plt.tight_layout()
plt.show()
'''
# Danh sách các biến phân loại
# Vẽ biểu đồ tần suất
fig, axes = plt.subplots(4, 2, figsize=(14, 16))
axes = axes.flatten()

for ax, feature in zip(axes, categorical_features):
    sns.countplot(data=df, x=feature, ax=ax)

    ax.set_title(f"Frequency Distribution of {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Frequency")

plt.tight_layout()
plt.show() 

# Biểu đồ phân phối biến mục tiêu
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="num")

plt.title("Distribution of Target Variable (num)")
plt.xlabel("Heart Disease Level")
plt.ylabel("Frequency")

plt.show()

# Phân tích ngoại lệ bằng Boxplot
fig, axes = plt.subplots(1, 5, figsize=(16, 5))

for ax, feature in zip(axes, numerical_features):
    sns.boxplot(y=df[feature], ax=ax)
    ax.set_title(feature)

plt.suptitle("Boxplot of Numerical Features")
plt.tight_layout()
plt.show()

 # Ma trận tương quan giữa 5 biến liên tục
correlation_matrix = df[numerical_features].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix.round(2))

plt.figure(figsize=(8, 6))
sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    cbar_kws={"label": "Correlation"}
)
plt.title("Correlation Matrix of 5 Continuous Features")
plt.tight_layout()
plt.show()
'''
# 5. Tạo biến mục tiêu và khám phá đặc trưng theo nhãn
df["target"] = (df["num"] > 0).astype(int)

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for ax, feature in zip(axes, numerical_features):
    sns.boxplot(data=df, x="target", y=feature, ax=ax)

    ax.set_title(f"{feature} vs Heart Disease")
    ax.set_xlabel("Heart Disease (0: No, 1: Yes)")
    ax.set_ylabel(feature)

plt.tight_layout()
plt.show()

# Tạo biểu đồ so sánh tỷ lệ các biến phân loại theo tình trạng bệnh
fig, axes = plt.subplots(4, 2, figsize=(15, 18))
axes = axes.flatten()

for ax, feature in zip(axes, categorical_features):

    proportions = pd.crosstab(
        df[feature],
        df["target"],
        normalize="index"
    )

    proportions.plot(
        kind="bar",
        stacked=True,
        ax=ax
    )

    ax.set_title(f"{feature} vs Heart Disease")
    ax.set_xlabel(feature)
    ax.set_ylabel("Proportion")
    ax.legend(
        ["No Disease", "Disease"],
        title="Target"
    )

plt.tight_layout()
plt.show()

# 6. Xác lập biến mục tiêu, ma trận đặc trưng và chia Train/Test

# Tách đặc trưng đầu vào và biến mục tiêu
X = df.drop(columns=["num", "target"])
y = df["target"]

# Kiểm tra dữ liệu
print("Feature matrix shape:", X.shape)
print("Target vector shape:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())

print("\nTarget percentage:")
print(y.value_counts(normalize=True) * 100)

# Chia dữ liệu Train/Test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

# Kiểm tra giá trị thiếu sau khi chia Train/Test
print("Missing values in X_train:")
print(X_train.isnull().sum())

print("\nMissing values in X_test:")
print(X_test.isnull().sum())

# Kiểm tra kích thước các tập dữ liệu
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# 7. Cấu hình Cross-Validation phân tầng
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


# 8. Định nghĩa bộ chọn đặc trưng bằng Decision Tree
class DecisionTreeFeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, k=10, random_state=42):
        self.k = k
        self.random_state = random_state

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("DecisionTreeFeatureSelector requires a DataFrame.")
        if self.k < 1:
            raise ValueError("k must be at least 1.")

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.numerical_features_ = [
            feature for feature in X.columns
            if feature in numerical_features
        ]
        self.categorical_features_ = [
            feature for feature in X.columns
            if feature in categorical_features
        ]
        X_imputed = X.copy()

        if self.numerical_features_:
            self.numeric_imputer_ = SimpleImputer(strategy="median")
            X_imputed.loc[:, self.numerical_features_] = (
                self.numeric_imputer_.fit_transform(
                    X.loc[:, self.numerical_features_]
                )
            )

        if self.categorical_features_:
            self.categorical_imputer_ = SimpleImputer(
                strategy="most_frequent"
            )
            X_imputed.loc[:, self.categorical_features_] = (
                self.categorical_imputer_.fit_transform(
                    X.loc[:, self.categorical_features_]
                )
            )

        self.tree_ = DecisionTreeClassifier(
            random_state=self.random_state
        )
        self.tree_.fit(X_imputed, y)
        self.feature_importances_ = pd.Series(
            self.tree_.feature_importances_,
            index=self.feature_names_in_
        )
        selected_indices = np.argsort(
            self.tree_.feature_importances_,
            kind="stable"
        )[::-1][:min(self.k, len(self.feature_names_in_))]
        self.selected_features_ = self.feature_names_in_[
            selected_indices
        ].tolist()

        return self

    def transform(self, X):
        check_is_fitted(self, "selected_features_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("DecisionTreeFeatureSelector requires a DataFrame.")

        return X.loc[:, self.selected_features_]


# 9. Định nghĩa bước tiền xử lý số và phân loại
class AutomaticPreprocessor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AutomaticPreprocessor requires a DataFrame.")

        self.numerical_features_ = [
            feature for feature in X.columns
            if feature in numerical_features
        ]
        self.categorical_features_ = [
            feature for feature in X.columns
            if feature in categorical_features
        ]
        transformers = []

        if self.numerical_features_:
            numeric_transformer = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])
            transformers.append(
                ("num", numeric_transformer, self.numerical_features_)
            )

        if self.categorical_features_:
            categorical_transformer = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ))
            ])
            transformers.append(
                ("cat", categorical_transformer, self.categorical_features_)
            )

        self.preprocessor_ = ColumnTransformer(
            transformers=transformers
        )
        self.preprocessor_.fit(X, y)

        return self

    def transform(self, X):
        check_is_fitted(self, "preprocessor_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AutomaticPreprocessor requires a DataFrame.")

        return self.preprocessor_.transform(X)


# 10. Khai báo chỉ số đánh giá và các mô hình
scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Gaussian Naive Bayes": GaussianNB(),
    "Support Vector Machine": SVC(
        probability=True,
        random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        random_state=RANDOM_STATE
    ),
    "AdaBoost": AdaBoostClassifier(
        random_state=RANDOM_STATE
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=RANDOM_STATE
    ),
    "XGBoost": XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric="logloss"
    )
}

plot_models = list(models)
expected_model_count = 8
expected_experiment_count = 16
if len(models) != expected_model_count:
    raise RuntimeError(
        f"Expected {expected_model_count} classification models; got {len(models)}."
    )


# 11. Ghép các bước thành pipeline mô hình
def build_model_pipeline(classifier, use_feature_selection):
    steps = []
    if use_feature_selection:
        steps.append((
            "feature_selection",
            DecisionTreeFeatureSelector(
                k=10,
                random_state=RANDOM_STATE
            )
        ))
    steps.extend([
        ("preprocessor", AutomaticPreprocessor()),
        ("classifier", clone(classifier))
    ])
    return Pipeline(steps)


# 12. Huấn luyện và đánh giá 16 thí nghiệm bằng Cross-Validation
cv_results_by_experiment = {}
original_lr_pipeline = None
dt_lr_pipeline = None

for model_name, classifier in models.items():
    pipelines = {
        "Original": build_model_pipeline(
            classifier,
            use_feature_selection=False
        ),
        "Original + DT": build_model_pipeline(
            classifier,
            use_feature_selection=True
        )
    }

    if model_name == "Logistic Regression":
        original_lr_pipeline = pipelines["Original"]
        dt_lr_pipeline = pipelines["Original + DT"]

    for feature_set, model_pipeline in pipelines.items():
        cv_results_by_experiment[(model_name, feature_set)] = cross_validate(
            model_pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            error_score="raise",
            return_train_score=True
        )

# Tổng hợp và kiểm tra kết quả từng fold
cv_summary_rows = []
expected_fold_count = cv.get_n_splits(X_train, y_train)

for (model_name, feature_set), results in cv_results_by_experiment.items():
    for metric in scoring:
        fold_scores = results[f"test_{metric}"]
        if len(fold_scores) != expected_fold_count:
            raise RuntimeError(
                f"{model_name} ({feature_set}) returned "
                f"{len(fold_scores)} folds; expected {expected_fold_count}."
            )
        if not np.isfinite(fold_scores).all():
            raise ValueError(
                f"{model_name} ({feature_set}) has "
                f"non-finite {metric} scores."
            )

        cv_summary_rows.append({
            "Model": model_name,
            "Feature Set": feature_set,
            "Metric": metric,
            "Mean": np.mean(fold_scores),
            "Standard Deviation": np.std(fold_scores, ddof=1)
        })

cv_summary = pd.DataFrame(cv_summary_rows)
if len(cv_results_by_experiment) != expected_experiment_count:
    raise RuntimeError(
        f"Expected {expected_experiment_count} experiments; "
        f"got {len(cv_results_by_experiment)}."
    )
if len(cv_summary_rows) != expected_experiment_count * len(scoring):
    raise RuntimeError("Cross-validation summary is missing experiment metrics.")
if cv_summary[["Mean", "Standard Deviation"]].isna().any().any():
    raise ValueError("Cross-validation summary contains NaN values.")

print(
    f"\nCompleted {expected_fold_count} folds for each of "
    f"{len(cv_results_by_experiment)} experiments."
)
print("\nStratified 5-Fold Cross-Validation Results (training data only)")
print(cv_summary.loc[
    cv_summary["Model"].isin(plot_models)
].to_string(index=False, float_format=lambda value: f"{value:.4f}"))

# 13. Chẩn đoán khoảng cách Train/Validation trong các fold
overfitting_rows = []
for (model_name, feature_set), results in cv_results_by_experiment.items():
    train_auc = results["train_roc_auc"]
    validation_auc = results["test_roc_auc"]
    if not np.isfinite(train_auc).all() or not np.isfinite(validation_auc).all():
        raise ValueError(
            f"{model_name} ({feature_set}) has non-finite train/validation "
            "ROC-AUC scores."
        )
    overfitting_rows.append({
        "Model": model_name,
        "Feature Set": feature_set,
        "Train ROC-AUC Mean": np.mean(train_auc),
        "Validation ROC-AUC Mean": np.mean(validation_auc),
        "Train - Validation Gap": np.mean(train_auc - validation_auc),
        "Validation ROC-AUC Std": np.std(validation_auc, ddof=1)
    })

overfitting_summary = pd.DataFrame(overfitting_rows)
print("\nTrain/validation ROC-AUC diagnostics across the same CV folds")
print(overfitting_summary.to_string(
    index=False,
    float_format=lambda value: f"{value:.4f}"
))

# 14. Xếp hạng và so sánh kết quả Cross-Validation
comparison_cv_summary = cv_summary.loc[
    cv_summary["Model"].isin(plot_models)
]
roc_auc_ranking = (
    comparison_cv_summary.loc[
        comparison_cv_summary["Metric"] == "roc_auc",
        ["Model", "Feature Set", "Mean", "Standard Deviation"]
    ]
    .sort_values("Mean", ascending=False)
    .reset_index(drop=True)
)
f1_ranking = (
    comparison_cv_summary.loc[
        comparison_cv_summary["Metric"] == "f1",
        ["Model", "Feature Set", "Mean", "Standard Deviation"]
    ]
    .sort_values("Mean", ascending=False)
    .reset_index(drop=True)
)
average_precision_ranking = (
    comparison_cv_summary.loc[
        comparison_cv_summary["Metric"] == "average_precision",
        ["Model", "Feature Set", "Mean", "Standard Deviation"]
    ]
    .sort_values("Mean", ascending=False)
    .reset_index(drop=True)
)
expected_comparison_experiment_count = len(plot_models) * 2
if len(roc_auc_ranking) != expected_comparison_experiment_count:
    raise RuntimeError("ROC-AUC ranking does not contain all selected models.")
if len(f1_ranking) != expected_comparison_experiment_count:
    raise RuntimeError("F1 ranking does not contain all selected models.")
if len(average_precision_ranking) != expected_comparison_experiment_count:
    raise RuntimeError("Average Precision ranking does not contain all selected models.")

print("\nRanking by ROC-AUC mean (descending)")
print(roc_auc_ranking.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print("\nRanking by F1 mean (descending)")
print(f1_ranking.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print("\nRanking by Average Precision mean (descending)")
print(average_precision_ranking.to_string(
    index=False,
    float_format=lambda value: f"{value:.4f}"
))

recall_ranking = (
    comparison_cv_summary.loc[comparison_cv_summary["Metric"] == "recall"]
    .sort_values("Mean", ascending=False)
    .reset_index(drop=True)
)
best_roc_auc = roc_auc_ranking.iloc[0]
best_f1 = f1_ranking.iloc[0]
best_recall = recall_ranking.iloc[0]
best_average_precision = average_precision_ranking.iloc[0]

print("\nHighest mean ROC-AUC:")
print(best_roc_auc.to_string())
print("\nHighest mean F1:")
print(best_f1.to_string())
print("\nHighest mean Recall:")
print(best_recall[
    ["Model", "Feature Set", "Mean", "Standard Deviation"]
].to_string())
print("\nHighest mean Average Precision:")
print(best_average_precision.to_string())

auc_comparison = (
    comparison_cv_summary.loc[comparison_cv_summary["Metric"] == "roc_auc"]
    .pivot(index="Model", columns="Feature Set", values="Mean")
    .reindex(plot_models)
)
auc_difference = auc_comparison["Original + DT"] - auc_comparison["Original"]
improved_count = int((auc_difference > 0).sum())
decreased_count = int((auc_difference < 0).sum())
unchanged_count = int((auc_difference == 0).sum())

print("\nROC-AUC comparison: Original + DT minus Original")
print(pd.DataFrame({
    "Original ROC-AUC": auc_comparison["Original"],
    "Original + DT ROC-AUC": auc_comparison["Original + DT"],
    "Difference": auc_difference
}).to_string(float_format=lambda value: f"{value:+.4f}"))
print(
    f"Original + DT has higher ROC-AUC for {improved_count} models, "
    f"lower for {decreased_count}, and unchanged for {unchanged_count}; "
    f"mean difference: {auc_difference.mean():+.4f}."
)
print(
    "These are cross-validation comparisons only and do not establish "
    "clinical suitability."
)

# 15. Lưu kết quả Cross-Validation có timestamp
results_dir = BASE_DIR / "results"
results_dir.mkdir(parents=True, exist_ok=True)
experiment_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
results_to_save = cv_summary.assign(Version="Baseline").loc[:, [
    "Model", "Feature Set", "Version", "Metric", "Mean", "Standard Deviation"
]]
expected_saved_rows = expected_experiment_count * len(scoring)
if len(results_to_save) != expected_saved_rows:
    raise RuntimeError(
        f"Expected {expected_saved_rows} result rows; got {len(results_to_save)}."
    )
if not np.isfinite(
    results_to_save[["Mean", "Standard Deviation"]].to_numpy()
).all():
    raise ValueError("Saved cross-validation results contain non-finite values.")

results_path = results_dir / (
    f"cv_metrics_with_average_precision_{experiment_timestamp}.csv"
)
with results_path.open("x", encoding="utf-8", newline="") as results_file:
    results_to_save.to_csv(results_file, index=False)
print(f"\nSaved new CV metrics without overwriting prior results: {results_path}")

# 16. Trực quan hóa kết quả Cross-Validation
model_palette = sns.color_palette("tab10", n_colors=len(plot_models))


def lighten_color(color, amount=0.5):
    return tuple(channel + (1.0 - channel) * amount for channel in color)


model_color_pairs = {
    model_name: {
        "Original": model_palette[index],
        "Original + DT": lighten_color(model_palette[index])
    }
    for index, model_name in enumerate(plot_models)
}


def show_metric_bar_chart(metric, title):
    plot_data = cv_summary.loc[
        (cv_summary["Metric"] == metric)
        & cv_summary["Model"].isin(plot_models)
    ].copy()
    plot_data["_model_order"] = plot_data["Model"].map({
        model_name: index
        for index, model_name in enumerate(plot_models)
    })
    plot_data["_feature_set_order"] = plot_data["Feature Set"].map({
        "Original": 0,
        "Original + DT": 1
    })
    plot_data = plot_data.sort_values(
        ["_model_order", "_feature_set_order"]
    )
    labels = (
        plot_data["Model"] + " | " + plot_data["Feature Set"]
    )
    colors = [
        model_color_pairs[model_name][feature_set]
        for model_name, feature_set in zip(
            plot_data["Model"],
            plot_data["Feature Set"]
        )
    ]
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(
        labels,
        plot_data["Mean"],
        color=colors,
    )
    ax.invert_yaxis()
    ax.set_title(title)
    metric_labels = {
        "roc_auc": "Mean ROC-AUC",
        "f1": "Mean F1-score",
        "recall": "Mean Recall",
        "average_precision": "Mean Average Precision (AP)"
    }
    ax.set_xlabel(metric_labels[metric])
    ax.set_ylabel("Model | Feature Set")
    ax.set_xlim(0, 1.05)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    plt.show()


for metric, title in [
    (
        "roc_auc",
        "ROC-AUC Mean by Model and Feature Set"
    ),
    (
        "f1",
        "F1 Mean by Model and Feature Set"
    ),
    (
        "recall",
        "Recall Mean by Model and Feature Set"
    ),
    (
        "average_precision",
        "Average Precision (AP) by Model and Feature Set"
    )
]:
    show_metric_bar_chart(metric, title)

comparison = (
    comparison_cv_summary.loc[comparison_cv_summary["Metric"] == "roc_auc"]
    .pivot(index="Model", columns="Feature Set", values=["Mean", "Standard Deviation"])
    .reindex(plot_models)
)
positions = np.arange(len(plot_models))
bar_width = 0.38
fig, ax = plt.subplots(figsize=(14, 7))
for position, model_name in zip(positions, plot_models):
    ax.bar(
        position - bar_width / 2,
        comparison.loc[model_name, ("Mean", "Original")],
        bar_width,
        color=model_color_pairs[model_name]["Original"],
    )
    ax.bar(
        position + bar_width / 2,
        comparison.loc[model_name, ("Mean", "Original + DT")],
        bar_width,
        color=model_color_pairs[model_name]["Original + DT"],
        capsize=3
    )
ax.set_title("ROC-AUC Mean: Original vs Original + DT")
ax.set_xlabel("Model")
ax.set_ylabel("Mean ROC-AUC")
ax.set_xticks(positions)
ax.set_xticklabels(plot_models, rotation=35, ha="right")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)
legend_model = plot_models[0]
ax.legend(handles=[
    Patch(
        facecolor=model_color_pairs[legend_model]["Original"],
        label="Original (darker shade)"
    ),
    Patch(
        facecolor=model_color_pairs[legend_model]["Original + DT"],
        label="Original + DT (lighter shade)"
    ),
])
fig.tight_layout()
plt.show()

# 17. Huấn luyện trên Train và đánh giá Test cho 16 thí nghiệm
test_metric_rows = []
test_confusion_matrix_rows = []
roc_curve_data = []
best_cv_experiment = (
    best_roc_auc["Model"],
    best_roc_auc["Feature Set"]
)
best_fitted_pipeline = None
for model_name, classifier in models.items():
    for feature_set in ("Original", "Original + DT"):
        use_feature_selection = feature_set == "Original + DT"
        test_pipeline = build_model_pipeline(
            classifier,
            use_feature_selection=use_feature_selection
        )
        test_pipeline.fit(X_train, y_train)
        if (model_name, feature_set) == best_cv_experiment:
            best_fitted_pipeline = test_pipeline
        test_predictions = test_pipeline.predict(X_test)
        tn, fp, fn, tp = confusion_matrix(
            y_test,
            test_predictions,
            labels=[0, 1]
        ).ravel()
        positive_class_index = np.flatnonzero(
            test_pipeline.classes_ == 1
        )[0]
        positive_scores = test_pipeline.predict_proba(X_test)[
            :, positive_class_index
        ]
        train_positive_scores = test_pipeline.predict_proba(X_train)[
            :, positive_class_index
        ]
        for split_name, split_targets, split_scores in (
            ("Train", y_train, train_positive_scores),
            ("Test", y_test, positive_scores)
        ):
            false_positive_rates, true_positive_rates, _ = roc_curve(
                split_targets,
                split_scores
            )
            roc_curve_data.append({
                "Model": model_name,
                "Feature Set": feature_set,
                "Data Split": split_name,
                "False Positive Rate": false_positive_rates,
                "True Positive Rate": true_positive_rates,
                "ROC-AUC": roc_auc_score(split_targets, split_scores),
                "Targets": split_targets,
                "Positive Scores": split_scores
            })
        test_metric_rows.append({
            "Model": model_name,
            "Feature Set": feature_set,
            "Precision": precision_score(y_test, test_predictions),
            "Recall": recall_score(y_test, test_predictions),
            "F1": f1_score(y_test, test_predictions),
            "ROC-AUC": roc_auc_score(y_test, positive_scores),
            "Average Precision": average_precision_score(
                y_test,
                positive_scores
            )
        })
        test_confusion_matrix_rows.append({
            "Model": model_name,
            "Feature Set": feature_set,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

# 18. Kiểm tra và lưu Test metrics
test_metrics = pd.DataFrame(test_metric_rows)
expected_test_experiment_count = expected_experiment_count
if len(test_metrics) != expected_test_experiment_count:
    raise RuntimeError(
        f"Expected {expected_test_experiment_count} test experiments; "
        f"got {len(test_metrics)}."
    )
if test_metrics.duplicated(["Model", "Feature Set"]).any():
    raise RuntimeError("Test metrics contain duplicate experiments.")
test_metric_columns = [
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC",
    "Average Precision"
]
if not np.isfinite(test_metrics[test_metric_columns].to_numpy()).all():
    raise ValueError("Test metrics contain non-finite values.")

test_results_path = results_dir / (
    f"test_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.csv"
)
with test_results_path.open("x", encoding="utf-8", newline="") as results_file:
    test_metrics.to_csv(results_file, index=False)
print(f"\nCompleted {len(test_metrics)} Train/Test experiments.")
print("\nTest metrics (held-out test data)")
print(test_metrics.loc[
    test_metrics["Model"].isin(plot_models)
].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
print(f"Saved new Test metrics without overwriting prior results: {test_results_path}")

# 19. Tổng hợp và lưu Confusion Matrix trên Test
test_confusion_matrices = pd.DataFrame(test_confusion_matrix_rows)
if len(test_confusion_matrices) != expected_test_experiment_count:
    raise RuntimeError(
        f"Expected {expected_test_experiment_count} Test confusion matrices; "
        f"got {len(test_confusion_matrices)}."
    )
if test_confusion_matrices.duplicated(["Model", "Feature Set"]).any():
    raise RuntimeError("Test confusion matrices contain duplicate experiments.")
confusion_count_columns = ["TN", "FP", "FN", "TP"]
if (
    test_confusion_matrices[confusion_count_columns].sum(axis=1)
    != len(y_test)
).any():
    raise ValueError(
        "A Test confusion matrix total does not match the number of Test samples."
    )

confusion_matrices_path = results_dir / (
    "test_confusion_matrices_"
    f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.csv"
)
with confusion_matrices_path.open(
    "x",
    encoding="utf-8",
    newline=""
) as results_file:
    test_confusion_matrices.to_csv(results_file, index=False)
print(f"\nSaved Test confusion matrices: {confusion_matrices_path}")

# 20. Tạo và hiển thị ROC Curves cho Train và Test
roc_plot_data = [
    row for row in roc_curve_data
    if row["Model"] in plot_models
]
expected_plot_curve_count = len(plot_models) * 2 * 2
if len(roc_plot_data) != expected_plot_curve_count:
    raise RuntimeError(
        f"Expected {expected_plot_curve_count} selected-model ROC curves; "
        f"got {len(roc_plot_data)}."
    )
roc_curve_keys = {
    (row["Model"], row["Feature Set"], row["Data Split"])
    for row in roc_plot_data
}
if len(roc_curve_keys) != expected_plot_curve_count:
    raise RuntimeError("Train/Test ROC curves contain duplicate experiments.")

chart_specs = [
    ("Original", "Train"),
    ("Original", "Test"),
    ("Original + DT", "Train"),
    ("Original + DT", "Test")
]
roc_chart_count = 0
for feature_set, split_name in chart_specs:
    fig, ax = plt.subplots(figsize=(10, 8))
    plotted_model_count = 0
    for model_name in plot_models:
        curve = next(
            row for row in roc_plot_data
            if row["Model"] == model_name
            and row["Feature Set"] == feature_set
            and row["Data Split"] == split_name
        )
        ax.plot(
            curve["False Positive Rate"],
            curve["True Positive Rate"],
            label=f"{model_name} (AUC = {curve['ROC-AUC']:.3f})"
        )
        plotted_model_count += 1

    if plotted_model_count != len(plot_models):
        raise RuntimeError(
            f"{feature_set} - {split_name} has {plotted_model_count} ROC curves; "
            f"expected {len(plot_models)}."
        )
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random"
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.05),
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=f"ROC Curve - {feature_set} - {split_name}"
    )
    ax.legend(loc="lower right", fontsize="small")
    ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    plt.show()
    roc_chart_count += 1

if roc_chart_count != len(chart_specs):
    raise RuntimeError(
        f"Expected {len(chart_specs)} ROC charts; got {roc_chart_count}."
    )

# 21. Tạo và hiển thị Precision-Recall Curves cho Train và Test
pr_curve_data = []
for roc_result in roc_plot_data:
    precision_values, recall_values, _ = precision_recall_curve(
        roc_result["Targets"],
        roc_result["Positive Scores"]
    )
    average_precision = average_precision_score(
        roc_result["Targets"],
        roc_result["Positive Scores"]
    )
    pr_curve_data.append({
        "Model": roc_result["Model"],
        "Feature Set": roc_result["Feature Set"],
        "Data Split": roc_result["Data Split"],
        "Precision": precision_values,
        "Recall": recall_values,
        "Average Precision": average_precision,
        "Positive Rate": np.mean(roc_result["Targets"])
    })

if len(pr_curve_data) != expected_plot_curve_count:
    raise RuntimeError(
        f"Expected {expected_plot_curve_count} selected-model PR curves; "
        f"got {len(pr_curve_data)}."
    )
pr_curve_keys = {
    (row["Model"], row["Feature Set"], row["Data Split"])
    for row in pr_curve_data
}
if len(pr_curve_keys) != expected_plot_curve_count:
    raise RuntimeError("Train/Test PR curves contain duplicate experiments.")
if not np.isfinite([
    row["Average Precision"] for row in pr_curve_data
]).all():
    raise ValueError("Train/Test PR curves contain non-finite Average Precision.")

pr_chart_count = 0
for feature_set, split_name in chart_specs:
    fig, ax = plt.subplots(figsize=(10, 8))
    plotted_model_count = 0
    split_curve_data = [
        row for row in pr_curve_data
        if row["Feature Set"] == feature_set
        and row["Data Split"] == split_name
    ]
    for model_name in plot_models:
        curve = next(
            row for row in split_curve_data
            if row["Model"] == model_name
        )
        ax.plot(
            curve["Recall"],
            curve["Precision"],
            label=(
                f"{model_name} (AP = "
                f"{curve['Average Precision']:.3f})"
            )
        )
        plotted_model_count += 1

    if plotted_model_count != len(plot_models):
        raise RuntimeError(
            f"{feature_set} - {split_name} has {plotted_model_count} PR curves; "
            f"expected {len(plot_models)}."
        )
    positive_rate = split_curve_data[0]["Positive Rate"]
    ax.axhline(
        positive_rate,
        linestyle="--",
        color="gray",
        label=f"Baseline (positive rate = {positive_rate:.3f})"
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.05),
        xlabel="Recall",
        ylabel="Precision",
        title=f"Precision-Recall Curve - {feature_set} - {split_name}"
    )
    ax.legend(loc="lower left", fontsize="small")
    ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    plt.show()
    pr_chart_count += 1

if pr_chart_count != len(chart_specs):
    raise RuntimeError(
        f"Expected {len(chart_specs)} PR charts; got {pr_chart_count}."
    )

# 22. Giải thích pipeline tốt nhất theo CV bằng SHAP trên tập Test
if best_fitted_pipeline is None:
    raise RuntimeError(
        f"The CV-selected pipeline was not fitted: {best_cv_experiment}."
    )

shap_classifier = best_fitted_pipeline.named_steps["classifier"]
if not isinstance(shap_classifier, LogisticRegression):
    raise TypeError(
        "The current CV winner is not a LogisticRegression model supported "
        "by the configured LinearExplainer."
    )

shap_train_input = X_train
shap_test_input = X_test
if "feature_selection" in best_fitted_pipeline.named_steps:
    feature_selector = best_fitted_pipeline.named_steps["feature_selection"]
    shap_train_input = feature_selector.transform(shap_train_input)
    shap_test_input = feature_selector.transform(shap_test_input)

shap_preprocessor = best_fitted_pipeline.named_steps["preprocessor"]
shap_train_transformed = shap_preprocessor.transform(shap_train_input)
shap_test_transformed = shap_preprocessor.transform(shap_test_input)
shap_feature_names = (
    shap_preprocessor.preprocessor_.get_feature_names_out()
)
if (
    shap_train_transformed.shape[1] != len(shap_feature_names)
    or shap_test_transformed.shape[1] != len(shap_feature_names)
):
    raise RuntimeError(
        "SHAP feature names do not match the transformed Train/Test columns."
    )

shap_explainer = shap.LinearExplainer(
    shap_classifier,
    shap_train_transformed
)
shap_values = shap_explainer.shap_values(shap_test_transformed)
if isinstance(shap_values, list):
    if len(shap_values) == 1:
        shap_values = shap_values[0]
    elif len(shap_values) == 2:
        shap_values = shap_values[1]
    else:
        raise ValueError(
            f"Unexpected number of SHAP outputs: {len(shap_values)}."
        )
if shap_values.ndim == 3:
    if shap_values.shape[2] == 2:
        shap_values = shap_values[:, :, 1]
    elif shap_values.shape[2] == 1:
        shap_values = shap_values[:, :, 0]
    else:
        raise ValueError(
            f"Unexpected SHAP output dimensions: {shap_values.shape}."
        )
if shap_values.shape != shap_test_transformed.shape:
    raise RuntimeError(
        "SHAP values do not match the transformed Test matrix dimensions."
    )
if not np.isfinite(shap_values).all():
    raise ValueError("SHAP values contain non-finite values.")

shap_test_features = pd.DataFrame(
    shap_test_transformed,
    columns=shap_feature_names
)
shap_model_slug = best_cv_experiment[0].lower().replace(" ", "_")
shap_feature_set_slug = (
    "original_dt"
    if best_cv_experiment[1] == "Original + DT"
    else "original"
)
shap_summary_path = results_dir / (
    f"shap_summary_beeswarm_{shap_model_slug}_{shap_feature_set_slug}_"
    f"{experiment_timestamp}.png"
)
shap.summary_plot(
    shap_values,
    features=shap_test_features,
    feature_names=shap_feature_names,
    plot_type="dot",
    max_display=len(shap_feature_names),
    color_bar_label="Feature value",
    show=False
)
plt.title(
    f"SHAP Summary - {best_cv_experiment[0]} "
    f"({best_cv_experiment[1]}, positive-class log-odds)"
)
plt.tight_layout()
with shap_summary_path.open("xb") as shap_file:
    plt.savefig(shap_file, format="png", dpi=300, bbox_inches="tight")
plt.show()
print(
    f"Saved SHAP summary for {best_cv_experiment[0]} "
    f"({best_cv_experiment[1]}, CV ROC-AUC "
    f"{best_roc_auc['Mean']:.4f}): {shap_summary_path}"
)