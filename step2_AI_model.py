#!/usr/bin/env python3
"""姑苏区住宅区设施公平性：K-Means 伪标签 + MLP 监督学习。

输入：
    住宅区_8维特征.csv

8 个输入特征：
    dist_medical, dist_edu, dist_biz, dist_green,
    count_medical, count_edu, count_biz, count_green

标签：
    K-Means(k=3) 生成聚类，再按综合公平性得分从低到高映射为
    0=高剥夺区、1=中等公平区、2=高公平区。

综合公平性得分：
    对 8 个特征标准化后，
    score = 四个数量特征的均值 - 四个距离特征的均值

输出：
    住宅区_公平性监督分类结果.csv
    step2_AI_model_metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "住宅区_8维特征.csv"
OUTPUT_FILE = PROJECT_DIR / "住宅区_公平性监督分类结果.csv"
METRICS_FILE = PROJECT_DIR / "step2_AI_model_metrics.json"

RANDOM_STATE = 42
N_CLUSTERS = 3
TEST_SIZE = 0.25

FEATURE_COLUMNS = [
    "dist_medical",
    "dist_edu",
    "dist_biz",
    "dist_green",
    "count_medical",
    "count_edu",
    "count_biz",
    "count_green",
]

SOURCE_COLUMN_MAP = {
    "医疗曼哈顿距离_m": "dist_medical",
    "教育曼哈顿距离_m": "dist_edu",
    "商业曼哈顿距离_m": "dist_biz",
    "绿地广场曼哈顿距离_m": "dist_green",
    "1000m内医疗设施数量": "count_medical",
    "1000m内教育设施数量": "count_edu",
    "1000m内商业设施数量": "count_biz",
    "1000m内绿地广场数量": "count_green",
}

LABEL_NAMES = {
    0: "高剥夺区",
    1: "中等公平区",
    2: "高公平区",
}
LABEL_ORDER = [0, 1, 2]


def build_mlp_pipeline() -> Pipeline:
    """构建标准化 + 多层感知机分类器。"""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    batch_size=32,
                    learning_rate_init=1e-3,
                    max_iter=3000,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=50,
                    shuffle=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def load_features() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"输入文件不存在：{INPUT_FILE}")

    source = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    missing_columns = [
        column
        for column in SOURCE_COLUMN_MAP
        if column not in source.columns
    ]
    if missing_columns:
        raise ValueError(f"输入文件缺少字段：{missing_columns}")

    metadata_columns = ["住宅区名称", "住宅区类型", "住宅区经度", "住宅区纬度"]
    missing_metadata = [
        column
        for column in metadata_columns
        if column not in source.columns
    ]
    if missing_metadata:
        raise ValueError(f"输入文件缺少基础字段：{missing_metadata}")

    metadata = source[metadata_columns].copy()
    features = source[list(SOURCE_COLUMN_MAP)].rename(columns=SOURCE_COLUMN_MAP)
    features = features[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")

    if features.isna().any().any():
        bad_columns = features.columns[features.isna().any()].tolist()
        raise ValueError(f"以下特征存在空值或非数值：{bad_columns}")

    x = features.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("特征矩阵中存在无穷值或非有限值。")

    return metadata, features, x


def generate_kmeans_labels(
    x: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[int, int],
    pd.DataFrame,
    float,
]:
    """标准化特征，执行 K-Means，并按公平性得分映射为 0/1/2。"""
    scaler = StandardScaler()
    z = scaler.fit_transform(x)

    model = KMeans(
        n_clusters=N_CLUSTERS,
        n_init=50,
        random_state=RANDOM_STATE,
        algorithm="lloyd",
    )
    clusters = model.fit_predict(z)

    count_z_mean = z[:, 4:8].mean(axis=1)
    distance_z_mean = z[:, 0:4].mean(axis=1)
    fairness_score = count_z_mean - distance_z_mean

    cluster_scores = (
        pd.Series(fairness_score, name="fairness_score")
        .groupby(clusters)
        .mean()
        .sort_values()
    )
    cluster_to_label = {
        int(cluster): label
        for label, cluster in enumerate(cluster_scores.index.tolist())
    }
    labels = np.array(
        [cluster_to_label[int(cluster)] for cluster in clusters],
        dtype=int,
    )

    cluster_summary = (
        pd.DataFrame(
            {
                "kmeans_cluster": clusters,
                "fairness_label": labels,
                "fairness_score": fairness_score,
            }
        )
        .groupby("kmeans_cluster", as_index=False)
        .agg(
            fairness_label=("fairness_label", "first"),
            sample_count=("fairness_label", "size"),
            fairness_score_mean=("fairness_score", "mean"),
        )
        .sort_values("fairness_label")
    )

    return (
        clusters,
        labels,
        fairness_score,
        cluster_to_label,
        cluster_summary,
        float(model.inertia_),
    )


def train_and_evaluate_mlp(
    x: np.ndarray,
    labels: np.ndarray,
) -> tuple[
    Pipeline,
    Pipeline,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict,
]:
    """用分层训练/测试集评估，并在全部样本上拟合最终模型。"""
    indices = np.arange(len(x))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    evaluation_model = build_mlp_pipeline()
    evaluation_model.fit(x[train_indices], labels[train_indices])
    train_prediction = evaluation_model.predict(x[train_indices])
    test_prediction = evaluation_model.predict(x[test_indices])

    test_metrics = {
        "accuracy": float(accuracy_score(labels[test_indices], test_prediction)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels[test_indices], test_prediction)
        ),
        "precision_macro": float(
            precision_score(
                labels[test_indices],
                test_prediction,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                labels[test_indices],
                test_prediction,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                labels[test_indices],
                test_prediction,
                average="macro",
                zero_division=0,
            )
        ),
    }

    final_model = build_mlp_pipeline()
    final_model.fit(x, labels)
    full_prediction = final_model.predict(x)
    full_probability = final_model.predict_proba(x)

    return (
        evaluation_model,
        final_model,
        train_indices,
        test_indices,
        train_prediction,
        test_prediction,
        full_prediction,
        full_probability,
        test_metrics,
    )


def evaluate_cross_validation(x: np.ndarray, labels: np.ndarray) -> dict:
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    scores = cross_validate(
        build_mlp_pipeline(),
        x,
        labels,
        cv=cross_validation,
        scoring={
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "f1_macro": "f1_macro",
        },
    )
    return {
        metric: {
            "mean": float(np.mean(scores[f"test_{metric}"])),
            "std": float(np.std(scores[f"test_{metric}"])),
        }
        for metric in ("accuracy", "balanced_accuracy", "f1_macro")
    }


def main() -> None:
    metadata, features, x = load_features()

    (
        clusters,
        labels,
        fairness_score,
        cluster_to_label,
        cluster_summary,
        kmeans_inertia,
    ) = generate_kmeans_labels(x)

    (
        evaluation_model,
        final_model,
        train_indices,
        test_indices,
        train_prediction,
        test_prediction,
        full_prediction,
        full_probability,
        test_metrics,
    ) = train_and_evaluate_mlp(x, labels)

    class_counts = pd.Series(labels).value_counts().sort_index()
    if set(class_counts.index.tolist()) != set(LABEL_ORDER):
        raise ValueError("K-Means 映射后未形成完整的 0/1/2 三类标签。")

    feature_means_by_label = (
        features.assign(fairness_label=labels)
        .groupby("fairness_label")[FEATURE_COLUMNS]
        .mean()
        .reset_index()
    )

    cv_metrics = evaluate_cross_validation(x, labels)

    scaled_for_silhouette = StandardScaler().fit_transform(x)
    silhouette = float(
        silhouette_score(scaled_for_silhouette, clusters, random_state=RANDOM_STATE)
    )

    result = metadata.copy()
    for column in FEATURE_COLUMNS:
        result[column] = features[column]

    result["kmeans_cluster"] = clusters
    result["fairness_score"] = np.round(fairness_score, 6)
    result["fairness_label"] = labels
    result["fairness_level"] = [
        LABEL_NAMES[int(label)] for label in labels
    ]
    result["mlp_predicted_label"] = full_prediction
    result["mlp_predicted_level"] = [
        LABEL_NAMES[int(label)] for label in full_prediction
    ]
    class_positions = {
        int(label): index
        for index, label in enumerate(final_model.named_steps["mlp"].classes_)
    }
    result["prob_高剥夺区"] = np.round(
        full_probability[:, class_positions[0]], 6
    )
    result["prob_中等公平区"] = np.round(
        full_probability[:, class_positions[1]], 6
    )
    result["prob_高公平区"] = np.round(
        full_probability[:, class_positions[2]], 6
    )
    result["mlp_confidence"] = np.round(
        np.max(full_probability, axis=1),
        6,
    )
    result["mlp_agrees_with_kmeans"] = [
        int(prediction == label)
        for prediction, label in zip(full_prediction, labels)
    ]

    result["dataset_split"] = "train"
    result.loc[test_indices, "dataset_split"] = "test"
    heldout_prediction = pd.Series(pd.NA, index=result.index, dtype="Int64")
    heldout_prediction.loc[test_indices] = test_prediction
    result["heldout_evaluation_prediction"] = heldout_prediction

    result.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    report = classification_report(
        labels[test_indices],
        test_prediction,
        labels=LABEL_ORDER,
        target_names=[LABEL_NAMES[label] for label in LABEL_ORDER],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        labels[test_indices],
        test_prediction,
        labels=LABEL_ORDER,
    )

    metrics = {
        "random_state": RANDOM_STATE,
        "n_samples": int(len(x)),
        "feature_columns": FEATURE_COLUMNS,
        "kmeans": {
            "n_clusters": N_CLUSTERS,
            "inertia": kmeans_inertia,
            "silhouette_score": silhouette,
            "cluster_to_label": {str(key): value for key, value in cluster_to_label.items()},
            "cluster_summary": cluster_summary.to_dict(orient="records"),
            "feature_means_by_label": feature_means_by_label.to_dict(orient="records"),
            "class_counts": {str(key): int(value) for key, value in class_counts.items()},
        },
        "mlp": {
            "test_size": TEST_SIZE,
            "train_samples": int(len(train_indices)),
            "test_samples": int(len(test_indices)),
            "train_accuracy": float(
                accuracy_score(labels[train_indices], train_prediction)
            ),
            "test_metrics": test_metrics,
            "confusion_matrix": matrix.tolist(),
            "classification_report": report,
            "stratified_5fold_cv": cv_metrics,
            "final_model_iterations": int(final_model.named_steps["mlp"].n_iter_),
            "final_model_loss": float(final_model.named_steps["mlp"].loss_),
        },
        "evaluation_note": (
            "标签由 K-Means 生成，测试集指标衡量 MLP 对伪标签的复现能力，"
            "不等同于基于真实公平性标签的外部验证。"
        ),
    }
    with METRICS_FILE.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2, default=float)

    print(f"已生成分类结果：{OUTPUT_FILE}")
    print(f"已生成评估指标：{METRICS_FILE}")
    print(f"样本数：{len(x)}（训练 {len(train_indices)}，测试 {len(test_indices)}）")
    print("K-Means 聚类映射：", cluster_to_label)
    print(
        "标签分布：",
        {LABEL_NAMES[key]: int(value) for key, value in class_counts.items()},
    )
    print(
        "MLP 测试集："
        f"Accuracy={test_metrics['accuracy']:.4f}, "
        f"Balanced Accuracy={test_metrics['balanced_accuracy']:.4f}, "
        f"Macro-F1={test_metrics['f1_macro']:.4f}"
    )
    print(
        "5 折交叉验证："
        f"Accuracy={cv_metrics['accuracy']['mean']:.4f}"
        f"±{cv_metrics['accuracy']['std']:.4f}, "
        f"Macro-F1={cv_metrics['f1_macro']['mean']:.4f}"
        f"±{cv_metrics['f1_macro']['std']:.4f}"
    )
    print("测试集混淆矩阵：")
    print(matrix)


if __name__ == "__main__":
    main()
