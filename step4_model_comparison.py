#!/usr/bin/env python3
"""比较三种监督分类模型在导则公平性标签上的表现。

输入：
    住宅区_基于导则真实标签.csv

输出：
    模型对比图.png
    特征重要性.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from matplotlib import font_manager
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "住宅区_基于导则真实标签.csv"
COMPARISON_PNG = PROJECT_DIR / "模型对比图.png"
IMPORTANCE_PNG = PROJECT_DIR / "特征重要性.png"

RANDOM_STATE = 42
TEST_SIZE = 0.20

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
LABEL_COLUMN = "fairness_label"
LABEL_NAMES = {
    0: "高剥夺区",
    1: "中等公平区",
    2: "高公平区",
}

FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")


def read_input() -> pd.DataFrame:
    """兼容 UTF-8 BOM 和现有 CSV 的 GB18030 编码。"""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(INPUT_FILE, encoding=encoding)
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError(f"无法识别输入文件编码：{INPUT_FILE}") from last_error


def build_models() -> dict[str, Pipeline | ImbPipeline]:
    """构建模型；所有模型均在管线内执行 StandardScaler 标准化。"""
    return {
        "逻辑回归": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=5000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "随机森林": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "多层感知机": ImbPipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "smote",
                    SMOTE(
                        sampling_strategy="auto",
                        k_neighbors=5,
                        random_state=RANDOM_STATE,
                    ),
                ),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64, 32),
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
        ),
    }


def plot_model_comparison(metrics: dict[str, dict[str, float]]) -> None:
    model_names = list(metrics)
    x = np.arange(len(model_names))
    width = 0.34
    accuracy = [metrics[name]["accuracy"] for name in model_names]
    macro_f1 = [metrics[name]["macro_f1"] for name in model_names]

    figure, axis = plt.subplots(figsize=(10.5, 6.8))
    figure.patch.set_facecolor("#f7f5ef")
    axis.set_facecolor("#fbfaf6")

    bars_accuracy = axis.bar(
        x - width / 2,
        accuracy,
        width,
        label="Accuracy",
        color="#2a6f97",
        edgecolor="white",
        linewidth=0.8,
    )
    bars_f1 = axis.bar(
        x + width / 2,
        macro_f1,
        width,
        label="Macro-F1",
        color="#e09f3e",
        edgecolor="white",
        linewidth=0.8,
    )

    for bars in (bars_accuracy, bars_f1):
        for bar in bars:
            value = bar.get_height()
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=10,
                color="#263238",
            )

    axis.set_xticks(x)
    axis.set_xticklabels(model_names, fontsize=12)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("测试集得分", fontsize=12)
    axis.set_title(
        "三种监督模型性能对比",
        fontsize=19,
        fontweight="bold",
        color="#1e2d24",
        pad=16,
    )
    axis.text(
        0.0,
        1.015,
        "80% 训练集 / 20% 分层测试集｜StandardScaler｜MLP 使用 SMOTE 平衡训练集",
        transform=axis.transAxes,
        fontsize=10,
        color="#66736b",
        ha="left",
        va="bottom",
    )
    axis.grid(axis="y", color="#d9ded9", linewidth=0.8, alpha=0.75)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, fontsize=10, loc="upper right")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.spines["left"].set_color("#89958d")
    axis.spines["bottom"].set_color("#89958d")

    figure.tight_layout()
    figure.savefig(
        COMPARISON_PNG,
        dpi=300,
        bbox_inches="tight",
        facecolor=figure.get_facecolor(),
    )
    plt.close(figure)


def plot_feature_importance(importances: np.ndarray) -> None:
    order = np.argsort(importances)
    sorted_features = [FEATURE_COLUMNS[index] for index in order]
    sorted_importances = importances[order]

    figure, axis = plt.subplots(figsize=(9.5, 6.8))
    figure.patch.set_facecolor("#f7f5ef")
    axis.set_facecolor("#fbfaf6")

    colors = plt.cm.YlGn(np.linspace(0.35, 0.9, len(sorted_features)))
    bars = axis.barh(
        sorted_features,
        sorted_importances,
        color=colors,
        edgecolor="#37533d",
        linewidth=0.7,
    )
    for bar, value in zip(bars, sorted_importances):
        axis.text(
            value + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=9.5,
            color="#263228",
        )

    axis.set_xlabel("Gini 特征重要性", fontsize=12)
    axis.set_title(
        "随机森林特征重要性",
        fontsize=19,
        fontweight="bold",
        color="#1e2d24",
        pad=16,
    )
    axis.grid(axis="x", color="#d9ded9", linewidth=0.8, alpha=0.75)
    axis.set_axisbelow(True)
    axis.set_xlim(0, max(sorted_importances) * 1.18)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.spines["left"].set_color("#89958d")
    axis.spines["bottom"].set_color("#89958d")

    figure.tight_layout()
    figure.savefig(
        IMPORTANCE_PNG,
        dpi=300,
        bbox_inches="tight",
        facecolor=figure.get_facecolor(),
    )
    plt.close(figure)


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"输入文件不存在：{INPUT_FILE}")

    font_manager.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.family"] = font_manager.FontProperties(
        fname=FONT_PATH
    ).get_name()
    plt.rcParams["axes.unicode_minus"] = False

    data = read_input()
    missing = [
        column
        for column in [*FEATURE_COLUMNS, LABEL_COLUMN]
        if column not in data.columns
    ]
    if missing:
        raise ValueError(f"输入文件缺少字段：{missing}")

    x = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data[LABEL_COLUMN], errors="coerce").astype(int)
    if x.isna().any().any() or y.isna().any():
        raise ValueError("特征或公平性标签中存在空值或非数值。")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    class_values = np.unique(y_train)
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=class_values,
        y=y_train,
    )
    class_weight_map = {
        int(label): float(weight)
        for label, weight in zip(class_values, class_weights)
    }

    models = build_models()
    metrics: dict[str, dict[str, float]] = {}

    print(f"样本总数：{len(x)}")
    print(f"训练集：{len(x_train)}，测试集：{len(x_test)}")
    print("标签分布：")
    for label in (0, 1, 2):
        print(f"  {label} {LABEL_NAMES[label]}：{int((y == label).sum())} 个")
    print("训练集类别权重（balanced）：")
    for label in (0, 1, 2):
        print(
            f"  {label} {LABEL_NAMES[label]}："
            f"{class_weight_map[label]:.6f}"
        )
    print(
        "说明：scikit-learn 1.6.1 的 MLPClassifier 不支持 class_weight "
        "或 fit 的 sample_weight；因此通过 SMOTE 对训练集三类样本做均衡。"
    )

    for model_name, pipeline in models.items():
        pipeline.fit(x_train, y_train)
        prediction = pipeline.predict(x_test)
        accuracy = float(accuracy_score(y_test, prediction))
        macro_f1 = float(
            f1_score(y_test, prediction, average="macro", zero_division=0)
        )
        metrics[model_name] = {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
        }

        print(f"\n{'=' * 68}")
        print(f"{model_name} 测试集结果")
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Macro-F1 : {macro_f1:.4f}")
        print("Classification Report:")
        print(
            classification_report(
                y_test,
                prediction,
                labels=[0, 1, 2],
                target_names=[
                    LABEL_NAMES[0],
                    LABEL_NAMES[1],
                    LABEL_NAMES[2],
                ],
                digits=4,
                zero_division=0,
            )
        )

    plot_model_comparison(metrics)
    random_forest_importance = models["随机森林"].named_steps[
        "model"
    ].feature_importances_
    plot_feature_importance(random_forest_importance)

    print("\n模型测试集汇总：")
    for model_name, model_metrics in metrics.items():
        print(
            f"{model_name}："
            f"Accuracy={model_metrics['accuracy']:.4f}，"
            f"Macro-F1={model_metrics['macro_f1']:.4f}"
        )
    print(f"\n已保存模型对比柱状图：{COMPARISON_PNG}")
    print(f"已保存随机森林特征重要性图：{IMPORTANCE_PNG}")


if __name__ == "__main__":
    main()
