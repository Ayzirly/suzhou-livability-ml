#!/usr/bin/env python3
"""训练并导出苏州市住宅区公平性 MLP 模型及全量预测结果。"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "住宅区_基于导则真实标签.csv"
SCALER_FILE = PROJECT_DIR / "scaler.pkl"
MODEL_FILE = PROJECT_DIR / "mlp_model.pkl"
OUTPUT_FILE = PROJECT_DIR / "final_mlp_data.csv"

RANDOM_STATE = 42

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
OUTPUT_COLUMNS = [
    "住宅区名称",
    "住宅区经度",
    "住宅区纬度",
    *FEATURE_COLUMNS,
    "predicted_label",
    "predicted_probability",
]


def read_input() -> pd.DataFrame:
    """兼容 UTF-8 BOM 与现有 GB18030 CSV。"""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(INPUT_FILE, encoding=encoding)
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError(f"无法识别输入文件编码：{INPUT_FILE}") from last_error


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"输入文件不存在：{INPUT_FILE}")

    data = read_input()
    required_columns = [
        "住宅区名称",
        "住宅区经度",
        "住宅区纬度",
        *FEATURE_COLUMNS,
        LABEL_COLUMN,
    ]
    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]
    if missing:
        raise ValueError(f"输入文件缺少字段：{missing}")

    features = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    labels = pd.to_numeric(data[LABEL_COLUMN], errors="coerce")
    if features.isna().any().any() or labels.isna().any():
        raise ValueError("特征或标签中存在空值或非数值。")

    y = labels.to_numpy(dtype=np.int64)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features)
    joblib.dump(scaler, SCALER_FILE)

    sampler = SMOTE(
        sampling_strategy="auto",
        k_neighbors=5,
        random_state=RANDOM_STATE,
    )
    x_balanced, y_balanced = sampler.fit_resample(x_scaled, y)

    model = MLPClassifier(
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
    )
    model.fit(x_balanced, y_balanced)
    joblib.dump(model, MODEL_FILE)

    # 全量预测始终使用未经重采样、仅标准化后的原始样本来生成。
    predicted_labels = model.predict(x_scaled)
    predicted_probabilities = model.predict_proba(x_scaled)
    max_probabilities = predicted_probabilities.max(axis=1)

    output = data[
        ["住宅区名称", "住宅区经度", "住宅区纬度", *FEATURE_COLUMNS]
    ].copy()
    output["predicted_label"] = predicted_labels.astype(int)
    output["predicted_probability"] = np.round(
        max_probabilities,
        6,
    )
    output = output[OUTPUT_COLUMNS]
    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    full_accuracy = float(np.mean(predicted_labels == y))
    print(f"Scaler 已保存：{SCALER_FILE}")
    print(f"MLP 模型已保存：{MODEL_FILE}")
    print(f"全量预测结果已保存：{OUTPUT_FILE}")
    print(f"原始样本数：{len(data)}")
    print(
        "SMOTE 后训练样本数："
        f"{len(x_balanced)}，类别分布：{np.bincount(y_balanced).tolist()}"
    )
    print(f"全量训练数据准确率（参考）：{full_accuracy:.4f}")


if __name__ == "__main__":
    main()
