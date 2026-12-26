#!/usr/bin/env python3
"""训练并导出 V5 五分类 MLP 模型与全量概率结果。"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "住宅区_终极数据_v5.csv"
SCALER_FILE = PROJECT_DIR / "scaler_v5.pkl"
MODEL_FILE = PROJECT_DIR / "mlp_v5.pkl"
OUTPUT_FILE = PROJECT_DIR / "final_mlp_result_v5.csv"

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
    "count_residential",
]
LABEL_COLUMN = "fairness_label"
LABEL_NAMES = {
    0: "极度剥夺",
    1: "高剥夺",
    2: "中等公平",
    3: "较高公平",
    4: "极高公平",
}


def read_input() -> pd.DataFrame:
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
    missing = [
        column
        for column in [*FEATURE_COLUMNS, LABEL_COLUMN]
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

    probabilities = model.predict_proba(x_scaled)
    predicted_labels = model.predict(x_scaled).astype(int)

    output = data.copy()
    output["predicted_label"] = predicted_labels
    output["predicted_level"] = [
        LABEL_NAMES[int(label)]
        for label in predicted_labels
    ]
    output["predicted_probability"] = np.round(
        probabilities.max(axis=1),
        6,
    )
    for class_index, class_label in enumerate(model.classes_):
        output[f"prob_{int(class_label)}"] = np.round(
            probabilities[:, class_index],
            6,
        )
    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    accuracy = accuracy_score(y, predicted_labels)
    macro_f1 = f1_score(
        y,
        predicted_labels,
        average="macro",
        zero_division=0,
    )
    prediction_counts = output["predicted_label"].value_counts().sort_index()

    print(f"Scaler 已保存：{SCALER_FILE}")
    print(f"MLP 模型已保存：{MODEL_FILE}")
    print(f"全量预测结果已保存：{OUTPUT_FILE}")
    print(f"原始样本数：{len(output)}")
    print(
        "SMOTE 后训练样本数："
        f"{len(x_balanced)}，类别分布：{np.bincount(y_balanced).tolist()}"
    )
    print(f"全量训练数据 Accuracy（参考）：{accuracy:.4f}")
    print(f"全量训练数据 Macro-F1（参考）：{macro_f1:.4f}")
    print(
        "预测标签分布："
        + "，".join(
            f"{label}={int(prediction_counts.get(label, 0))}"
            for label in range(5)
        )
    )


if __name__ == "__main__":
    main()
