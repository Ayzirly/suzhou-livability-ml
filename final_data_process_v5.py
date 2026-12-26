#!/usr/bin/env python3
"""构建 V5 设施可达性得分与五级公平性标签。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "住宅区_最终特征_v2.csv"
OUTPUT_FILE = PROJECT_DIR / "住宅区_终极数据_v5.csv"

DISTANCE_COLUMNS = [
    "dist_medical",
    "dist_edu",
    "dist_biz",
    "dist_green",
]
COUNT_COLUMNS = [
    "count_medical",
    "count_edu",
    "count_biz",
    "count_green",
]
FEATURE_COLUMNS = [*DISTANCE_COLUMNS, *COUNT_COLUMNS, "count_residential"]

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


def label_from_score(score: np.ndarray) -> np.ndarray:
    return np.select(
        [
            score <= 2,
            score <= 5,
            score <= 8,
            score <= 10,
        ],
        [
            0,
            1,
            2,
            3,
        ],
        default=4,
    ).astype(np.int8)


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"输入文件不存在：{INPUT_FILE}")

    data = read_input()
    required_columns = [
        "住宅区名称",
        "住宅区类型",
        "住宅区经度",
        "住宅区纬度",
        *FEATURE_COLUMNS,
    ]
    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]
    if missing:
        raise ValueError(f"输入文件缺少字段：{missing}")

    numeric_columns = [
        "住宅区经度",
        "住宅区纬度",
        *FEATURE_COLUMNS,
    ]
    features = data[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any():
        raise ValueError("坐标或 9 维特征中存在空值或非数值。")

    distance_values = features[DISTANCE_COLUMNS].to_numpy(dtype=float)
    quantity_values = features[COUNT_COLUMNS].to_numpy(dtype=float)

    distance_points = np.select(
        [
            distance_values <= 1000,
            distance_values <= 3000,
        ],
        [
            2,
            1,
        ],
        default=0,
    ).sum(axis=1)
    quantity_points = (quantity_values >= 3).astype(np.int8).sum(axis=1)
    distance_score = distance_points.astype(np.int8)
    quantity_score = quantity_points.astype(np.int8)

    crowding_penalty = np.where(
        features["count_residential"].to_numpy(dtype=float) > 50,
        2,
        0,
    ).astype(np.int8)
    fairness_score = np.clip(
        distance_score + quantity_score - crowding_penalty,
        0,
        12,
    ).astype(np.int8)
    fairness_label = label_from_score(fairness_score)

    output = pd.DataFrame(
        {
            "住宅区名称": data["住宅区名称"],
            "住宅区类型": data["住宅区类型"],
            "住宅区经度": features["住宅区经度"],
            "住宅区纬度": features["住宅区纬度"],
            **{
                column: features[column]
                for column in FEATURE_COLUMNS
            },
            "distance_score": distance_score,
            "quantity_score": quantity_score,
            "crowding_penalty": crowding_penalty,
            "fairness_score": fairness_score,
            "fairness_label": fairness_label,
            "fairness_level": [
                LABEL_NAMES[int(label)]
                for label in fairness_label
            ],
        }
    )
    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    counts = output["fairness_label"].value_counts().sort_index()
    print(f"已生成：{OUTPUT_FILE}")
    print(f"住宅区记录数：{len(output)}")
    print(
        f"最终得分范围：{int(fairness_score.min())}～"
        f"{int(fairness_score.max())}"
    )
    print("五级标签分布：")
    for label in range(5):
        print(
            f"{label} {LABEL_NAMES[label]}："
            f"{int(counts.get(label, 0))} 个"
        )


if __name__ == "__main__":
    main()
