#!/usr/bin/env python3
"""构建含住宅拥挤度代理特征与 12 分制重构标签的最终数据集。

输入：
    住宅区_8维特征.csv

输出：
    住宅区_最终特征_v2.csv

新增特征：
    count_residential

拥挤度代理定义：
    以住宅区坐标为中心，统计 1000 米曼哈顿距离内其他住宅区的数量。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "住宅区_8维特征.csv"
OUTPUT_FILE = PROJECT_DIR / "住宅区_最终特征_v2.csv"

SAMPLE_RADIUS_M = 1000.0

SOURCE_DISTANCE_COLUMNS = [
    "医疗曼哈顿距离_m",
    "教育曼哈顿距离_m",
    "商业曼哈顿距离_m",
    "绿地广场曼哈顿距离_m",
]
SOURCE_COUNT_COLUMNS = [
    "1000m内医疗设施数量",
    "1000m内教育设施数量",
    "1000m内商业设施数量",
    "1000m内绿地广场数量",
]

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

LABEL_NAMES = {
    0: "高剥夺区",
    1: "中等公平区",
    2: "高公平区",
}


def read_input() -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(INPUT_FILE, encoding=encoding)
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError(f"无法识别输入文件编码：{INPUT_FILE}") from last_error


def count_nearby_residences(
    longitude: np.ndarray,
    latitude: np.ndarray,
) -> np.ndarray:
    """统计每个点 1000 米曼哈顿距离内的其他住宅区数量。"""
    middle_latitude = math.radians(float(np.mean(latitude)))
    x_m = longitude * 111_320.0 * math.cos(middle_latitude)
    y_m = latitude * 110_574.0

    counts = np.zeros(len(longitude), dtype=np.int32)
    for index in range(len(longitude)):
        distance = (
            np.abs(x_m - x_m[index])
            + np.abs(y_m - y_m[index])
        )
        # 距离为零的一项一定是当前住宅区自身。
        counts[index] = int(
            np.count_nonzero(distance <= SAMPLE_RADIUS_M) - 1
        )
    return counts


def base_score(
    distances: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    distance_scores = np.select(
        [
            distances <= 500,
            distances <= 1000,
        ],
        [
            2,
            1,
        ],
        default=0,
    )
    count_scores = (counts >= 3).astype(np.int8)
    return distance_scores.sum(axis=1) + count_scores.sum(axis=1)


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"输入文件不存在：{INPUT_FILE}")

    data = read_input()
    required_columns = [
        "住宅区名称",
        "住宅区类型",
        "住宅区经度",
        "住宅区纬度",
        *SOURCE_DISTANCE_COLUMNS,
        *SOURCE_COUNT_COLUMNS,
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
        *SOURCE_DISTANCE_COLUMNS,
        *SOURCE_COUNT_COLUMNS,
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[numeric_columns].isna().any().any():
        raise ValueError("坐标、距离或设施数量中存在空值或非数值。")

    longitude = data["住宅区经度"].to_numpy(dtype=float)
    latitude = data["住宅区纬度"].to_numpy(dtype=float)
    count_residential = count_nearby_residences(longitude, latitude)

    distances = data[SOURCE_DISTANCE_COLUMNS].to_numpy(dtype=float)
    facility_counts = data[SOURCE_COUNT_COLUMNS].to_numpy(dtype=float)
    base = base_score(distances, facility_counts)

    crowding_penalty = np.select(
        [
            count_residential > 20,
            count_residential >= 10,
        ],
        [
            4,
            2,
        ],
        default=0,
    ).astype(np.int16)
    final_score = np.maximum(0, base - crowding_penalty)
    fairness_label = np.select(
        [
            final_score <= 4,
            final_score <= 8,
        ],
        [
            0,
            1,
        ],
        default=2,
    ).astype(np.int8)

    output = pd.DataFrame(
        {
            "住宅区名称": data["住宅区名称"],
            "住宅区类型": data["住宅区类型"],
            "住宅区经度": data["住宅区经度"],
            "住宅区纬度": data["住宅区纬度"],
            "dist_medical": data["医疗曼哈顿距离_m"],
            "dist_edu": data["教育曼哈顿距离_m"],
            "dist_biz": data["商业曼哈顿距离_m"],
            "dist_green": data["绿地广场曼哈顿距离_m"],
            "count_medical": data["1000m内医疗设施数量"],
            "count_edu": data["1000m内教育设施数量"],
            "count_biz": data["1000m内商业设施数量"],
            "count_green": data["1000m内绿地广场数量"],
            "count_residential": count_residential,
            "base_fairness_score": base,
            "crowding_penalty": crowding_penalty,
            "fairness_score": final_score,
            "fairness_label": fairness_label,
            "fairness_level": [
                LABEL_NAMES[int(label)]
                for label in fairness_label
            ],
        }
    )
    output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    label_counts = output["fairness_label"].value_counts().sort_index()
    print(f"已生成：{OUTPUT_FILE}")
    print(f"住宅区记录数：{len(output)}")
    print(
        "count_residential："
        f"最小={count_residential.min()}，"
        f"中位数={np.median(count_residential):.1f}，"
        f"平均={count_residential.mean():.2f}，"
        f"最大={count_residential.max()}"
    )
    print("新标签分布：")
    for label in (0, 1, 2):
        print(
            f"{label} {LABEL_NAMES[label]}："
            f"{int(label_counts.get(label, 0))} 个"
        )


if __name__ == "__main__":
    main()
