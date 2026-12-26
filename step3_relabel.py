#!/usr/bin/env python3
"""基于 15 分钟生活圈规划学规则重新生成住宅区公平性标签。

输入：
    住宅区_8维特征.csv

输出：
    住宅区_基于导则真实标签.csv

计分规则：
    距离 <= 500 m                     2 分
    500 m < 距离 <= 1000 m            1 分
    距离 > 1000 m                     0 分
    数量 >= 3                         1 分
    数量 < 3                          0 分

四类距离和四类数量合计满分 12 分。
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "住宅区_8维特征.csv"
OUTPUT_FILE = PROJECT_DIR / "住宅区_基于导则真实标签.csv"

DISTANCE_FEATURES = [
    "dist_medical",
    "dist_edu",
    "dist_biz",
    "dist_green",
]
COUNT_FEATURES = [
    "count_medical",
    "count_edu",
    "count_biz",
    "count_green",
]
REQUIRED_FEATURES = DISTANCE_FEATURES + COUNT_FEATURES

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

BASE_COLUMNS = ["住宅区名称", "住宅区类型", "住宅区经度", "住宅区纬度"]
TOTAL_COUNT_COLUMN = "1000m内四类设施总数量"
DETAIL_COLUMNS = [
    "最近医疗设施",
    "医疗设施类型",
    "医疗设施经度",
    "医疗设施纬度",
    "最近教育设施",
    "教育设施类型",
    "教育设施经度",
    "教育设施纬度",
    "最近商业设施",
    "商业设施类型",
    "商业设施经度",
    "商业设施纬度",
    "最近绿地广场设施",
    "绿地广场设施类型",
    "绿地广场设施经度",
    "绿地广场设施纬度",
]

LABEL_NAMES = {
    0: "高剥夺区",
    1: "中等公平区",
    2: "高公平区",
}


def distance_score(distance_m: float) -> int:
    if distance_m <= 500:
        return 2
    if distance_m <= 1000:
        return 1
    return 0


def count_score(count: float) -> int:
    return 1 if count >= 3 else 0


def fairness_label(total_score: int) -> int:
    if 0 <= total_score <= 4:
        return 0
    if 5 <= total_score <= 8:
        return 1
    if 9 <= total_score <= 12:
        return 2
    raise ValueError(f"公平性总分越界：{total_score}")


def parse_number(value: str, column: str, row_number: int) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"第 {row_number} 行字段 {column} 不是有效数字：{value!r}"
        ) from error


def read_source() -> tuple[list[str], list[dict[str, str]]]:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            with INPUT_FILE.open(
                "r", encoding=encoding, newline=""
            ) as input_handle:
                reader = csv.DictReader(input_handle)
                return list(reader.fieldnames or []), list(reader)
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError(f"无法识别输入文件编码：{INPUT_FILE}") from last_error


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"输入文件不存在：{INPUT_FILE}")

    source_fields, source_rows = read_source()
    required_source_columns = [
        *BASE_COLUMNS,
        *SOURCE_COLUMN_MAP.keys(),
        TOTAL_COUNT_COLUMN,
        *DETAIL_COLUMNS,
    ]
    missing_columns = [
        column
        for column in required_source_columns
        if column not in source_fields
    ]
    if missing_columns:
        raise ValueError(f"输入文件缺少字段：{missing_columns}")

    output_fields = [
        *BASE_COLUMNS,
        *REQUIRED_FEATURES,
        TOTAL_COUNT_COLUMN,
        *DETAIL_COLUMNS,
        "fairness_score",
        "fairness_label",
        "fairness_level",
    ]

    label_counts: Counter[int] = Counter()
    output_rows: list[dict[str, str]] = []

    for row_number, source_row in enumerate(source_rows, start=2):
        row = {
            column: source_row[column]
            for column in BASE_COLUMNS
        }
        for source_column, output_column in SOURCE_COLUMN_MAP.items():
            row[output_column] = source_row[source_column]
        row[TOTAL_COUNT_COLUMN] = source_row[TOTAL_COUNT_COLUMN]
        for column in DETAIL_COLUMNS:
            row[column] = source_row[column]

        score = 0

        for column in DISTANCE_FEATURES:
            distance = parse_number(row[column], column, row_number)
            score += distance_score(distance)

        for column in COUNT_FEATURES:
            count = parse_number(row[column], column, row_number)
            score += count_score(count)

        label = fairness_label(score)
        row["fairness_score"] = str(score)
        row["fairness_label"] = str(label)
        row["fairness_level"] = LABEL_NAMES[label]
        label_counts[label] += 1
        output_rows.append(row)

    with OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as output_handle:
        writer = csv.DictWriter(output_handle, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"已生成：{OUTPUT_FILE}")
    print(f"住宅区记录数：{len(output_rows)}")
    print("新标签分布：")
    for label in (0, 1, 2):
        print(f"{label} {LABEL_NAMES[label]}：{label_counts[label]} 个")


if __name__ == "__main__":
    main()
