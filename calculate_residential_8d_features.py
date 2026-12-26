#!/usr/bin/env python3
"""生成姑苏区住宅区的 8 维设施特征表。

8 个主特征：
1. 最近医疗设施曼哈顿距离
2. 最近教育设施曼哈顿距离
3. 最近商业设施曼哈顿距离
4. 最近绿地广场曼哈顿距离
5. 1000 米内医疗设施数量
6. 1000 米内教育设施数量
7. 1000 米内商业设施数量
8. 1000 米内绿地广场数量

另提供“1000 米内四类设施总数量”作为派生汇总列。
曼哈顿距离采用局部切平面换算：
    d = |Δ经度 × 111320 × cos(平均纬度)| + |Δ纬度 × 110574|
"""

from __future__ import annotations

import csv
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT_DIR = Path(__file__).resolve().parent
RESIDENTIAL_FILE = PROJECT_DIR / "住宅区.csv"
OUTPUT_FILE = PROJECT_DIR / "住宅区_8维特征.csv"
COUNT_RADIUS_M = 1000.0

FACILITY_CONFIG = {
    "医疗": PROJECT_DIR / "医疗设施.csv",
    "教育": PROJECT_DIR / "教育设施.csv",
    "商业": PROJECT_DIR / "商业设施.csv",
    "绿地广场": PROJECT_DIR / "绿地广场.csv",
}

METERS_PER_DEGREE_LAT = 110_574.0
METERS_PER_DEGREE_LON_AT_EQUATOR = 111_320.0


@dataclass(frozen=True)
class Facility:
    name: str
    facility_type: str
    lon: float
    lat: float


@dataclass(frozen=True)
class Residence:
    name: str
    residence_type: str
    lon: float
    lat: float


def read_facilities(path: Path) -> list[Facility]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return [
            Facility(
                name=row["名称"].strip(),
                facility_type=row["类型"].strip(),
                lon=float(row["经度"]),
                lat=float(row["纬度"]),
            )
            for row in reader
        ]


def read_residences(path: Path) -> list[Residence]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return [
            Residence(
                name=row["名称"].strip(),
                residence_type=row["类型"].strip(),
                lon=float(row["经度"]),
                lat=float(row["纬度"]),
            )
            for row in reader
        ]


def manhattan_distance_m(
    lon1: float,
    lat1: float,
    lon2: float,
    lat2: float,
) -> float:
    """返回两点在局部切平面上的 L1 曼哈顿距离，单位为米。"""
    mean_lat = math.radians((lat1 + lat2) / 2)
    lon_meters_per_degree = (
        METERS_PER_DEGREE_LON_AT_EQUATOR * math.cos(mean_lat)
    )
    east_west_m = abs(lon2 - lon1) * lon_meters_per_degree
    north_south_m = abs(lat2 - lat1) * METERS_PER_DEGREE_LAT
    return east_west_m + north_south_m


def summarize_facilities(
    residence: Residence,
    facilities: Iterable[Facility],
) -> tuple[Facility, float, int]:
    """返回最近设施、最近距离及 1000 米内设施数量。"""
    nearest_facility: Facility | None = None
    nearest_distance = math.inf
    facility_count = 0

    for facility in facilities:
        distance = manhattan_distance_m(
            residence.lon,
            residence.lat,
            facility.lon,
            facility.lat,
        )
        if distance < COUNT_RADIUS_M:
            facility_count += 1
        if (distance, facility.name) < (
            nearest_distance,
            nearest_facility.name if nearest_facility else "",
        ):
            nearest_facility = facility
            nearest_distance = distance

    if nearest_facility is None:
        raise ValueError(f"{residence.name} 没有可匹配的设施")

    return nearest_facility, nearest_distance, facility_count


def build_feature_rows(
    residences: list[Residence],
    facilities_by_category: dict[str, list[Facility]],
) -> tuple[list[dict[str, str]], dict[str, list[float]]]:
    rows: list[dict[str, str]] = []
    distances_by_category: dict[str, list[float]] = {
        category: [] for category in FACILITY_CONFIG
    }
    counts_by_category: dict[str, list[int]] = {
        category: [] for category in FACILITY_CONFIG
    }
    total_counts: list[int] = []

    for residence in residences:
        category_results: dict[str, tuple[Facility, float, int]] = {}
        for category, facilities in facilities_by_category.items():
            result = summarize_facilities(residence, facilities)
            category_results[category] = result
            distances_by_category[category].append(result[1])
            counts_by_category[category].append(result[2])

        total_count = sum(result[2] for result in category_results.values())
        total_counts.append(total_count)

        output_row = {
            "住宅区名称": residence.name,
            "住宅区类型": residence.residence_type,
            "住宅区经度": f"{residence.lon:.6f}",
            "住宅区纬度": f"{residence.lat:.6f}",
            "医疗曼哈顿距离_m": f"{category_results['医疗'][1]:.2f}",
            "教育曼哈顿距离_m": f"{category_results['教育'][1]:.2f}",
            "商业曼哈顿距离_m": f"{category_results['商业'][1]:.2f}",
            "绿地广场曼哈顿距离_m": f"{category_results['绿地广场'][1]:.2f}",
            "1000m内医疗设施数量": str(category_results["医疗"][2]),
            "1000m内教育设施数量": str(category_results["教育"][2]),
            "1000m内商业设施数量": str(category_results["商业"][2]),
            "1000m内绿地广场数量": str(category_results["绿地广场"][2]),
            "1000m内四类设施总数量": str(total_count),
        }

        for category, (facility, _distance, _count) in category_results.items():
            output_row.update(
                {
                    f"最近{category}设施": facility.name,
                    f"{category}设施类型": facility.facility_type,
                    f"{category}设施经度": f"{facility.lon:.6f}",
                    f"{category}设施纬度": f"{facility.lat:.6f}",
                }
            )

        rows.append(output_row)

    summary = {
        f"{category}_距离": distances_by_category[category]
        for category in FACILITY_CONFIG
    }
    summary.update(
        {
            f"{category}_数量": counts_by_category[category]
            for category in FACILITY_CONFIG
        }
    )
    summary["总数量"] = total_counts
    return rows, summary


def main() -> None:
    residences = read_residences(RESIDENTIAL_FILE)
    facilities_by_category = {
        category: read_facilities(path)
        for category, path in FACILITY_CONFIG.items()
    }

    rows, summary = build_feature_rows(residences, facilities_by_category)

    fieldnames = [
        "住宅区名称",
        "住宅区类型",
        "住宅区经度",
        "住宅区纬度",
        "医疗曼哈顿距离_m",
        "教育曼哈顿距离_m",
        "商业曼哈顿距离_m",
        "绿地广场曼哈顿距离_m",
        "1000m内医疗设施数量",
        "1000m内教育设施数量",
        "1000m内商业设施数量",
        "1000m内绿地广场数量",
        "1000m内四类设施总数量",
    ]
    for category in FACILITY_CONFIG:
        fieldnames.extend(
            [
                f"最近{category}设施",
                f"{category}设施类型",
                f"{category}设施经度",
                f"{category}设施纬度",
            ]
        )

    with OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"已生成：{OUTPUT_FILE}")
    print(f"住宅区记录：{len(rows)}")
    print(f"计数半径：{COUNT_RADIUS_M:.0f} m（曼哈顿距离）")
    for name, values in summary.items():
        print(
            f"{name}：最小={min(values):.2f}，"
            f"中位数={statistics.median(values):.2f}，"
            f"平均={statistics.mean(values):.2f}，"
            f"最大={max(values):.2f}"
        )


if __name__ == "__main__":
    main()
