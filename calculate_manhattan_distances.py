#!/usr/bin/env python3
"""计算姑苏区住宅区到四类最近设施的曼哈顿距离。

曼哈顿距离按东西向与南北向距离之和计算：
    d = |Δx| + |Δy|

其中经纬度先在姑苏区局部等距平面上换算为米。该方法适用于本数据
约十余公里范围内的设施邻近性分析，不等同于道路导航距离。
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
OUTPUT_FILE = PROJECT_DIR / "住宅区_最近设施曼哈顿距离.csv"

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


def nearest_facility(
    residence: Residence,
    facilities: Iterable[Facility],
) -> tuple[Facility, float]:
    candidates = [
        (
            manhattan_distance_m(
                residence.lon,
                residence.lat,
                facility.lon,
                facility.lat,
            ),
            facility,
        )
        for facility in facilities
    ]
    if not candidates:
        raise ValueError(f"{residence.name} 没有可匹配的设施")
    distance, facility = min(candidates, key=lambda item: (item[0], item[1].name))
    return facility, distance


def build_output_rows(
    residences: list[Residence],
    facilities_by_category: dict[str, list[Facility]],
) -> tuple[list[dict[str, str]], dict[str, list[float]]]:
    rows: list[dict[str, str]] = []
    distances_by_category: dict[str, list[float]] = {
        category: [] for category in FACILITY_CONFIG
    }

    for residence in residences:
        output_row = {
            "住宅区名称": residence.name,
            "住宅区类型": residence.residence_type,
            "住宅区经度": f"{residence.lon:.6f}",
            "住宅区纬度": f"{residence.lat:.6f}",
        }

        for category, facilities in facilities_by_category.items():
            facility, distance = nearest_facility(residence, facilities)
            distances_by_category[category].append(distance)
            output_row.update(
                {
                    f"最近{category}设施": facility.name,
                    f"{category}设施类型": facility.facility_type,
                    f"{category}设施经度": f"{facility.lon:.6f}",
                    f"{category}设施纬度": f"{facility.lat:.6f}",
                    f"{category}曼哈顿距离_m": f"{distance:.2f}",
                }
            )

        rows.append(output_row)

    return rows, distances_by_category


def main() -> None:
    residences = read_residences(RESIDENTIAL_FILE)
    facilities_by_category = {
        category: read_facilities(path)
        for category, path in FACILITY_CONFIG.items()
    }

    rows, distances_by_category = build_output_rows(
        residences,
        facilities_by_category,
    )

    fieldnames = [
        "住宅区名称",
        "住宅区类型",
        "住宅区经度",
        "住宅区纬度",
    ]
    for category in FACILITY_CONFIG:
        fieldnames.extend(
            [
                f"最近{category}设施",
                f"{category}设施类型",
                f"{category}设施经度",
                f"{category}设施纬度",
                f"{category}曼哈顿距离_m",
            ]
        )

    with OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"已生成：{OUTPUT_FILE}")
    print(f"住宅区记录：{len(rows)}")
    for category, distances in distances_by_category.items():
        print(
            f"{category}：最近={min(distances):.2f} m，"
            f"中位数={statistics.median(distances):.2f} m，"
            f"平均={statistics.mean(distances):.2f} m，"
            f"最远={max(distances):.2f} m"
        )


if __name__ == "__main__":
    main()
