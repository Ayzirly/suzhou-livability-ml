import csv
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUTS = {
    "residential": ROOT / "住宅区.csv",
    "medical": ROOT / "医疗设施.csv",
    "education": ROOT / "教育设施.csv",
    "commercial": ROOT / "商业设施.csv",
    "green": ROOT / "绿地广场.csv",
}


def load_json(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return json.load(f)


def stitch_boundary_rings(members):
    segments = []
    for member in members:
        if member.get("type") != "way" or member.get("role") != "outer":
            continue
        geometry = member.get("geometry") or []
        segment = [(point["lon"], point["lat"]) for point in geometry]
        if len(segment) >= 2:
            segments.append(segment)

    rings = []
    while segments:
        ring = segments.pop(0)
        while ring[0] != ring[-1]:
            endpoint = ring[-1]
            match = None
            reverse = False
            for index, segment in enumerate(segments):
                if segment[0] == endpoint:
                    match = index
                    break
                if segment[-1] == endpoint:
                    match = index
                    reverse = True
                    break
            if match is None:
                break
            segment = segments.pop(match)
            if reverse:
                segment = list(reversed(segment))
            ring.extend(segment[1:])
        rings.append(ring)
    return rings


city_relation = load_json("raw_suzhou_boundary.json")["elements"][0]
outer_rings = stitch_boundary_rings(
    [member for member in city_relation["members"] if member.get("role") == "outer"]
)
inner_rings = stitch_boundary_rings(
    [member for member in city_relation["members"] if member.get("role") == "inner"]
)


def inside_polygon(point, polygon):
    x, y = point
    result = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y):
            crossing = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing:
                result = not result
    return result


def inside(point):
    return (
        any(inside_polygon(point, polygon) for polygon in outer_rings)
        and not any(inside_polygon(point, polygon) for polygon in inner_rings)
    )


def element_point(item):
    if item["type"] == "node":
        return item["lon"], item["lat"]
    center = item.get("center")
    if center:
        return center["lon"], center["lat"]
    return None


def element_name(tags):
    for key in ("name:zh", "name", "name:zh-Hans", "addr:housename"):
        value = tags.get(key, "").strip()
        if value:
            return value
    return ""


def normalized_name(name):
    return re.sub(r"\s+", "", name).replace("（", "(").replace("）", ")")


def polygon_area_ha(coords):
    if len(coords) < 3:
        return 0.0
    lat0 = sum(lat for lon, lat in coords) / len(coords)
    x_scale = 111_320 * math.cos(math.radians(lat0))
    y_scale = 110_570
    xy = [(lon * x_scale, lat * y_scale) for lon, lat in coords]
    area = 0.0
    for (x1, y1), (x2, y2) in zip(xy, xy[1:] + xy[:1]):
        area += x1 * y2 - x2 * y1
    return abs(area) / 2 / 10_000


def gcj02_to_wgs84(lon, lat):
    x_pi = math.pi * 3000 / 180
    a = 6378245.0
    ee = 0.00669342162296594323

    def transform_lat(x, y):
        ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
        ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
        ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
        return ret

    def transform_lon(x, y):
        ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
        ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
        ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
        return ret

    wgs_lon, wgs_lat = lon, lat
    for _ in range(2):
        dlat = transform_lat(wgs_lon - 105.0, wgs_lat - 35.0)
        dlon = transform_lon(wgs_lon - 105.0, wgs_lat - 35.0)
        rad_lat = wgs_lat / 180.0 * math.pi
        magic = math.sin(rad_lat)
        magic = 1 - ee * magic * magic
        sqrt_magic = math.sqrt(magic)
        dlat = (dlat * 180.0) / ((a * (1 - ee)) / (magic * sqrt_magic) * math.pi)
        dlon = (dlon * 180.0) / (a / sqrt_magic * math.cos(rad_lat) * math.pi)
        wgs_lat = lat - dlat
        wgs_lon = lon - dlon
    return wgs_lon, wgs_lat


green_areas = {}
for item in load_json("raw_suzhou_green_bounds.json")["elements"]:
    geometry = item.get("geometry") or []
    if geometry:
        coords = [(point["lon"], point["lat"]) for point in geometry]
        green_areas[(item["type"], item["id"])] = polygon_area_ha(coords)
    elif item.get("bounds"):
        bounds = item["bounds"]
        middle_lat = (bounds["minlat"] + bounds["maxlat"]) / 2
        width_m = (
            (bounds["maxlon"] - bounds["minlon"])
            * 111_320
            * math.cos(math.radians(middle_lat))
        )
        height_m = (
            (bounds["maxlat"] - bounds["minlat"])
            * 110_570
        )
        green_areas[(item["type"], item["id"])] = (
            width_m * height_m / 10_000
        )


def medical_type(name, tags):
    if "社区卫生服务中心" in name or "卫生院" in name:
        return "社区卫生服务中心"
    if "门诊部" in name or "诊所" in name:
        return "诊所"
    if (
        tags.get("amenity") in {"clinic", "doctors"}
        or tags.get("healthcare") in {"clinic", "doctor", "centre"}
    ):
        return "诊所"
    specialty = tags.get("healthcare:speciality", "")
    specialty_words = (
        "口腔",
        "儿童",
        "眼科",
        "眼视光",
        "肿瘤",
        "精神",
        "中医",
        "妇产",
        "口腔",
        "皮肤",
    )
    if specialty or any(word in name for word in specialty_words):
        return "专科医院"
    return "综合医院"


def education_type(name, tags):
    if any(
        word in name
        for word in (
            "老年",
            "教师发展",
            "预科",
            "青少年活动中心",
            "开放大学",
            "职工大学",
            "函授",
        )
    ):
        return ""
    if tags.get("amenity") in {"college", "university"}:
        if any(
            word in name
            for word in ("职业技术", "技师学院", "职业学院", "高等幼儿师范")
        ):
            return "职业技术学院"
        return "高等院校"
    if any(
        word in name
        for word in ("职业技术学院", "技师学院", "高等职业技术学校")
    ):
        return "职业技术学院"
    if "培智学校" in name:
        return "特殊教育学校"
    if tags.get("amenity") == "kindergarten" or "幼儿园" in name:
        return "幼儿园"
    if "九年" in name or "实验学校" in name:
        return "九年一贯制学校"
    if "小学" in name:
        return "小学"
    if any(word in name for word in ("中学", "初中", "高中", "附中")):
        return "中学"
    levels = tags.get("isced:level", "")
    if "1" in levels and any(level in levels for level in ("2", "3")):
        return "九年一贯制学校"
    if levels == "1":
        return "小学"
    if levels in {"2", "3"}:
        return "中学"
    if tags.get("amenity") == "school":
        return "学校"
    return ""


def commercial_type(name, tags):
    if name == "Suning":
        return ""
    specialized_markets = (
        "茶叶",
        "花鸟",
        "工艺品",
        "小商品",
        "礼品",
        "汽配",
        "五金",
        "机电",
        "家居",
        "建材",
        "服装",
        "婚纱",
    )
    if tags.get("amenity") == "marketplace" or any(
        word in name for word in ("农贸市场", "菜市场", "菜场", "农贸")
    ):
        if any(word in name for word in specialized_markets):
            return ""
        return "农贸市场"
    if tags.get("shop") == "supermarket" or any(
        word in name
        for word in ("大润发", "华润万家", "世纪联华", "时代联华", "沃尔玛", "家乐福", "盒马")
    ):
        return "大型超市"
    if tags.get("shop") == "convenience":
        return "便利店"
    if (
        tags.get("route") is None
        and tags.get("public_transport") is None
        and any(
            word in name
            for word in ("商业街", "步行街", "购物街", "老街", "古街")
        )
    ):
        return "商业街"
    if tags.get("shop") in {"mall", "department_store"}:
        return "商场"
    if tags.get("shop") == "greengrocer" and any(
        word in name for word in ("农贸", "菜场", "菜市")
    ):
        return "农贸市场"
    if tags.get("landuse") in {"retail", "commercial"} and (
        any(
        word in name
        for word in (
            "购物中心",
            "购物城",
            "购物公园",
            "商城",
            "商厦",
            "商场",
            "百货",
            "商业广场",
            "生活广场",
            "生活中心",
            "汇邻中心",
            "汇邻广场",
            "商业中心",
            "天街",
            "摩尔",
            "万象城",
            "印象城",
            "亿象城",
        )
        )
        or name in {
            "和基广场",
            "粤海新时代广场",
            "万达广场（苏州平江店）",
            "世贸广场（太湖西路）",
            "盛博广场",
            "盛博广场星天地",
            "美地广场",
        }
    ) and not any(
        word in name
        for word in (
            "步行街",
            "街区",
            "风情水岸",
            "创意园",
            "数码",
            "电器",
            "家居",
            "五金",
            "汽配",
            "婚纱",
            "茶叶",
            "花鸟",
            "工艺品",
            "小商品",
            "机电",
            "酒店",
            "商务",
            "客运",
            "公交",
            "公寓",
            "住宅",
            "办公",
            "玄妙广场",
            "三香广场",
        )
    ):
        return "商场"
    return ""


def green_type(item, name, tags):
    if name in {"玄妙广场", "三香广场"}:
        return "城市广场"
    if "口袋公园" in name or "小游园" in name or "街心公园" in name:
        return "口袋公园"
    if tags.get("place") == "square" or tags.get("leisure") == "square":
        return "城市广场"
    if any(
        word in name
        for word in ("支队", "大队", "管理中心", "管理处", "委员会", "行政中心")
    ):
        return ""
    if tags.get("leisure") == "common":
        return "口袋公园"
    if tags.get("leisure") == "park":
        area = green_areas.get((item["type"], item["id"]), 0)
        if "公园" in name and 0 < area <= 0.8:
            return "口袋公园"
        return "公园"
    if tags.get("leisure") == "garden":
        return "公园"
    if tags.get("landuse") in {"village_green", "recreation_ground"}:
        return "公园"
    return ""


def residential_type(name, tags):
    if (
        tags.get("landuse") != "residential"
        and tags.get("building") not in {"residential", "apartments"}
        and tags.get("residential") not in {"apartments", "villas", "residential"}
    ):
        return ""
    if name.endswith("社区") and not any(
        word in name for word in ("新村", "小区", "花园", "家园", "公寓", "别墅")
    ):
        return ""
    if name in {
        "桂花公园",
        "紫藤园",
        "唐寅故居文化区",
        "金地商都",
        "吴氏垂裕义庄",
    } or any(
        word in name
        for word in ("景区", "故居", "文化区", "文物保护", "游客中心")
    ):
        return ""
    if name.lower().startswith("residential bu"):
        return ""
    if "别墅" in name or "别院" in name or "山庄" in name or tags.get("residential") == "villas":
        return "别墅区"
    if "公寓" in name or tags.get("building") == "apartments" or tags.get("residential") == "apartments":
        return "公寓"
    return "住宅小区"


def classify(item):
    tags = item.get("tags", {})
    name = element_name(tags)
    if not name:
        return None

    if (
        tags.get("amenity") == "marketplace"
        or tags.get("shop")
        in {
            "supermarket",
            "convenience",
            "mall",
            "department_store",
            "greengrocer",
            "general",
        }
        or tags.get("landuse") in {"retail", "commercial"}
        or tags.get("highway") in {"pedestrian", "living_street", "footway"}
    ):
        result = commercial_type(name, tags)
        if result:
            return "commercial", result

    if (
        tags.get("amenity") in {"hospital", "clinic", "doctors"}
        or tags.get("healthcare") in {"hospital", "clinic", "doctor", "centre"}
    ):
        if tags.get("healthcare") == "blood_donation" or any(
            word in name
            for word in ("疾病预防控制中心", "卫生监督", "血站", "急救中心")
        ):
            return None
        return "medical", medical_type(name, tags)

    if (
        tags.get("amenity") in {"kindergarten", "school", "college", "university"}
        or "幼儿园" in name
    ):
        result = education_type(name, tags)
        if result:
            return "education", result

    result = green_type(item, name, tags)
    if result:
        return "green", result

    result = residential_type(name, tags)
    if result:
        return "residential", result

    result = commercial_type(name, tags)
    if result:
        return "commercial", result

    return None


all_elements = {}
for filename in (
    "raw_suzhou_residential.json",
    "raw_suzhou_medical_education.json",
    "raw_suzhou_commercial.json",
    "raw_suzhou_green.json",
    "raw_suzhou_supplement.json",
):
    for item in load_json(filename)["elements"]:
        all_elements[(item["type"], item["id"])] = item

records = {key: [] for key in OUTPUTS}
for item in all_elements.values():
    point = element_point(item)
    if not point or not inside(point):
        continue
    result = classify(item)
    if not result:
        continue
    category, subtype = result
    name = element_name(item.get("tags", {}))
    records[category].append(
        {
            "名称": name,
            "类型": subtype,
            "经度": round(point[0], 6),
            "纬度": round(point[1], 6),
            "_name_key": normalized_name(name),
            "_osm_type": item["type"],
            "_osm_id": item["id"],
        }
    )

for item in load_json("bing_supplements.json") + load_json("bing_gusu_supplements.json"):
    if item.get("coord_system") == "GCJ-02":
        point = gcj02_to_wgs84(item["lon"], item["lat"])
    else:
        point = item["lon"], item["lat"]
    if not inside(point):
        continue
    records[item["category"]].append(
        {
            "名称": item["name"],
            "类型": item["type"],
            "经度": round(point[0], 6),
            "纬度": round(point[1], 6),
            "_name_key": normalized_name(item["name"]),
            "_osm_type": "bing",
            "_osm_id": item["name"],
        }
    )


def deduplicate(items, max_distance=100):
    kept = []
    for item in sorted(items, key=lambda row: (row["类型"], row["_name_key"], row["名称"])):
        duplicate = False
        for existing in kept:
            if existing["_name_key"] != item["_name_key"] or existing["类型"] != item["类型"]:
                continue
            dx = (existing["经度"] - item["经度"]) * 95_000
            dy = (existing["纬度"] - item["纬度"]) * 110_570
            if math.hypot(dx, dy) <= max_distance:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return sorted(kept, key=lambda row: (row["类型"], row["名称"], row["纬度"]))


for category, path in OUTPUTS.items():
    rows = deduplicate(records[category], 150 if category == "green" else 100)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["名称", "类型", "经度", "纬度"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in ("名称", "类型", "经度", "纬度")})
    print(f"{path.name}: {len(rows)}")

