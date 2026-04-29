"""
香港城市区域风格挖掘 - 数据采集模块
采集来源：
1) 本地 OSM POI shp（fclass 字段）
2) 小红书评论（示例/手工导出）
"""

import os
import json
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

# 数据路径
DISTRICT_SHP_PATH = "data/county18/HK18District.shp"
DISTRICT_NAME_FIELD = "CNAME"
OSM_POI_SHP_PATH = "data/osm_poi/gis_osm_pois_free_1.shp"
OSM_CLASS_FIELD = "fclass"


# OSM 业态类别映射 -> 风格维度
POI_CATEGORY_MAP = {
    # --- 1. 餐饮与食品 ---
    # 对应风格维度: "food"
    "bakery": "food",
    "bar": "nightlife",       # 酒吧归为夜生活，也可归为 food
    "biergarten": "food",
    "cafe": "food",
    "fast_food": "food",
    "food_court": "food",
    "ice_cream": "food",
    "pub": "nightlife",       # 酒吧归为夜生活
    "restaurant": "food",
    
    # --- 2. 购物与零售 ---
    # 对应风格维度: "shopping"
    "beauty_shop": "shopping",
    "beverages": "shopping",
    "bicycle_shop": "shopping",
    "bookshop": "shopping",
    "butcher": "shopping",    # 肉铺（零售）
    "camera_shop": "shopping",
    "car_dealership": "shopping",
    "chemist": "shopping",    # 药妆店
    "clothes": "shopping",
    "computer_shop": "shopping",
    "convenience": "shopping",
    "department_store": "shopping",
    "doityourself": "shopping", # DIY 商店
    "electronics": "shopping",
    "fabric": "shopping",
    "florist": "shopping",
    "furniture_shop": "shopping",
    "garden_centre": "shopping",
    "general": "shopping",    # 杂货店
    "gift_shop": "shopping",
    "greengrocer": "shopping", # 蔬果店
    "hairdresser": "local_life", # 理发店更偏向生活服务
    "hardware": "shopping",
    "jeweller": "shopping",
    "kiosk": "shopping",
    "laundry": "local_life",  # 洗衣店偏向生活服务
    "mall": "shopping",
    "market_place": "shopping",
    "mobile_phone_shop": "shopping",
    "newsagent": "shopping",
    "optician": "shopping",
    "outdoor_shop": "shopping",
    "perfumery": "shopping",
    "pet": "shopping",
    "photo": "shopping",
    "shoe_shop": "shopping",
    "sports_shop": "shopping",
    "stationery": "shopping",
    "supermarket": "shopping",
    "toy_shop": "shopping",
    "travel_agent": "shopping",
    "video_shop": "shopping",
    
    # --- 3. 娱乐、文化与旅游 ---
    # 对应风格维度: "entertainment", "culture", "tourism", "nightlife"
    "arts_centre": "culture",
    "artwork": "culture",
    "attraction": "tourism",
    "camp_site": "tourism",
    "casino": "nightlife",
    "cinema": "entertainment",
    "community_centre": "local_life",
    "dog_park": "entertainment",
    "escape_game": "entertainment",
    "fort": "tourism",
    "fountain": "tourism",
    "gallery": "culture",
    "guesthouse": "tourism",
    "hostel": "tourism",
    "hotel": "tourism",
    "love_hotel": "tourism",
    "motel": "tourism",
    "museum": "culture",
    "nightclub": "nightlife",
    "observation_tower": "tourism",
    "park": "entertainment",
    "picnic_site": "entertainment",
    "ruins": "culture",
    "stadium": "entertainment",
    "swimming_pool": "entertainment",
    "theatre": "culture",
    "theme_park": "entertainment",
    "tourist_info": "tourism",
    "viewpoint": "tourism",
    "zoo": "entertainment",
    
    # --- 4. 商务、金融与科技 ---
    # 对应风格维度: "business", "finance", "tech"
    "atm": "finance",
    "bank": "finance",
    "business": "business",   # 通用商务
    "car_rental": "business",
    "car_wash": "local_life",
    "co_working_space": "business",
    "embassy": "business",
    "internet_cafe": "tech",
    "money_transfer": "finance",
    "office": "business",
    "post_box": "business",
    "post_office": "business",
    "recycling": "local_life",
    "recycling_clothes": "local_life",
    "recycling_paper": "local_life",
    "recycling_glass": "local_life",
    "telecom": "tech",
    "telephone": "tech",
    "vending_any": "local_life",
    "vending_machine": "local_life",
    "vending_parking": "business",
    
    # --- 5. 教育、医疗与公共服务 ---
    # 对应风格维度: "education", "health", "public_service"
    "childcare": "education",
    "clinic": "health",
    "college": "education",
    "courthouse": "public_service",
    "dentist": "health",
    "doctors": "health",
    "driving_school": "education",
    "fire_station": "public_service",
    "graveyard": "public_service",
    "hospital": "health",
    "kindergarten": "education",
    "library": "education",
    "nursing_home": "health",
    "pharmacy": "health",
    "police": "public_service",
    "prison": "public_service",
    "school": "education",
    "town_hall": "public_service",
    "university": "education",
    "veterinary": "health",
    
    # --- 6. 基础设施与城市家具 ---
    # 对应风格维度: "infrastructure", "local_life"
    "bench": "infrastructure",
    "bicycle_rental": "infrastructure",
    "bicycle_parking": "infrastructure",
    "bus_station": "infrastructure",
    "camera_surveillance": "infrastructure",
    "charging_station": "infrastructure",
    "comms_tower": "infrastructure",
    "drinking_water": "infrastructure",
    "fuel": "infrastructure",
    "lighthouse": "infrastructure",
    "parking": "infrastructure",
    "pitch": "entertainment", # 运动场地
    "playground": "entertainment",
    "shelter": "infrastructure",
    "sports_centre": "entertainment",
    "taxi": "infrastructure",
    "toilets": "infrastructure",
    "tower": "infrastructure",
    "track": "entertainment",
    "waste_basket": "infrastructure",
    "water_tower": "infrastructure",
    "water_well": "infrastructure",
    "wayside_cross": "culture", # 路边十字架
    "wayside_shrine": "culture" # 路边神龛
}


def load_hk_districts() -> gpd.GeoDataFrame:
    """读取 18 区边界（字段: CNAME）"""
    gdf = gpd.read_file(DISTRICT_SHP_PATH)
    if DISTRICT_NAME_FIELD not in gdf.columns:
        raise ValueError(f"边界文件缺少字段: {DISTRICT_NAME_FIELD}")
    gdf = gdf[[DISTRICT_NAME_FIELD, "geometry"]].rename(columns={DISTRICT_NAME_FIELD: "district"})
    gdf = gdf.dropna(subset=["district", "geometry"]).copy()
    gdf["district"] = gdf["district"].astype(str).str.strip()
    print(f"已读取区域边界: {len(gdf)} 个地区")
    return gdf


def collect_all_osm_pois(districts_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    从本地 OSM shp 读取 POI，并通过空间连接归属到 18 区。
    输入 POI 字段：fclass
    """
    poi_gdf = gpd.read_file(OSM_POI_SHP_PATH)
    if OSM_CLASS_FIELD not in poi_gdf.columns:
        raise ValueError(f"OSM 文件缺少字段: {OSM_CLASS_FIELD}")

    # CRS 对齐后做空间连接
    if poi_gdf.crs != districts_gdf.crs:
        poi_gdf = poi_gdf.to_crs(districts_gdf.crs)
    joined = gpd.sjoin(
        poi_gdf,
        districts_gdf[["district", "geometry"]],
        how="inner",
        predicate="within",
    )

    df = pd.DataFrame({
        "district": joined["district"].astype(str),
        "osm_id": joined["osm_id"] if "osm_id" in joined.columns else joined.index.astype(str),
        "name": joined["name"] if "name" in joined.columns else "",
        "category": joined[OSM_CLASS_FIELD].fillna("other").astype(str),
        "lat": joined.geometry.centroid.y,
        "lon": joined.geometry.centroid.x,
    })
    df["style_dim"] = df["category"].map(POI_CATEGORY_MAP).fillna("other")
    df.to_csv("data/hk_osm_pois.csv", index=False, encoding="utf-8-sig")
    print(f"OSM POI 总计: {len(df)} 条 -> 已保存 data/hk_osm_pois.csv")
    print("各区 POI 数量：")
    print(df.groupby("district").size().sort_values(ascending=False).to_string())
    return df


def save_xiaohongshu_sample(districts_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    仅保留小红书数据入口。
    当前先为 18 区生成模板样例，后续可替换为真实爬取/导出结果。
    """
    records = []
    for district in sorted(districts_gdf["district"].unique()):
        records.append({
            "district": district,
            "text": f"{district}生活氛围明显，本地餐饮和商业活动都比较活跃，街区风格有辨识度。",
        })
    df = pd.DataFrame(records)
    df.to_csv("data/hk_xiaohongshu.csv", index=False, encoding="utf-8-sig")
    print(f"小红书样本已保存 data/hk_xiaohongshu.csv（{len(df)} 条）")
    return df



DISTRICT_MAP = {
    "黄大仙区": "黃大仙區",
    "九龙城区": "九龍城區",
    "观塘区": "觀塘區",
    "西贡区": "西貢區",
    "北区": "北區",
    "中西区": "中西區",
    "湾仔区": "灣仔區",
    "东区": "東區",
    "屯门区": "屯門區",
    "元朗区": "元朗區",
    "南区": "南區",
    "深水埗区": "深水埗區", # 注意：“埗”字在繁简中通常通用
    "油尖旺区": "油尖旺區",
    "葵青区": "葵青區",
    "荃湾区": "荃灣區",
    "大埔区": "大埔區",
    "沙田区": "沙田區",
    "离岛区": "離島區"
}


def save_zhihu_sample(districts_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    读取知乎 JSONL 数据并保存为 CSV。
    """
    jsonl_file = "data/zhihu_data.jsonl"  # 你的 JSONL 文件路径
    records = []

    # 1. 读取 JSONL
    if os.path.exists(jsonl_file):
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                
                data = json.loads(line)


                raw_keyword = data.get("source_keyword", "").strip().strip("'")
                district_clean = raw_keyword.replace("香港", "").replace("特点", "").strip()
                district_trad = DISTRICT_MAP.get(district_clean, district_clean)
                
                records.append({
                    "id": data.get("content_id"),
                    "text": data.get("content_text"),  # 内容映射为 text
                    "time": data.get("1764137870"),
                    "district": district_trad
                })
    
    # 2. 转为 DataFrame 并保存
    df = pd.DataFrame(records)
    df.to_csv("data/hk_zhihu.csv", index=False, encoding="utf-8-sig")
    print(f"✅ 知乎数据已保存 data/hk_zhihu.csv（{len(df)} 条）")
    
    return df




if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("=== Step 0: 读取 18 区边界 ===")
    districts = load_hk_districts()

    print("\n=== Step 1: 采集 OSM POI（本地 shp）===")
    df_poi = collect_all_osm_pois(districts)

    print("\n=== Step 2: 小红书评论（Google 已移除）===")
    df_reviews = save_zhihu_sample(districts)

    print("\n=== 采集完成 ===")
    print(f"POI 数量: {len(df_poi)}")
    print(f"评论数量: {len(df_reviews)}")
