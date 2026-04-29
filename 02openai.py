"""
香港城市区域风格挖掘 - DeepSeek API 版本
基于原始评论 + POI 数据，每区域 1 次 API 调用
"""

import json
import time
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from openai import OpenAI
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==================== 配置区域 ====================
# 请在这里填入你的 DeepSeek API Key
# DEEPSEEK_API_KEY = DeepSeek API Key  # 替换成你的

# 初始化客户端
client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com"
)

MODEL_NAME = "deepseek-chat"  # 或 "deepseek-reasoner"

# 业态维度
STYLE_DIMS = [
    "business", "finance", "food", "nightlife", "shopping",
    "entertainment", "culture", "tech", "education", 
    "tourism", "local_life", "other"
]

# ==================== Prompt 定义 ====================
STYLE_PROMPT = """你是一位城市风格研究员。我将给你一个香港区域的完整数据，包括：
- 该区的**原始用户评论**（多条，可能中/粤/英混合）
- 该区的**POI业态分布**（来自OSM）

请基于这些数据，输出该区域的完整风格画像，严格用JSON格式：

{
  "style_label": "3-5个字的核心标签（例如：金融精英感、烟火市井气、艺术文创风）",
  "style_tags": ["标签1", "标签2", "标签3", "标签4", "标签5"],
  "description": "60字以内的区域风格描述。必须写明\"为什么是这个标签\"的逻辑，例如：因为XXX业态占比高、评论中高频出现XXX词，所以判断为XXX风格",
  "global_analogy": "类似全球哪个区域？（例如：类似东京六本木、上海陆家嘴、纽约Soho），不要有重複，客觀評價",
  "dimensions": {
    "商业活力": 1-10,
    "文化厚度": 1-10,
    "生活烟火": 1-10,
    "科技感": 1-10,
    "国际化": 1-10,
    "夜间活跃": 1-10
  },
  "key_evidence": {
    "top_poi_types": ["依据数据得出的主要POI类型1", "类型2", "类型3"],
    "top_vibe_words": ["评论中高频出现的氛围词1", "词2", "词3"],
    "representative_review": "最能体现该区风格的一条原始评论（原文引用）"
  }
}

严格要求：
1. 严格基于提供的数据，不要臆造数据中不存在的内容
2. description 必须写明判断逻辑：基于POI数据得出什么结论、基于评论得出什么结论
3. key_evidence 中的所有字段必须从数据中提取，不要编造
4. 只输出 JSON，不要输出任何其他内容
"""


# ==================== 核心函数 ====================
def call_deepseek(prompt: str) -> str:
    """调用 DeepSeek API"""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": STYLE_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            response_format={"type": "json_object"}
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"  API调用失败: {e}")
        return "{}"


def generate_style_for_district(district: str, df_reviews: pd.DataFrame, df_poi: pd.DataFrame) -> dict:
    """为单个区域生成风格画像"""
    
    # ----- 1. 收集评论 -----
    district_reviews = df_reviews[df_reviews["district"] == district]
    # 获取评论列
    if "text" in district_reviews.columns:
        raw_texts = district_reviews["text"].tolist()
    else:
        raw_texts = district_reviews["review_text"].tolist()
    # 过滤掉 NaN 和 非字符串
    review_texts = [str(txt) for txt in raw_texts if pd.notna(txt) and str(txt).lower() != 'nan' and len(str(txt)) > 10]
    
    # 采样限制（控制 token 消耗）
    MAX_REVIEWS = 25
    if len(review_texts) > MAX_REVIEWS:
        review_texts = np.random.choice(review_texts, MAX_REVIEWS, replace=False).tolist()
    
    # 格式化评论
    formatted_reviews = "\n".join([
        f"- {txt[:300]}..." if len(txt) > 300 else f"- {txt}" 
        for txt in review_texts[:20]
    ])
    
    # ----- 2. 提取评论高频词（辅助证据）-----
    all_words = []
    for txt in review_texts:
        # 简单分词（中文按字符，英文按空格）
        words = txt.replace("，", " ").replace("。", " ").replace("！", " ").replace("？", " ").split()
        all_words.extend([w for w in words if len(w) >= 2])
    word_freq = Counter(all_words).most_common(10)
    top_words = [w for w, _ in word_freq[:5]]
    
    # ----- 3. POI 摘要 -----
    district_poi = df_poi[df_poi["district"] == district]
    poi_summary = {}
    for dim in STYLE_DIMS:
        count = (district_poi["style_dim"] == dim).sum() if "style_dim" in district_poi.columns else 0
        poi_summary[dim] = count
    
    total_poi = sum(poi_summary.values())
    
    # ✅ 新增：计算完整占比（所有12个维度）
    poi_pct_full = {}
    for dim in STYLE_DIMS:
        poi_pct_full[f"poi_{dim}_pct"] = poi_summary[dim] / total_poi if total_poi > 0 else 0
    if total_poi > 0:
        # 按比例排序，取前6
        sorted_poi = sorted([(k, v/total_poi) for k, v in poi_summary.items() if v > 0], key=lambda x: -x[1])
        poi_pct = {k: f"{v:.1%}" for k, v in sorted_poi[:6]}
        top_poi_types = [k for k, _ in sorted_poi[:3]]
    else:
        poi_pct = {}
        top_poi_types = []
    
    # 代表性 POI 名称
    top_poi_names = []
    if "name" in district_poi.columns:
        # 过滤掉 NaN 和非字符串类型
        names_clean = []
        for name in district_poi["name"].head(8).tolist():
            if pd.notna(name) and str(name) != 'nan':
                names_clean.append(str(name))
        top_poi_names = names_clean
    
    # ----- 4. 构造 Prompt -----
    context = f"""
【区域名称】{district}

【POI数据】
- POI总数：{total_poi}
- 主要业态分布：{json.dumps(poi_pct, ensure_ascii=False)}
- 代表性场所（前8）：{', '.join(top_poi_names[:5]) if top_poi_names else '数据不足'}
- 主要POI类型（按数量）：{', '.join(top_poi_types) if top_poi_types else '数据不足'}

【用户评论数据】（共{len(review_texts)}条有效评论）
评论样本：
{formatted_reviews}

【评论高频词参考】（基于上述评论自动提取）
{', '.join(top_words) if top_words else '无'}

请严格按照要求，基于以上数据输出该区域的风格画像JSON。
"""
    
    # ----- 5. 调用 API -----
    try:
        result_json = call_deepseek(context)
        result = json.loads(result_json)
        result["district"] = district
        result["review_count"] = len(district_reviews)
        result["poi_count"] = total_poi

        # ✅ 新增：添加完整 POI 占比
        for key, value in poi_pct_full.items():
            result[key] = value
        
        # 确保 key_evidence 字段存在
        if "key_evidence" not in result:
            result["key_evidence"] = {
                "top_poi_types": top_poi_types[:3],
                "top_vibe_words": top_words[:3],
                "representative_review": review_texts[0][:200] if review_texts else ""
            }
        
        return result
    except json.JSONDecodeError as e:
        print(f"  [{district}] JSON解析失败: {e}")
        return {
            "district": district, 
            "style_label": "解析失败", 
            "style_tags": [], 
            "description": "",
            "dimensions": {},
            "review_count": len(district_reviews),
            "poi_count": total_poi
        }
    except Exception as e:
        print(f"  [{district}] 生成失败: {e}")
        return {
            "district": district,
            "style_label": "生成失败",
            "style_tags": [],
            "description": "",
            "dimensions": {},
            "review_count": len(district_reviews),
            "poi_count": total_poi
        }


def batch_generate_all_styles(df_reviews: pd.DataFrame, df_poi: pd.DataFrame) -> pd.DataFrame:
    """批量生成所有区域的风格"""
    districts = df_reviews["district"].unique()
    results = []
    
    print(f"共发现 {len(districts)} 个区域，开始分析...")
    
    for i, district in enumerate(tqdm(districts, desc="区域风格生成")):
        print(f"\n[{i+1}/{len(districts)}] 处理: {district}")
        style = generate_style_for_district(district, df_reviews, df_poi)
        results.append(style)
        
        # 控制请求频率，避免限流
        time.sleep(0.5)
    
    df_styles = pd.DataFrame(results)
    
    # 展开 dimensions 列
    if "dimensions" in df_styles.columns:
        dims_expanded = df_styles["dimensions"].apply(pd.Series)
        dims_expanded = dims_expanded.add_prefix("dim_")
        df_styles = pd.concat([df_styles.drop(columns=["dimensions"]), dims_expanded], axis=1)
    
    # 展开 key_evidence 列
    if "key_evidence" in df_styles.columns:
        evidence_expanded = df_styles["key_evidence"].apply(pd.Series)
        evidence_expanded = evidence_expanded.add_prefix("evidence_")
        df_styles = pd.concat([df_styles.drop(columns=["key_evidence"]), evidence_expanded], axis=1)
    
    # 保存结果
    os.makedirs("data", exist_ok=True)
    df_styles.to_csv("data/hk_styles_deepseek.csv", index=False, encoding="utf-8-sig")
    print(f"\n✅ 风格生成完成 → data/hk_styles_deepseek.csv")
    
    return df_styles


def quick_cluster(df_styles: pd.DataFrame, n_clusters: int = 6) -> pd.DataFrame:
    """基于维度分数的快速聚类"""
    dim_cols = [c for c in df_styles.columns if c.startswith("dim_")]
    
    if len(dim_cols) == 0:
        print("⚠️ 没有维度数据，跳过聚类")
        return df_styles
    
    # 填充缺失值
    X = df_styles[dim_cols].fillna(5).values
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-Means
    kmeans = KMeans(n_clusters=min(n_clusters, len(df_styles)), random_state=42, n_init=10)
    df_styles["cluster"] = kmeans.fit_predict(X_scaled)
    
    # 输出每个簇的解释
    print("\n" + "=" * 50)
    print("聚类结果分析")
    print("=" * 50)
    for i in range(min(n_clusters, len(df_styles))):
        districts_in_cluster = df_styles[df_styles["cluster"] == i]["district"].tolist()
        avg_scores = df_styles[df_styles["cluster"] == i][dim_cols].mean().sort_values(ascending=False)
        
        print(f"\n【簇 {i}】共 {len(districts_in_cluster)} 个区域")
        print(f"  区域列表: {', '.join(districts_in_cluster[:5])}{'...' if len(districts_in_cluster) > 5 else ''}")
        print(f"  突出特征: {', '.join(avg_scores.head(3).index.tolist())}")
        print(f"  特征分数: { {k: round(v,1) for k, v in avg_scores.head(3).items()} }")
    
    # 保存
    df_styles.to_csv("data/hk_styles_deepseek_with_clusters.csv", index=False, encoding="utf-8-sig")
    print(f"\n✅ 聚类完成 → data/hk_styles_deepseek_with_clusters.csv")
    
    return df_styles

def generate_cluster_names(df_styles: pd.DataFrame, df_clustered: pd.DataFrame) -> dict:
    """让 LLM 根据簇特征自动生成命名"""
    
    # 准备每个簇的摘要信息
    cluster_summaries = []
    for cluster_id in sorted(df_clustered["cluster"].unique()):
        # 获取该簇的区域
        cluster_districts = df_clustered[df_clustered["cluster"] == cluster_id]
        districts_list = cluster_districts["district"].tolist()
        
        # 获取该簇的平均维度分数
        dim_cols = [c for c in df_clustered.columns if c.startswith("dim_")]
        avg_scores = cluster_districts[dim_cols].mean().to_dict()
        
        # ✅ 将 numpy 类型转换为 Python 原生类型
        avg_scores = {k: float(v) for k, v in avg_scores.items()}
        
        # 获取该簇各区域的 style_label
        style_labels = cluster_districts["style_label"].tolist() if "style_label" in cluster_districts.columns else []
        
        cluster_summaries.append({
            "cluster_id": int(cluster_id),  # ✅ 转换为 int
            "districts": districts_list,
            "count": int(len(districts_list)),  # ✅ 转换为 int
            "avg_scores": avg_scores,
            "style_labels": style_labels
        })
    
    # 构建 Prompt
    prompt = f"""你是一个城市研究专家。请根据以下 {len(cluster_summaries)} 个聚类簇的特征，为每个簇生成一个简洁、
    有辨识度的名称（4-8个字）。

各簇信息：
{json.dumps(cluster_summaries, ensure_ascii=False, indent=2)}

要求：
1. 名称要反映该簇的核心特征（基于平均维度和区域风格）
2. 格式：返回 JSON，键为 cluster_id，值为名称
3. 只输出 JSON，不要输出其他内容

示例输出：
{{"0": "國際商務型", "1": "市井煙火型", "2": "科技產業型"}}
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            response_format={"type": "json_object"}
        )
        cluster_names = json.loads(response.choices[0].message.content)
        print(f"\n✅ LLM 生成的簇命名: {cluster_names}")
        return cluster_names
    except Exception as e:
        print(f"  LLM 命名失败: {e}")
        return {str(i): f"簇{i}" for i in range(len(cluster_summaries))}


def generate_summary_report(df_final: pd.DataFrame) -> None:
    """生成总结报告"""
    print("\n" + "=" * 50)
    print("香港区域风格挖掘总结报告")
    print("=" * 50)
    
    # 按聚类展示
    if "cluster" in df_final.columns:
        for cluster_id in sorted(df_final["cluster"].unique()):
            cluster_districts = df_final[df_final["cluster"] == cluster_id]
            print(f"\n【风格簇 {cluster_id}】")
            for _, row in cluster_districts.iterrows():
                print(f"  • {row['district']}: {row.get('style_label', 'N/A')}")
                if pd.notna(row.get('description')):
                    desc = row['description'][:100]
                    print(f"    └─ {desc}...")
    else:
        # 无聚类时直接列表
        print("\n各区域风格标签：")
        for _, row in df_final.iterrows():
            print(f"  • {row['district']}: {row.get('style_label', 'N/A')}")
            if pd.notna(row.get('description')):
                print(f"    └─ {row.get('description', '')[:80]}...")


# ==================== 主流程 ====================
def main():
    """主函数"""
    print("=" * 50)
    print("香港城市区域风格挖掘 - DeepSeek API 版本")
    print("=" * 50)
    
    # 创建 data 目录
    os.makedirs("data", exist_ok=True)
    
    # 读取数据
    print("\n📂 读取数据...")
    
    try:
        df_reviews = pd.read_csv("data/hk_zhihu.csv")
        print(f"  ✓ 评论数据: {len(df_reviews)} 条，{df_reviews['district'].nunique()} 个区域")
    except FileNotFoundError:
        print("  ✗ 未找到 data/hk_zhihu.csv，请先准备评论数据")
        return
    
    try:
        df_poi = pd.read_csv("data/hk_osm_pois.csv")
        print(f"  ✓ POI数据: {len(df_poi)} 条，{df_poi['district'].nunique()} 个区域")
    except FileNotFoundError:
        print("  ✗ 未找到 data/hk_osm_pois.csv，请先准备POI数据")
        return
    
    # 检查必要列
    if "district" not in df_reviews.columns:
        print("  ✗ 评论数据缺少 'district' 列")
        return
    if "text" not in df_reviews.columns and "review_text" not in df_reviews.columns:
        print("  ✗ 评论数据缺少 'text' 或 'review_text' 列")
        return
    
    # Step 1: 生成风格
    print("\n🚀 Step 1: 区域风格生成（每区域1次API调用）")
    df_styles = batch_generate_all_styles(df_reviews, df_poi)
    
    # Step 2: 聚类
    print("\n🚀 Step 2: 风格聚类")
    df_final = quick_cluster(df_styles, n_clusters=6)

    # Step 2.5: LLM 自动命名
    cluster_names = generate_cluster_names(df_styles, df_final)
    df_final["cluster_name"] = df_final["cluster"].map(lambda x: cluster_names.get(str(x), f"簇{x}"))
        
    # Step 3: 生成报告
    generate_summary_report(df_final)
    
    print("\n✅ 全部完成！")
    print("   结果文件:")
    print("   - data/hk_styles_deepseek.csv")
    print("   - data/hk_styles_deepseek_with_clusters.csv")


if __name__ == "__main__":
    main()