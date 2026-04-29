"""
香港城市区域风格挖掘 - LLM 分析核心模块
使用 Ollama 本地运行 Qwen2.5（免费、可批量、支持中/粤/英）

安装依赖：
  pip install ollama pandas numpy scikit-learn umap-learn tqdm
  
安装 Ollama：
  https://ollama.com  →  ollama pull qwen2.5
"""

import json
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import ollama  # pip install ollama

MODEL_NAME = "qwen2.5:3b"       # 推荐：理解中/粤/英最佳
EMBED_MODEL = "nomic-embed-text:latest"  # ollama pull nomic-embed-text


# ─────────────────────────────────────────
# 1. 评论结构化抽取
#    输入：一条评论文本
#    输出：{scene, crowd, vibe, sentiment} 的结构化 JSON
# ─────────────────────────────────────────

EXTRACT_SYSTEM_PROMPT = """你是一个城市风格分析助手。
用户会给你一条关于香港某地区的评论（可能是粤语、普通话或英文混合）。
请从中提取以下信息，严格用 JSON 格式返回，不要输出任何其他内容：

{
  "scene": "场景描述（例如：金融写字楼、夜市摊档、公园绿地）",
  "crowd": "人群特征（例如：上班族、游客、本地家庭、年轻人）",
  "vibe": ["氛围词1", "氛围词2", "氛围词3"],
  "sentiment": "positive / neutral / negative",
  "intensity": "该区域活跃程度 1-5 分（整数）"
}

注意：
- vibe 字段用 2-4 个词描述，尽量简洁有力
- 保持客观，基于评论内容提取，不要臆造
"""

def extract_review_info(review_text: str) -> dict:
    """用 Ollama 从单条评论提取结构化信息"""
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
                {"role": "user",   "content": f"评论：{review_text}"},
            ],
            options={"temperature": 0.1},  # 低温确保输出稳定
        )
        raw = response["message"]["content"].strip()
        # 清理可能的 markdown 代码块
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"scene": "", "crowd": "", "vibe": [], "sentiment": "neutral", "intensity": 3}
    except Exception as e:
        print(f"  抽取失败: {e}")
        return {}


def batch_extract_reviews(df_reviews: pd.DataFrame) -> pd.DataFrame:
    """批量处理所有评论"""
    results = []
    for _, row in tqdm(df_reviews.iterrows(), total=len(df_reviews), desc="抽取评论"):
        info = extract_review_info(row["text"] if "text" in row else row["review_text"])
        results.append({
            "district":  row["district"],
            "raw_text":  row.get("text", row.get("review_text", "")),
            "scene":     info.get("scene", ""),
            "crowd":     info.get("crowd", ""),
            "vibe":      "|".join(info.get("vibe", [])),
            "sentiment": info.get("sentiment", "neutral"),
            "intensity": info.get("intensity", 3),
        })
        time.sleep(0.1)  # 避免过载本地模型

    df_out = pd.DataFrame(results)
    df_out.to_csv("data/hk_reviews_extracted.csv", index=False, encoding="utf-8-sig")
    print(f"\n结构化抽取完成：{len(df_out)} 条 → data/hk_reviews_extracted.csv")
    return df_out


# ─────────────────────────────────────────
# 2. POI 特征工程
#    输入：OSM POI DataFrame
#    输出：每个区域的业态比例向量
# ─────────────────────────────────────────

STYLE_DIMS = ["business", "finance", "food", "nightlife", "shopping",
              "entertainment", "culture", "tech", "education", "tourism", "local_life", "other"]

def build_poi_feature_vector(df_poi: pd.DataFrame) -> pd.DataFrame:
    """计算每个区域各业态占比 + Shannon 多样性指数"""
    records = []
    for district, group in df_poi.groupby("district"):
        total = len(group)
        vec = {}
        for dim in STYLE_DIMS:
            count = (group["style_dim"] == dim).sum()
            vec[f"poi_{dim}"] = count / total if total > 0 else 0

        # Shannon 多样性指数（越高=越混合）
        probs = np.array([vec[f"poi_{d}"] for d in STYLE_DIMS])
        probs = probs[probs > 0]
        shannon = -np.sum(probs * np.log(probs)) if len(probs) > 0 else 0

        records.append({
            "district": district,
            "poi_count": total,
            "poi_diversity": round(shannon, 4),
            **vec,
        })

    df_feat = pd.DataFrame(records)
    df_feat.to_csv("data/hk_poi_features.csv", index=False, encoding="utf-8-sig")
    print(f"POI 特征向量完成 → data/hk_poi_features.csv")
    return df_feat


# ─────────────────────────────────────────
# 3. 零样本风格标注（最核心创新点）
#    把每个区域的 POI 摘要 + 评论关键词喂给 LLM
#    让它自由生成风格标签，不用预设分类
# ─────────────────────────────────────────

STYLE_LABEL_SYSTEM_PROMPT = """你是一位城市规划研究员，擅长用简练的语言描述城市区域的独特气质。

我会给你一个香港区域的数据摘要，包括：
- 主要业态构成
- 高频评论词汇
- 人流特征

请输出以下 JSON，不要输出任何其他内容：
{
  "style_label": "3-5个字的核心风格标签（例如：金融精英感、烟火市井气）",
  "style_tags": ["标签1", "标签2", "标签3"],
  "description": "60字以内的区域风格描述",
  "global_analogy": "类似全球哪个区域？（例如：类似东京六本木、上海陆家嘴）",
  "dimensions": {
    "商业活力": 1到10的整数,
    "文化厚度": 1到10的整数,
    "生活烟火": 1到10的整数,
    "科技感":   1到10的整数,
    "国际化":   1到10的整数,
    "夜间活跃": 1到10的整数
  }
}
"""

def generate_district_style_label(district: str, poi_summary: dict, vibe_words: list) -> dict:
    """为单个区域生成风格标签"""
    context = f"""
区域名称：{district}

主要业态占比（前5）：
{json.dumps({k: f"{v:.1%}" for k, v in sorted(poi_summary.items(), key=lambda x: -x[1])[:5]}, ensure_ascii=False)}

高频氛围词（来自用户评论）：
{", ".join(vibe_words[:15])}
"""
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": STYLE_LABEL_SYSTEM_PROMPT},
                {"role": "user",   "content": context},
            ],
            options={"temperature": 0.4},  # 稍高温让描述更有创意
        )
        raw = response["message"]["content"].strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        result = json.loads(raw)
        result["district"] = district
        return result
    except Exception as e:
        print(f"  [{district}] 风格标注失败: {e}")
        return {"district": district, "style_label": "未知", "style_tags": [], "description": ""}


def batch_generate_style_labels(df_poi_feat: pd.DataFrame, df_extracted: pd.DataFrame) -> pd.DataFrame:
    """批量生成所有区域的风格标签"""
    results = []
    for _, row in df_poi_feat.iterrows():
        district = row["district"]

        # 该区 POI 业态比例
        poi_summary = {dim: row[f"poi_{dim}"] for dim in STYLE_DIMS if f"poi_{dim}" in row}

        # 该区高频氛围词
        district_reviews = df_extracted[df_extracted["district"] == district]
        all_vibes = []
        for vibe_str in district_reviews["vibe"].dropna():
            all_vibes.extend(vibe_str.split("|"))
        # 词频统计
        from collections import Counter
        top_vibes = [w for w, _ in Counter(all_vibes).most_common(15) if w]

        print(f"  标注 [{district}] ...")
        label = generate_district_style_label(district, poi_summary, top_vibes)
        results.append(label)
        time.sleep(0.5)

    df_labels = pd.DataFrame(results)
    df_labels.to_csv("data/hk_style_labels.csv", index=False, encoding="utf-8-sig")
    print(f"\n风格标注完成 → data/hk_style_labels.csv")
    return df_labels


# ─────────────────────────────────────────
# 4. Embedding 向量化 + 聚类
#    把风格描述文本转成向量，做语义聚类
# ─────────────────────────────────────────

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def get_embedding(text: str) -> list:
    """用 Ollama nomic-embed-text 生成文本 Embedding"""
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]


def cluster_districts(df_labels: pd.DataFrame, df_poi_feat: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """
    融合两类特征做聚类：
    1. 文本 Embedding（区域描述语义）
    2. POI 业态比例向量（数值特征）
    """
    print("生成 Embedding 向量...")
    embeddings = []
    for _, row in tqdm(df_labels.iterrows(), total=len(df_labels)):
        text = f"{row.get('style_label','')} {row.get('description','')}"
        emb = get_embedding(text)
        embeddings.append(emb)

    emb_array = np.array(embeddings)

    # POI 数值特征
    poi_cols = [f"poi_{dim}" for dim in STYLE_DIMS]
    poi_matrix = df_poi_feat[poi_cols].fillna(0).values

    # 拼接并标准化
    scaler = StandardScaler()
    poi_scaled = scaler.fit_transform(poi_matrix)

    # 维度对齐（Embedding 维度可能很大，先 PCA 压缩）
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(20, emb_array.shape[1]))
    emb_reduced = pca.fit_transform(emb_array)

    # 融合特征（权重 7:3，文本特征更重要）
    combined = np.hstack([emb_reduced * 0.7, poi_scaled * 0.3])

    # K-Means 聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(combined)

    # UMAP 降维（用于可视化）
    try:
        import umap
        reducer = umap.UMAP(n_components=2, random_state=42)
        umap_coords = reducer.fit_transform(combined)
        df_labels["umap_x"] = umap_coords[:, 0]
        df_labels["umap_y"] = umap_coords[:, 1]
    except ImportError:
        print("  umap-learn 未安装，跳过 UMAP 降维")

    df_labels["cluster"] = cluster_labels
    df_labels.to_csv("data/hk_district_clusters.csv", index=False, encoding="utf-8-sig")
    print(f"\n聚类完成（{n_clusters} 个风格簇） → data/hk_district_clusters.csv")
    return df_labels


# ─────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)

    # 读取采集数据
    df_reviews = pd.read_csv("data/hk_zhihu.csv")    # 或 hk_google_reviews.csv
    df_poi     = pd.read_csv("data/hk_osm_pois.csv")

    print("=== Step 1: 结构化抽取评论 ===")
    df_extracted = batch_extract_reviews(df_reviews)

    print("\n=== Step 2: POI 特征工程 ===")
    df_poi_feat = build_poi_feature_vector(df_poi)

    print("\n=== Step 3: 零样本风格标注 ===")
    df_labels = batch_generate_style_labels(df_poi_feat, df_extracted)

    print("\n=== Step 4: Embedding + 聚类 ===")
    df_final = cluster_districts(df_labels, df_poi_feat, n_clusters=4)

    print("\n=== 分析完成，各区风格标签预览 ===")
    cols = ["district", "style_label", "cluster", "global_analogy"]
    print(df_final[[c for c in cols if c in df_final.columns]].to_string(index=False))
