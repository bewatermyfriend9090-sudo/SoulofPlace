# 香港城市区域风格挖掘 — 完整方案

## 项目结构

```
project/
├── 01_data_collection.py   # 数据采集（本地 OSM shp + 小红书评论）
├── 02_llm_analysis.py      # LLM 分析（Ollama + 聚类）
├── 03_visualization.py     # 可视化输出
├── data/                   # 中间数据（自动生成）
└── output/                 # 最终输出图表
```

## 环境配置
### 一、ollama版本：
### 1. 安装 Python 依赖
```bash
pip install ollama overpy geopandas requests \
            pandas numpy scikit-learn umap-learn \
            matplotlib folium tqdm plotly
```

### 2. 安装并启动 Ollama
```bash
# macOS/Linux
curl -fsSL https://ollama.com/install.sh | sh

# 拉取模型（选一个）
ollama pull qwen2.5          # 推荐：中/粤/英最强
ollama pull llama3.1         # 备选
ollama pull nomic-embed-text # Embedding 模型

# 启动服务（默认 localhost:11434）
ollama serve
```

### 3. 数据文件要求
- 18 区边界：`data/county18/HK18District.shp`，字段名 `CNAME`
- OSM POI：`data/osm_poi/gis_osm_pois_free_1.shp`，类别字段 `fclass`
- 评论来源：当前仅保留小红书（`data/hk_xiaohongshu.csv`）

---

## 运行步骤

```bash
# Step 1: 数据采集
python 01_data_collection.py

# Step 2: LLM 分析（确保 ollama serve 已运行）
python 02_llm_analysis.py

# Step 3: 可视化
python 03_visualization.py
```

输出文件：
- `output/radar_chart.png`   → 各区风格雷达图（PPT 直接用）
- `output/umap_scatter.png`  → 聚类散点图
- `output/hk_style_map.html` → 浏览器打开的交互地图

---

## 结果示例

| 区域 | 风格标签 | 聚类 | 全球类比 |
|------|---------|------|---------|
| 中环 | 金融精英感 | 国际商务型 | 伦敦金融城 |
| 旺角 | 潮流市井气 | 市井烟火型 | 东京下北泽 |
| 科学园 | 科创极客范 | 科技宜居型 | 深圳南山 |
| 深水埗 | 草根烟火气 | 市井烟火型 | 东京谷根千 |
| 大埔 | 田园悠闲感 | 科技宜居型 | 京都岚山 |
