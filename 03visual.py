"""
香港城市区域风格挖掘 - 可视化模块
输出：
  1. 雷达图（各区6维度风格对比）
  2. UMAP 聚类散点图
  3. Folium 交互地图（区域色块 + 风格标签）

依赖：pip install matplotlib folium plotly pandas
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ─────────────────────────────────────────
# 颜色方案（每个聚类一种颜色）
# ─────────────────────────────────────────
CLUSTER_COLORS = CLUSTER_COLORS = {
    0: "#2E86AB",  # 深海蓝
    1: "#A23B72",  # 紫罗兰
    2: "#F18F01",  # 橙黄
    3: "#C73E1D",  # 砖红
    4: "#3CB371",  # 海洋绿
    5: "#9370DB",  # 中紫
}
CLUSTER_NAMES  ={0: '國際商務核心', 1: '宜居生活圈', 2: '郊野度假區', 3: '舊城文化區', 4: '都會建設區', 5: '濱海國際區'}

RADAR_DIMS = ["商業活力", "文化厚度", "生活煙火", "科技感", "國際化", "夜間活躍"]

# 香港各区域中心坐标（根据实际数据补充）
DISTRICT_COORDS = {
    "中西區": [22.2850, 114.1550],
    "灣仔區": [22.2760, 114.1720],
    "東區": [22.2830, 114.2280],
    "南區": [22.2450, 114.1570],
    "油尖旺區": [22.3200, 114.1700],
    "深水埗區": [22.3340, 114.1620],
    "九龍城區": [22.3280, 114.1900],
    "黃大仙區": [22.3410, 114.1940],
    "觀塘區": [22.3120, 114.2260],
    "葵青區": [22.3550, 114.1150],
    "荃灣區": [22.3700, 114.1150],
    "屯門區": [22.3920, 113.9770],
    "元朗區": [22.4450, 114.0220],
    "北區": [22.4930, 114.1410],
    "大埔區": [22.4500, 114.1640],
    "沙田區": [22.3820, 114.1930],
    "西貢區": [22.3330, 114.2600],
    "離島區": [22.2620, 113.9470],
}

def get_coordinates(district_name: str) -> tuple:
    """根据区域名获取经纬度"""
    # 处理中英文混合
    for key in DISTRICT_COORDS:
        if key in district_name or district_name in key:
            return DISTRICT_COORDS[key][0], DISTRICT_COORDS[key][1]
    # 默认返回九龙中心
    return 22.315, 114.170
# ─────────────────────────────────────────
# 1. 雷达图：选取代表性区域对比
# ─────────────────────────────────────────

def plot_radar(data: list, selected_districts: list = None, save_path: str = "output/radar_chart.png"):

    selected = [d for d in data if d["district"] in selected_districts]
    N = len(RADAR_DIMS)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_facecolor("#F8F8F6")
    fig.patch.set_facecolor("#FFFFFF")

    for district_data in selected:
        values = [district_data.get(dim, 5) for dim in RADAR_DIMS]
        values += values[:1]  # 闭合
        color = CLUSTER_COLORS[district_data["cluster"]]
        label = f"{district_data['district']}\n({district_data['style_label']})"
        ax.plot(angles, values, color=color, linewidth=2, linestyle="solid", label=label)
        ax.fill(angles, values, color=color, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(RADAR_DIMS, size=12, fontweight="bold")
    ax.set_ylim(0, 10)
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.set_yticklabels(["2", "4", "6", "8", "10"], size=9, color="gray")
    ax.grid(color="gray", alpha=0.3, linestyle="--")
    ax.spines["polar"].set_visible(False)

    ax.set_title("香港典型区域风格雷达图", size=16, fontweight="bold", pad=20, color="#2C2C2A")
    ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.2), framealpha=0.9, fontsize=10)

    import os; os.makedirs("output", exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"雷达图已保存 → {save_path}")


# ─────────────────────────────────────────
# 2. UMAP 散点图（区域聚类可视化）
# ─────────────────────────────────────────

def plot_umap_scatter(data: list, save_path: str = "output/umap_scatter.png"):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor("#F8F8F6")
    fig.patch.set_facecolor("#FFFFFF")

    for d in data:
        c = CLUSTER_COLORS[d["cluster"]]
        ax.scatter(d["umap_x"], d["umap_y"], s=200, color=c, edgecolors="white",
                   linewidth=1.5, zorder=3, alpha=0.9)
        ax.annotate(
            f"{d['district'].split(' ')[0]}\n{d['style_label']}",
            (d["umap_x"], d["umap_y"]),
            textcoords="offset points", xytext=(10, 8),
            fontsize=9, color="#2C2C2A",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7, edgecolor=c, linewidth=0.8),
        )

    # 图例
    patches = [mpatches.Patch(color=v, label=CLUSTER_NAMES[k]) for k, v in CLUSTER_COLORS.items()]
    ax.legend(handles=patches, loc="lower right", fontsize=10, framealpha=0.9)

    ax.set_title("香港各区城市风格聚类分布（UMAP 降维）", size=15, fontweight="bold", color="#2C2C2A")
    ax.set_xlabel("UMAP 维度 1", color="gray"); ax.set_ylabel("UMAP 维度 2", color="gray")
    ax.tick_params(colors="gray"); ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=0.2, linestyle="--")

    import os; os.makedirs("output", exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"UMAP 散点图已保存 → {save_path}")


# ─────────────────────────────────────────
# 3.雷達
# ─────────────────────────────────────────

def plot_radar(data: list, save_path: str = "output/radar_chart.png"):
    """绘制雷达图"""
    
    # 每个聚类选一个代表
    selected = []
    used_clusters = set()
    for d in data:
        if d["cluster"] not in used_clusters:
            selected.append(d)
            used_clusters.add(d["cluster"])
    
    # 雷达图角度
    angles = np.linspace(0, 2 * np.pi, len(RADAR_DIMS), endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    for d in selected:
        values = [d.get(dim, 5) for dim in RADAR_DIMS]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=d['district'])
        ax.fill(angles, values, alpha=0.15)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(RADAR_DIMS)
    ax.set_ylim(0, 10)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    os.makedirs("output", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"雷达图已保存 → {save_path}")

# ─────────────────────────────────────────
# 4. 打印最终报告摘要（答辩用）

def plot_folium_map(data: list, save_path: str = "output/hk_style_map.html"):
    import folium
    from folium.plugins import MarkerCluster

    m = folium.Map(
        location=[22.35, 114.17],
        zoom_start=11,
        tiles="CartoDB positron",
    )

    for d in data:
        color = CLUSTER_COLORS[d["cluster"]].lstrip("#")
        cluster_name = CLUSTER_NAMES[d["cluster"]]

        # 雷达维度 HTML
        dims_html = "".join([
            f"<tr><td style='color:#666;padding:2px 8px 2px 0'>{dim}</td>"
            f"<td><div style='background:{'#4A90D9' if d.get(dim,5)>6 else '#DDD'};width:{d.get(dim,5)*16}px;height:10px;border-radius:3px'></div></td>"
            f"<td style='color:#333;padding-left:6px'>{d.get(dim,5)}</td></tr>"
            for dim in RADAR_DIMS
        ])

        popup_html = f"""
        <div style='font-family:sans-serif;width:260px'>
          <div style='background:#{color};color:white;padding:10px 14px;border-radius:6px 6px 0 0'>
            <b style='font-size:15px'>{d['district']}</b><br>
            <span style='font-size:18px;font-weight:bold'>{d['style_label']}</span>
          </div>
          <div style='padding:10px 14px;border:1px solid #eee;border-top:none'>
            <div style='font-size:12px;color:#999;margin-bottom:6px'>🏷 {cluster_name}</div>
            <div style='font-size:12px;color:#555;margin-bottom:8px'>🌍 {d.get('global_analogy','')}</div>
            <table style='font-size:11px;width:100%'>
              {dims_html}
            </table>
          </div>
        </div>
        """

        folium.CircleMarker(
            location=[d["lat"], d["lon"]],
            radius=18,
            color=f"#{color}",
            fill=True,
            fill_color=f"#{color}",
            fill_opacity=0.7,
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=f"{d['district'].split(' ')[0]} · {d['style_label']}",
        ).add_to(m)

        # 区域标注文字
        folium.Marker(
            location=[d["lat"] + 0.008, d["lon"]],
            icon=folium.DivIcon(
                html=f"<div style='font-size:11px;font-weight:bold;color:#{color};white-space:nowrap;text-shadow:1px 1px 0 white,-1px -1px 0 white'>{d['style_label']}</div>",
                icon_size=(100, 20),
                icon_anchor=(50, 10),
            )
        ).add_to(m)

    # 图例
    legend_html = """
    <div style='position:fixed;bottom:30px;left:30px;z-index:1000;background:white;
                padding:12px 16px;border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,.15);
                font-family:sans-serif;font-size:13px'>
      <b style='display:block;margin-bottom:8px'>风格簇类型</b>
    """ + "".join([
        f"<div style='margin:4px 0'><span style='display:inline-block;width:14px;height:14px;background:{v};border-radius:50%;margin-right:8px;vertical-align:middle'></span>{CLUSTER_NAMES[k]}</div>"
        for k, v in CLUSTER_COLORS.items()
    ]) + "</div>"

    m.get_root().html.add_child(folium.Element(legend_html))

    import os; os.makedirs("output", exist_ok=True)
    m.save(save_path)
    print(f"Folium 交互地图已保存 → {save_path}（用浏览器打开）")
    return m


# ─────────────────────────────────────────
# 4. 打印最终报告摘要（答辩用）
# ─────────────────────────────────────────

# ─────────────────────────────────────────

def print_summary_report(data: list):
    print("\n" + "="*60)
    print("  香港城市区域风格画像报告")
    print("="*60)
    for cluster_id, cluster_name in CLUSTER_NAMES.items():
        districts = [d for d in data if d["cluster"] == cluster_id]
        print(f"\n【{cluster_name}】")
        for d in districts:
            print(f"  · {d['district']:<25} → {d['style_label']:<12} {d.get('global_analogy','')}")
    print("\n" + "="*60)


# ─────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────
if __name__ == "__main__":
    import os
    
    # 创建输出目录
    os.makedirs("output", exist_ok=True)
    
    # 尝试读取 CSV
    csv_path = "data/hk_styles_deepseek_with_clusters.csv"
    if not os.path.exists(csv_path):
        csv_path = "data/hk_styles_deepseek.csv"
    
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"✅ 读取数据: {len(df)} 条记录")
        
        data = []
        for _, row in df.iterrows():
            # 跳过无效数据
            if pd.isna(row.get('style_label')):
                continue
            if str(row.get('style_label')) in ['解析失败', '生成失败', 'nan']:
                continue
            
            entry = {
                "district": row['district'],
                "style_label": row.get('style_label', '未知'),
                "cluster": int(row.get('cluster', 0)) if pd.notna(row.get('cluster')) else 0,
                "global_analogy": row.get('global_analogy', ''),
                "商业活力": row.get('dim_商业活力', 5) if pd.notna(row.get('dim_商业活力')) else 5,
                "文化厚度": row.get('dim_文化厚度', 5) if pd.notna(row.get('dim_文化厚度')) else 5,
                "生活烟火": row.get('dim_生活烟火', 5) if pd.notna(row.get('dim_生活烟火')) else 5,
                "科技感": row.get('dim_科技感', 5) if pd.notna(row.get('dim_科技感')) else 5,
                "国际化": row.get('dim_国际化', 5) if pd.notna(row.get('dim_国际化')) else 5,
                "夜间活跃": row.get('dim_夜间活跃', 5) if pd.notna(row.get('dim_夜间活跃')) else 5,
            }
            
            # UMAP 坐标
            if 'umap_x' in row and pd.notna(row['umap_x']):
                entry['umap_x'] = float(row['umap_x'])
                entry['umap_y'] = float(row['umap_y'])
            else:
                # 估算位置
                entry['umap_x'] = (entry['商业活力'] + entry['国际化']) / 2
                entry['umap_y'] = (entry['生活烟火'] + entry['文化厚度']) / 2
            
            # 经纬度
            lat, lon = get_coordinates(entry['district'])
            entry['lat'] = lat
            entry['lon'] = lon
            
            data.append(entry)
        
        print(f"✅ 有效数据: {len(data)} 条")
    else:
        print("⚠️ 未找到 CSV 文件，使用示例数据")
        data = SAMPLE_DATA
    
    # 生成可视化
    print("\n=== 生成雷达图 ===")
    plot_radar(data)
    
    print("\n=== 生成 UMAP 散点图 ===")
    plot_umap_scatter(data)
    
    print("\n=== 生成 Folium 交互地图 ===")
    plot_folium_map(data)
    
    print_summary_report(data)