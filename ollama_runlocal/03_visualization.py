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
matplotlib.rcParams['font.family'] = ['Noto Sans CJK SC', 'PingFang SC', 'Microsoft YaHei', 'sans-serif']

# ─────────────────────────────────────────
# 颜色方案（每个聚类一种颜色）
# ─────────────────────────────────────────
CLUSTER_COLORS = {0: "#4A90D9", 1: "#E8593C", 2: "#27AE8A", 3: "#F5A623"}
CLUSTER_NAMES  = {0: "国际商务型", 1: "市井烟火型", 2: "科技宜居型", 3: "旅游文化型"}

# 示例数据（实际从 hk_district_clusters.csv 读取）
SAMPLE_DATA = [
    {"district": "中环 Central",       "style_label": "金融精英感", "cluster": 0, "umap_x": 1.2, "umap_y": 0.8,
     "商业活力": 9, "文化厚度": 6, "生活烟火": 3, "科技感": 5, "国际化": 9, "夜间活跃": 6,
     "lat": 22.2820, "lon": 114.1588, "global_analogy": "类似伦敦金融城"},
    {"district": "旺角 Mongkok",        "style_label": "潮流市井气", "cluster": 1, "umap_x": -1.5, "umap_y": 1.2,
     "商业活力": 8, "文化厚度": 7, "生活烟火": 9, "科技感": 2, "国际化": 5, "夜间活跃": 9,
     "lat": 22.3193, "lon": 114.1694, "global_analogy": "类似东京下北泽"},
    {"district": "铜锣湾 Causeway Bay", "style_label": "时尚购物港", "cluster": 0, "umap_x": 0.8, "umap_y": -0.5,
     "商业活力": 10, "文化厚度": 4, "生活烟火": 6, "科技感": 3, "国际化": 8, "夜间活跃": 8,
     "lat": 22.2807, "lon": 114.1845, "global_analogy": "类似首尔明洞"},
    {"district": "尖沙咀 TST",          "style_label": "文化旅游港", "cluster": 3, "umap_x": 0.3, "umap_y": -1.8,
     "商业活力": 7, "文化厚度": 8, "生活烟火": 5, "国际化": 9, "科技感": 3, "夜间活跃": 7,
     "lat": 22.2988, "lon": 114.1722, "global_analogy": "类似巴塞罗那老城"},
    {"district": "深水埗 SSP",          "style_label": "草根烟火气", "cluster": 1, "umap_x": -1.8, "umap_y": -0.2,
     "商业活力": 6, "文化厚度": 8, "生活烟火": 10, "科技感": 2, "国际化": 3, "夜间活跃": 6,
     "lat": 22.3300, "lon": 114.1628, "global_analogy": "类似东京谷根千"},
    {"district": "将军澳 TKO",          "style_label": "新市镇活力", "cluster": 2, "umap_x": 2.1, "umap_y": 1.5,
     "商业活力": 5, "文化厚度": 3, "生活烟火": 6, "科技感": 6, "国际化": 4, "夜间活跃": 4,
     "lat": 22.3050, "lon": 114.2600, "global_analogy": "类似新加坡榜鹅"},
    {"district": "大埔 Tai Po",         "style_label": "田园悠闲感", "cluster": 2, "umap_x": 2.5, "umap_y": 0.3,
     "商业活力": 3, "文化厚度": 5, "生活烟火": 8, "科技感": 2, "国际化": 2, "夜间活跃": 2,
     "lat": 22.4500, "lon": 114.1640, "global_analogy": "类似京都岚山"},
    {"district": "科学园 Science Park", "style_label": "科创极客范", "cluster": 2, "umap_x": 1.9, "umap_y": 2.2,
     "商业活力": 5, "文化厚度": 4, "生活烟火": 2, "科技感": 10, "国际化": 7, "夜间活跃": 3,
     "lat": 22.4327, "lon": 114.2085, "global_analogy": "类似深圳南山"},
    {"district": "观塘 Kwun Tong",      "style_label": "创意转型区", "cluster": 3, "umap_x": -0.5, "umap_y": -1.2,
     "商业活力": 6, "文化厚度": 7, "生活烟火": 7, "科技感": 5, "国际化": 4, "夜间活跃": 5,
     "lat": 22.3120, "lon": 114.2260, "global_analogy": "类似上海M50创意园"},
    {"district": "元朗 Yuen Long",      "style_label": "本土生活圈", "cluster": 1, "umap_x": -2.2, "umap_y": 0.8,
     "商业活力": 4, "文化厚度": 5, "生活烟火": 10, "科技感": 1, "国际化": 2, "夜间活跃": 4,
     "lat": 22.4445, "lon": 114.0220, "global_analogy": "类似广州老西关"},
]

RADAR_DIMS = ["商业活力", "文化厚度", "生活烟火", "科技感", "国际化", "夜间活跃"]


# ─────────────────────────────────────────
# 1. 雷达图：选取代表性区域对比
# ─────────────────────────────────────────

def plot_radar(data: list, selected_districts: list = None, save_path: str = "output/radar_chart.png"):
    if selected_districts is None:
        selected_districts = ["中环 Central", "旺角 Mongkok", "科学园 Science Park", "大埔 Tai Po"]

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
# 3. Folium 交互地图
# ─────────────────────────────────────────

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
    # 实际使用时从 CSV 读取：
    # df = pd.read_csv("data/hk_district_clusters.csv")
    # data = df.to_dict("records")
    data = SAMPLE_DATA

    print("=== 生成雷达图 ===")
    plot_radar(data, selected_districts=["中环 Central", "旺角 Mongkok", "科学园 Science Park", "大埔 Tai Po"])

    print("\n=== 生成 UMAP 散点图 ===")
    plot_umap_scatter(data)

    print("\n=== 生成 Folium 交互地图 ===")
    plot_folium_map(data)

    print_summary_report(data)
