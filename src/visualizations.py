"""互動式 Plotly 圖表與繁體中文文字雲視覺化模組。"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud

SENTIMENT_COLORS = {
    "正向": "#2E7D5B",
    "中性": "#64748B",
    "負向": "#DC2626",
}


def find_cjk_font() -> str | None:
    """自動尋找 Windows 與 Linux（含 Streamlit Cloud）可用的繁體中文字型路徑。"""
    candidate_paths = [
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\kaiu.ttf",
        r"C:\Windows\Fonts\mingliu.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path_str in candidate_paths:
        if Path(path_str).exists():
            return path_str

    linux_font_dir = Path("/usr/share/fonts")
    if linux_font_dir.exists():
        for pattern in ("*Noto*CJK*.ttc", "*Noto*CJK*.otf", "*CJK*.ttc", "*zenhei*.ttc"):
            matches = list(linux_font_dir.rglob(pattern))
            if matches:
                return str(matches[0])
    return None


def create_wordcloud_figure(keyword_df: pd.DataFrame, weight_col: str = "count") -> plt.Figure | None:
    """依關鍵字統計產出繁體中文文字雲；若系統無可用 CJK 字型則回傳 None。"""
    if keyword_df.empty:
        return None

    font_path = find_cjk_font()
    if not font_path:
        return None

    freq_map = {
        str(row["keyword"]): max(float(row[weight_col]), 0.0001)
        for _, row in keyword_df.iterrows()
        if str(row["keyword"]).strip()
    }
    if not freq_map:
        return None

    wc = WordCloud(
        font_path=font_path,
        width=960,
        height=480,
        background_color="white",
        colormap="viridis",
        max_words=80,
        prefer_horizontal=0.85,
        margin=6,
    ).generate_from_frequencies(freq_map)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    return fig


def plot_volume_trend(trend_df: pd.DataFrame) -> go.Figure:
    """繪製總討論量與互動熱度時間趨勢折線圖。"""
    daily = (
        trend_df.groupby("period", as_index=False)
        .agg(post_count=("post_count", "sum"), likes_sum=("likes_sum", "sum"))
        .sort_values("period")
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily["period"],
            y=daily["post_count"],
            mode="lines+markers",
            name="貼文討論數",
            line=dict(color="#2E7D5B", width=3),
            marker=dict(size=7),
            hovertemplate="時間：%{x}<br>貼文數：%{y} 則<extra></extra>",
        )
    )
    fig.update_layout(
        title="社群討論聲量時間趨勢",
        xaxis_title="時間",
        yaxis_title="貼文數量（則）",
        template="plotly_white",
        height=370,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_sentiment_trend(trend_df: pd.DataFrame) -> go.Figure:
    """繪製正負向與中性情緒隨時間變化的堆疊面積/長條圖。"""
    fig = px.bar(
        trend_df,
        x="period",
        y="post_count",
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        category_orders={"sentiment_label": ["正向", "中性", "負向"]},
        title="各時段情緒傾向分布變化",
        labels={"period": "時間", "post_count": "貼文數量（則）", "sentiment_label": "情緒傾向"},
        template="plotly_white",
        height=370,
    )
    fig.update_layout(barmode="stack", margin=dict(l=20, r=20, t=50, b=20), legend_title_text="情緒")
    return fig


def plot_keyword_trend(kw_trend_df: pd.DataFrame) -> go.Figure:
    """繪製選定關鍵字的聲量時間走勢比較圖。"""
    fig = px.line(
        kw_trend_df,
        x="period",
        y="count",
        color="keyword",
        markers=True,
        title="熱門關鍵字出現頻率趨勢比較",
        labels={"period": "時間", "count": "出現貼文數", "keyword": "關鍵字"},
        template="plotly_white",
        height=370,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), legend_title_text="關鍵字")
    return fig


def plot_keyword_bar(keyword_df: pd.DataFrame, metric: str = "count", top_n: int = 15) -> go.Figure:
    """繪製熱門關鍵字水平長條圖（支援切換詞頻或 TF-IDF）。"""
    subset = keyword_df.sort_values(metric, ascending=False).head(top_n).sort_values(metric, ascending=True)
    x_label = "出現次數" if metric == "count" else "平均 TF-IDF 權重"
    title = f"Top {len(subset)} 熱門關鍵字排行（{'詞頻' if metric == 'count' else 'TF-IDF 重要度'}）"

    fig = px.bar(
        subset,
        x=metric,
        y="keyword",
        orientation="h",
        text=metric,
        color=metric,
        color_continuous_scale="Tealgrn",
        title=title,
        labels={"keyword": "關鍵字", metric: x_label},
        template="plotly_white",
        height=440,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, margin=dict(l=20, r=30, t=50, b=20))
    return fig


def plot_hashtag_bar(hashtag_df: pd.DataFrame) -> go.Figure:
    """繪製 #Hashtag 熱門標籤排行圖。"""
    subset = hashtag_df.sort_values("count", ascending=True)
    fig = px.bar(
        subset,
        x="count",
        y="hashtag",
        orientation="h",
        text="count",
        title="熱門 #Hashtag 標籤統計",
        labels={"hashtag": "標籤", "count": "出現次數"},
        color_discrete_sequence=["#0EA5E9"],
        template="plotly_white",
        height=400,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(margin=dict(l=20, r=30, t=50, b=20))
    return fig


def plot_cooccurrence_network(nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> go.Figure:
    """使用輕量力導向佈局繪製詞彙共現關聯網路圖。"""
    words = nodes_df["word"].tolist()
    n = len(words)
    if n == 0:
        return go.Figure()

    # 初始化為圓形座標，再執行簡易 Fruchterman-Reingold 迭代讓關聯緊密的詞群聚
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False)
    pos = {w: np.array([math.cos(a), math.sin(a)], dtype=float) for w, a in zip(words, angles)}
    word_to_idx = {w: i for i, w in enumerate(words)}

    coords = np.array([pos[w] for w in words])
    k = 1.2 / math.sqrt(max(n, 1))
    for _ in range(45):
        disp = np.zeros_like(coords)
        for i in range(n):
            diff = coords[i] - coords
            dist = np.linalg.norm(diff, axis=1) + 1e-6
            repulse = (k * k / dist)[:, None] * (diff / dist[:, None])
            repulse[i] = 0.0
            disp[i] += repulse.sum(axis=0)
        for _, row in edges_df.iterrows():
            u = word_to_idx[row["source"]]
            v = word_to_idx[row["target"]]
            delta = coords[u] - coords[v]
            dist = float(np.linalg.norm(delta)) + 1e-6
            attract = (dist * dist / k) * (delta / dist) * min(2.0, 0.4 + 0.15 * float(row["weight"]))
            disp[u] -= attract
            disp[v] += attract
        step_norm = np.linalg.norm(disp, axis=1, keepdims=True) + 1e-6
        coords += np.minimum(step_norm, 0.08) * (disp / step_norm)
        coords -= coords.mean(axis=0)

    pos = {w: coords[i] for i, w in enumerate(words)}

    edge_traces: list[go.Scatter] = []
    max_w = max(float(edges_df["weight"].max()), 1.0)
    for _, row in edges_df.iterrows():
        x0, y0 = pos[row["source"]]
        x1, y1 = pos[row["target"]]
        width = 1.0 + 4.0 * (float(row["weight"]) / max_w)
        edge_traces.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=width, color="rgba(100, 116, 139, 0.38)"),
                hoverinfo="none",
                showlegend=False,
            )
        )

    freq_map = dict(zip(nodes_df["word"], nodes_df["freq"]))
    max_freq = max(freq_map.values()) if freq_map else 1
    node_trace = go.Scatter(
        x=[pos[w][0] for w in words],
        y=[pos[w][1] for w in words],
        mode="markers+text",
        text=words,
        textposition="top center",
        textfont=dict(size=12, color="#1F2937"),
        marker=dict(
            size=[14 + 24 * (freq_map[w] / max_freq) for w in words],
            color=[freq_map[w] for w in words],
            colorscale="Tealgrn",
            line=dict(width=1.5, color="#FFFFFF"),
            showscale=True,
            colorbar=dict(title="詞頻", thickness=12),
        ),
        hovertemplate="關鍵字：%{text}<br>出現貼文數：%{marker.color}<extra></extra>",
        showlegend=False,
    )

    fig = go.Figure(data=[*edge_traces, node_trace])
    fig.update_layout(
        title="關鍵字共現關聯網路圖（連線越粗代表越常同時被討論）",
        template="plotly_white",
        height=500,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=15, r=15, t=50, b=15),
    )
    return fig


def plot_topic_distribution(topic_df: pd.DataFrame) -> go.Figure:
    """繪製自動分群話題占比甜甜圈圖。"""
    fig = px.pie(
        topic_df,
        names="topic_label",
        values="count",
        hole=0.42,
        title="話題分類聲量占比",
        color_discrete_sequence=px.colors.qualitative.Set2,
        template="plotly_white",
        height=380,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), showlegend=False)
    return fig


def plot_topic_sentiment_bar(df: pd.DataFrame) -> go.Figure:
    """繪製各話題下的正負情緒交叉分布圖。"""
    grouped = (
        df.groupby(["predicted_topic", "sentiment_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    fig = px.bar(
        grouped,
        x="predicted_topic",
        y="count",
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        category_orders={"sentiment_label": ["正向", "中性", "負向"]},
        title="各話題情緒傾向比較",
        labels={"predicted_topic": "話題分類", "count": "貼文數", "sentiment_label": "情緒傾向"},
        template="plotly_white",
        height=380,
    )
    fig.update_layout(barmode="group", margin=dict(l=20, r=20, t=50, b=20), legend_title_text="情緒")
    return fig


def plot_platform_sentiment(df: pd.DataFrame) -> go.Figure:
    """繪製不同社群平台的討論量與情緒比較圖。"""
    grouped = (
        df.groupby(["platform", "sentiment_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    fig = px.bar(
        grouped,
        x="platform",
        y="count",
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        category_orders={"sentiment_label": ["正向", "中性", "負向"]},
        title="各社群平台討論量與情緒比較",
        labels={"platform": "社群平台", "count": "貼文數", "sentiment_label": "情緒傾向"},
        template="plotly_white",
        height=360,
    )
    fig.update_layout(barmode="stack", margin=dict(l=20, r=20, t=50, b=20), legend_title_text="情緒")
    return fig
