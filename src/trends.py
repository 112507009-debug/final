"""時間趨勢彙整與自動化研究摘要生成模組。"""

from __future__ import annotations

import pandas as pd


def compute_time_trends(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """依指定時間顆粒度（D=每日 / H=每小時）統計貼文量、情緒分布與互動熱度。"""
    if df.empty or "timestamp" not in df.columns:
        return pd.DataFrame(columns=["period", "sentiment_label", "post_count", "likes_sum"])

    timed = df[df["timestamp"].notna()].copy()
    if timed.empty:
        return pd.DataFrame(columns=["period", "sentiment_label", "post_count", "likes_sum"])

    floor_freq = "h" if freq.upper() == "H" else "D"
    timed["period"] = timed["timestamp"].dt.floor(floor_freq)

    grouped = (
        timed.groupby(["period", "sentiment_label"], as_index=False)
        .agg(post_count=("text", "count"), likes_sum=("likes", "sum"))
        .sort_values("period")
    )
    return grouped.reset_index(drop=True)


def compute_keyword_trends(df: pd.DataFrame, keywords: list[str], freq: str = "D") -> pd.DataFrame:
    """追蹤指定關鍵字在不同時間區段的討論出現次數變化。"""
    if df.empty or not keywords or "timestamp" not in df.columns:
        return pd.DataFrame(columns=["period", "keyword", "count"])

    timed = df[df["timestamp"].notna()].copy()
    if timed.empty:
        return pd.DataFrame(columns=["period", "keyword", "count"])

    floor_freq = "h" if freq.upper() == "H" else "D"
    timed["period"] = timed["timestamp"].dt.floor(floor_freq)

    rows: list[dict[str, object]] = []
    all_periods = sorted(timed["period"].unique())

    for period in all_periods:
        period_tokens = timed.loc[timed["period"] == period, "tokens"]
        for kw in keywords:
            cnt = sum(1 for toks in period_tokens if kw in toks)
            rows.append({"period": period, "keyword": kw, "count": cnt})

    return pd.DataFrame(rows)


def generate_insight_summary(
    df: pd.DataFrame,
    keyword_df: pd.DataFrame,
    topic_df: pd.DataFrame,
) -> str:
    """根據當前篩選後的分析結果，自動生成一份簡潔的文字研究摘要。"""
    if df.empty:
        return "目前篩選條件下沒有符合的貼文資料，請調整側邊欄篩選條件或匯入新的資料集。"

    total = len(df)
    pos_pct = round((df["sentiment_label"] == "正向").mean() * 100, 1)
    neg_pct = round((df["sentiment_label"] == "負向").mean() * 100, 1)
    neu_pct = round(max(0.0, 100.0 - pos_pct - neg_pct), 1)

    if pos_pct > neg_pct + 10:
        tone = f"整體討論偏**正向主導**（正向 {pos_pct}% / 中性 {neu_pct}% / 負向 {neg_pct}%）"
    elif neg_pct > pos_pct + 10:
        tone = f"整體討論偏**負向爭議較多**（負向 {neg_pct}% / 中性 {neu_pct}% / 正向 {pos_pct}%）"
    else:
        tone = f"正負討論聲量**呈現拉鋸**（正向 {pos_pct}% / 中性 {neu_pct}% / 負向 {neg_pct}%）"

    top_kws = "、".join(keyword_df["keyword"].head(5).tolist()) if not keyword_df.empty else "暫無明顯熱詞"
    top_topic = str(topic_df["topic_label"].iloc[0]) if not topic_df.empty else "綜合討論"

    time_part = ""
    if "timestamp" in df.columns and df["timestamp"].notna().any():
        valid_ts = df[df["timestamp"].notna()].copy()
        valid_ts["day"] = valid_ts["timestamp"].dt.strftime("%Y-%m-%d")
        day_counts = valid_ts["day"].value_counts()
        peak_day = day_counts.index[0]
        peak_cnt = int(day_counts.iloc[0])
        min_day = valid_ts["day"].min()
        max_day = valid_ts["day"].max()
        time_part = f"資料涵蓋期間為 **{min_day} ～ {max_day}**，其中討論聲量高峰落在 **{peak_day}**（單日 {peak_cnt} 則）。"

    return (
        f"本次共分析 **{total} 則**有效社群貼文。{time_part}"
        f"{tone}。最常出現的核心關鍵字為 **{top_kws}**，"
        f"系統自動歸納聲量最高的主題面向為「**{top_topic}**」。"
    )
