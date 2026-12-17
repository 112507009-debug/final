"""K-POP 社群熱門話題與輿情分析系統 — Streamlit 互動式儀表板主程式。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_loader import (
    guess_column_mapping,
    load_pasted_texts,
    load_sample_dataset,
    load_uploaded_file,
    standardize_dataframe,
)
from src.keywords import compute_cooccurrence, compute_hashtag_stats, compute_keyword_stats
from src.preprocessor import preprocess_dataframe
from src.sentiment import apply_sentiment
from src.topic_model import fit_topic_model
from src.trends import compute_keyword_trends, compute_time_trends, generate_insight_summary
from src.visualizations import (
    create_wordcloud_figure,
    plot_cooccurrence_network,
    plot_hashtag_bar,
    plot_keyword_bar,
    plot_keyword_trend,
    plot_platform_sentiment,
    plot_sentiment_trend,
    plot_topic_distribution,
    plot_topic_sentiment_bar,
    plot_volume_trend,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_PATH = BASE_DIR / "data" / "sample_idol_events.csv"
KPOP_DICT_PATH = BASE_DIR / "data" / "kpop_dict.txt"
STOPWORDS_PATH = BASE_DIR / "data" / "stopwords_zh.txt"

DEFAULT_PASTE_SAMPLE = (
    "這次新專輯主打歌副歌好洗腦，首場打歌舞台全開麥超穩！ #KPOP回歸 #全開麥\n"
    "售票系統一直轉圈圈當機，沒有實名制根本搶不到票，黃牛太誇張了 #搶票 #黃牛\n"
    "時裝週外媒生圖直出神顏無敵，高訂禮服穿起來很有氛圍感 #生圖直出 #高訂\n"
    "音放運鏡切太快了有點失望，但安可舞台清唱真的實力派 #安可 #音放"
)

st.set_page_config(
    page_title="K-POP 社群熱門話題與輿情分析系統",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stMetric {
        background-color: #F4F8F6;
        border: 1px solid #DCEAE2;
        border-radius: 10px;
        padding: 12px 16px;
    }
    .insight-box {
        background-color: #EDF7F1;
        border-left: 5px solid #2E7D5B;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 16px;
        color: #1F2937;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def prepare_scored_data(
    raw_df: pd.DataFrame,
    extra_stopwords_tuple: tuple[str, ...],
    deduplicate: bool,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """快取資料前處理、斷詞與情緒標註結果，提升側邊欄篩選切換流暢度。"""
    cleaned_df, clean_stats = preprocess_dataframe(
        raw_df,
        dict_path=KPOP_DICT_PATH,
        stopwords_path=STOPWORDS_PATH,
        extra_stopwords=list(extra_stopwords_tuple),
        deduplicate=deduplicate,
    )
    if cleaned_df.empty:
        return cleaned_df, clean_stats
    scored_df = apply_sentiment(cleaned_df)
    return scored_df, clean_stats


def load_source_dataframe() -> pd.DataFrame | None:
    """透過側邊欄讀取使用者選擇的資料來源並完成欄位標準化。"""
    st.sidebar.header("1. 資料來源設定")
    source_mode = st.sidebar.radio(
        "選擇資料匯入方式",
        ("內建 K-POP 示範資料集", "上傳 CSV / JSON 檔案", "貼上評論文字即時分析"),
    )

    if source_mode == "內建 K-POP 示範資料集":
        df = load_sample_dataset(SAMPLE_DATA_PATH)
        mapping = guess_column_mapping(df.columns.tolist())
        return standardize_dataframe(df, mapping)

    if source_mode == "上傳 CSV / JSON 檔案":
        uploaded = st.sidebar.file_uploader("上傳資料檔（CSV 或 JSON）", type=["csv", "json"])
        if uploaded is None:
            st.info("請於左側上傳 CSV 或 JSON 檔案（需至少包含貼文文字欄位），或先切換至『內建 K-POP 示範資料集』體驗完整儀表板。")
            return None

        raw_df = load_uploaded_file(uploaded)
        if raw_df.empty:
            st.warning("上傳的檔案沒有任何資料列。")
            return None

        cols = raw_df.columns.tolist()
        guessed = guess_column_mapping(cols)
        none_opt = "（不使用）"

        with st.sidebar.expander("欄位對應設定", expanded=True):
            text_col = st.selectbox(
                "貼文文字欄位（必要）",
                options=cols,
                index=cols.index(guessed["text"]) if guessed["text"] in cols else 0,
            )
            opt_cols = [none_opt] + cols
            ts_col = st.selectbox(
                "時間欄位（選填）",
                options=opt_cols,
                index=opt_cols.index(guessed["timestamp"]) if guessed["timestamp"] in cols else 0,
            )
            topic_col = st.selectbox(
                "事件/主題欄位（選填）",
                options=opt_cols,
                index=opt_cols.index(guessed["topic"]) if guessed["topic"] in cols else 0,
            )
            platform_col = st.selectbox(
                "平台來源欄位（選填）",
                options=opt_cols,
                index=opt_cols.index(guessed["platform"]) if guessed["platform"] in cols else 0,
            )
            likes_col = st.selectbox(
                "互動數欄位（選填）",
                options=opt_cols,
                index=opt_cols.index(guessed["likes"]) if guessed["likes"] in cols else 0,
            )

        mapping = {
            "text": text_col,
            "timestamp": None if ts_col == none_opt else ts_col,
            "topic": None if topic_col == none_opt else topic_col,
            "platform": None if platform_col == none_opt else platform_col,
            "likes": None if likes_col == none_opt else likes_col,
        }
        return standardize_dataframe(raw_df, mapping)

    pasted_text = st.sidebar.text_area(
        "每行輸入一則貼文或留言",
        value=DEFAULT_PASTE_SAMPLE,
        height=170,
    )
    custom_topic = st.sidebar.text_input("自訂分析主題名稱", value="即時貼文分析")
    return load_pasted_texts(pasted_text, topic_name=custom_topic)


def apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """套用事件、平台、時間區間與關鍵字篩選。"""
    st.sidebar.header("2. 條件篩選")
    filtered = df.copy()

    topics = sorted(filtered["topic"].dropna().unique().tolist())
    if len(topics) > 1:
        selected_topics = st.sidebar.multiselect("篩選事件 / 主題", options=topics, default=topics)
        filtered = filtered[filtered["topic"].isin(selected_topics)]

    platforms = sorted(filtered["platform"].dropna().unique().tolist())
    if len(platforms) > 1:
        selected_platforms = st.sidebar.multiselect("篩選社群平台", options=platforms, default=platforms)
        filtered = filtered[filtered["platform"].isin(selected_platforms)]

    if "timestamp" in filtered.columns and filtered["timestamp"].notna().any():
        valid_dates = filtered["timestamp"].dropna().dt.date
        min_date, max_date = valid_dates.min(), valid_dates.max()
        if min_date < max_date:
            date_range = st.sidebar.date_input("篩選時間區間", value=(min_date, max_date), min_value=min_date, max_value=max_date)
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start_d, end_d = date_range
                filtered = filtered[
                    filtered["timestamp"].isna()
                    | ((filtered["timestamp"].dt.date >= start_d) & (filtered["timestamp"].dt.date <= end_d))
                ]

    search_kw = st.sidebar.text_input("搜尋特定關鍵字（可留空）", placeholder="例如：全開麥、黃牛、生圖")
    if search_kw.strip():
        filtered = filtered[filtered["text"].str.contains(search_kw.strip(), case=False, na=False)]

    return filtered.reset_index(drop=True)


def main() -> None:
    st.title("🎤 K-POP 社群熱門話題與輿情分析系統")
    st.caption(
        "整合繁體中文斷詞、TF-IDF 關鍵字探勘、文字雲、詞彙共現網路、NMF 話題分群與時間趨勢追蹤。"
        "（註：情緒與主題結果由文字分析模型依詞彙特徵推估，僅供觀察整體輿情趨勢，不代表作者真實感受。）"
    )

    try:
        raw_df = load_source_dataframe()
    except Exception as exc:
        st.error(f"讀取資料時發生錯誤：{exc}")
        return

    if raw_df is None or raw_df.empty:
        return

    st.sidebar.header("3. 文字分析引擎參數")
    deduplicate = st.sidebar.checkbox("自動移除重複貼文", value=True)
    n_topics = st.sidebar.slider("自動話題分群數 (NMF)", min_value=2, max_value=6, value=3)
    extra_sw_raw = st.sidebar.text_input("額外停用詞（以逗號分隔）", placeholder="例如：真的, 超級, 這次")
    extra_stopwords = tuple(w.strip() for w in extra_sw_raw.replace("，", ",").split(",") if w.strip())

    scored_df, clean_stats = prepare_scored_data(
        raw_df,
        extra_stopwords_tuple=extra_stopwords,
        deduplicate=deduplicate,
    )
    if scored_df.empty:
        st.warning("資料清理後沒有剩餘有效文字內容，請檢查輸入資料。")
        return

    filtered_df = apply_sidebar_filters(scored_df)

    if filtered_df.empty:
        st.warning("目前篩選條件下沒有符合的貼文，請放寬側邊欄的篩選條件。")
        return

    analyzed_df, topic_summary_df = fit_topic_model(filtered_df, n_topics=n_topics)
    keyword_df = compute_keyword_stats(analyzed_df, top_n=40)
    hashtag_df = compute_hashtag_stats(analyzed_df, top_n=15)

    # KPI 摘要列
    pos_pct = round((analyzed_df["sentiment_label"] == "正向").mean() * 100, 1)
    neg_pct = round((analyzed_df["sentiment_label"] == "負向").mean() * 100, 1)
    top_kw = str(keyword_df["keyword"].iloc[0]) if not keyword_df.empty else "無"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("有效貼文數", f"{len(analyzed_df)} 則", delta=f"去重 {clean_stats['dedup_removed']} 則" if clean_stats["dedup_removed"] else None)
    c2.metric("正向情緒占比", f"{pos_pct}%")
    c3.metric("負向情緒占比", f"{neg_pct}%")
    c4.metric("最熱門關鍵字", top_kw)

    summary_text = generate_insight_summary(analyzed_df, keyword_df, topic_summary_df)
    st.markdown(f'<div class="insight-box"><b>🔍 自動輿情摘要：</b>{summary_text}</div>', unsafe_allow_html=True)

    # 四大分頁儀表板
    tab_trends, tab_keywords, tab_topics, tab_data = st.tabs(
        ["📈 熱門趨勢與平台", "☁️ 關鍵字、文字雲與關聯", "🗂️ 話題分類與內容", "📋 資料明細與匯出"]
    )

    with tab_trends:
        has_time = "timestamp" in analyzed_df.columns and analyzed_df["timestamp"].notna().any()
        if not has_time:
            st.info("目前資料集未包含有效時間欄位，因此略過時間趨勢圖；以下提供各來源平台比較。")
        else:
            freq_label = st.radio("時間統計顆粒度", ("依日統計", "依小時統計"), horizontal=True)
            freq_code = "D" if freq_label == "依日統計" else "H"
            trend_df = compute_time_trends(analyzed_df, freq=freq_code)

            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.plotly_chart(plot_volume_trend(trend_df), use_container_width=True)
            with col_t2:
                st.plotly_chart(plot_sentiment_trend(trend_df), use_container_width=True)

            if not keyword_df.empty:
                kw_options = keyword_df["keyword"].head(15).tolist()
                default_kws = kw_options[:4]
                selected_kws = st.multiselect("選擇要追蹤熱度變化的關鍵字", options=kw_options, default=default_kws)
                if selected_kws:
                    kw_trend_df = compute_keyword_trends(analyzed_df, selected_kws, freq=freq_code)
                    st.plotly_chart(plot_keyword_trend(kw_trend_df), use_container_width=True)

        st.plotly_chart(plot_platform_sentiment(analyzed_df), use_container_width=True)

    with tab_keywords:
        if keyword_df.empty:
            st.info("斷詞後沒有足夠的關鍵字可供統計。")
        else:
            wc_col, bar_col = st.columns([1.05, 1])
            with wc_col:
                st.subheader("熱門關鍵字文字雲")
                wc_weight = st.radio("文字雲權重依據", ("詞頻 (Count)", "TF-IDF 重要度"), horizontal=True)
                weight_key = "count" if "詞頻" in wc_weight else "tfidf_score"
                wc_fig = create_wordcloud_figure(keyword_df, weight_col=weight_key)
                if wc_fig is not None:
                    st.pyplot(wc_fig, use_container_width=True)
                else:
                    st.warning("目前環境未偵測到繁體中文字型，無法繪製圖片文字雲；請參考右側互動排行圖表。")

            with bar_col:
                metric_choice = st.radio("長條圖排序依據", ("出現次數", "TF-IDF 權重"), horizontal=True)
                metric_key = "count" if metric_choice == "出現次數" else "tfidf_score"
                top_n = st.slider("顯示前 N 名關鍵字", min_value=5, max_value=25, value=15)
                st.plotly_chart(plot_keyword_bar(keyword_df, metric=metric_key, top_n=top_n), use_container_width=True)

            st.divider()
            co_col, tag_col = st.columns([1.35, 1])
            with co_col:
                min_edge = st.slider("詞彙共現最低門檻（共同出現貼文數）", min_value=1, max_value=6, value=2)
                nodes_df, edges_df = compute_cooccurrence(analyzed_df, top_k_words=24, min_edge_weight=min_edge)
                if edges_df.empty:
                    st.info("在目前的門檻下沒有符合的共現詞對，可試著調低最低門檻。")
                else:
                    st.plotly_chart(plot_cooccurrence_network(nodes_df, edges_df), use_container_width=True)

            with tag_col:
                if hashtag_df.empty:
                    st.info("目前貼文中未偵測到 #Hashtag 標籤。")
                else:
                    st.plotly_chart(plot_hashtag_bar(hashtag_df), use_container_width=True)

    with tab_topics:
        if topic_summary_df.empty:
            st.info("目前資料量不足以進行話題分群。")
        else:
            t_col1, t_col2 = st.columns(2)
            with t_col1:
                st.plotly_chart(plot_topic_distribution(topic_summary_df), use_container_width=True)
            with t_col2:
                st.plotly_chart(plot_topic_sentiment_bar(analyzed_df), use_container_width=True)

            st.subheader("各話題重點關鍵字與代表性貼文")
            for _, row in topic_summary_df.iterrows():
                with st.expander(f"{row['topic_label']} — 共 {row['count']} 則（{row['percentage']}%）", expanded=True):
                    st.markdown(f"**代表關鍵字：** `{row['top_keywords']}`")
                    st.markdown(f"**代表性貼文：** {row['sample_post']}")

    with tab_data:
        st.markdown(
            f"**前處理摘要：** 原始匯入 `{clean_stats['raw_count']}` 則 → "
            f"移除空白 `{clean_stats['empty_removed']}` 則 → "
            f"移除重複 `{clean_stats['dedup_removed']}` 則 → "
            f"目前篩選顯示 `{len(analyzed_df)}` 則"
        )
        display_df = analyzed_df[
            ["timestamp", "platform", "topic", "predicted_topic", "sentiment_label", "sentiment_score", "likes", "text", "tokens_str"]
        ].rename(
            columns={
                "timestamp": "發文時間",
                "platform": "平台",
                "topic": "原始事件",
                "predicted_topic": "模型分群話題",
                "sentiment_label": "情緒標籤",
                "sentiment_score": "情緒分數",
                "likes": "互動數",
                "text": "貼文內容",
                "tokens_str": "斷詞結果",
            }
        )
        st.dataframe(display_df, use_container_width=True, height=420)

        csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 下載完整分析結果 (CSV)",
            data=csv_bytes,
            file_name="kpop_sentiment_analysis_results.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
