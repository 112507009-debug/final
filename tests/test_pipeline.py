"""核心文字前處理、關鍵字、話題分群與情緒分析模組單元測試。"""

from pathlib import Path

import pandas as pd

from src.data_loader import guess_column_mapping, load_sample_dataset, standardize_dataframe
from src.keywords import compute_cooccurrence, compute_hashtag_stats, compute_keyword_stats
from src.preprocessor import preprocess_dataframe
from src.sentiment import analyze_sentiment, apply_sentiment
from src.topic_model import fit_topic_model
from src.trends import compute_time_trends, generate_insight_summary

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_sample_pipeline_end_to_end() -> None:
    raw_df = load_sample_dataset(ROOT_DIR / "data" / "sample_idol_events.csv")
    mapping = guess_column_mapping(raw_df.columns.tolist())
    std_df = standardize_dataframe(raw_df, mapping)

    assert not std_df.empty
    assert set(["text", "timestamp", "topic", "platform", "likes"]).issubset(std_df.columns)

    cleaned_df, stats = preprocess_dataframe(
        std_df,
        dict_path=ROOT_DIR / "data" / "kpop_dict.txt",
        stopwords_path=ROOT_DIR / "data" / "stopwords_zh.txt",
    )
    assert stats["final_count"] > 50

    sentiment_df = apply_sentiment(cleaned_df)
    assert set(sentiment_df["sentiment_label"]).issubset({"正向", "中性", "負向"})

    topic_df, summary_df = fit_topic_model(sentiment_df, n_topics=3)
    assert not summary_df.empty
    assert "predicted_topic" in topic_df.columns

    kw_df = compute_keyword_stats(topic_df, top_n=15)
    tag_df = compute_hashtag_stats(topic_df, top_n=10)
    nodes_df, edges_df = compute_cooccurrence(topic_df, top_k_words=20, min_edge_weight=2)
    trend_df = compute_time_trends(topic_df, freq="D")
    insight = generate_insight_summary(topic_df, kw_df, summary_df)

    assert not kw_df.empty
    assert not tag_df.empty
    assert not nodes_df.empty and not edges_df.empty
    assert not trend_df.empty
    assert "有效社群貼文" in insight


def test_sentiment_negation_and_small_dataset() -> None:
    pos_label, pos_score = analyze_sentiment(["全開麥", "超", "穩"])
    neg_label, neg_score = analyze_sentiment(["黃牛", "當機", "失望"])
    flipped_label, _ = analyze_sentiment(["不", "喜歡"])

    assert pos_label == "正向" and pos_score > 0
    assert neg_label == "負向" and neg_score < 0
    assert flipped_label == "負向"

    tiny_df = pd.DataFrame({"text": ["安可舞台好好聽", "搶票系統當機了"]})
    tiny_std = standardize_dataframe(tiny_df, {"text": "text"})
    tiny_clean, _ = preprocess_dataframe(tiny_std, dict_path=ROOT_DIR / "data" / "kpop_dict.txt")
    tiny_sent = apply_sentiment(tiny_clean)
    _, tiny_summary = fit_topic_model(tiny_sent, n_topics=3)
    assert not tiny_summary.empty
