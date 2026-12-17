"""熱門關鍵字（詞頻 / TF-IDF）、Hashtag 統計與詞彙共現關聯模組。"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def compute_keyword_stats(df: pd.DataFrame, top_n: int = 30) -> pd.DataFrame:
    """統計高頻關鍵字與 TF-IDF 重要度分數。"""
    if df.empty or "tokens" not in df.columns:
        return pd.DataFrame(columns=["keyword", "count", "doc_freq", "tfidf_score"])

    term_freq: Counter[str] = Counter()
    doc_freq: Counter[str] = Counter()

    for tokens in df["tokens"]:
        if not tokens:
            continue
        term_freq.update(tokens)
        doc_freq.update(set(tokens))

    if not term_freq:
        return pd.DataFrame(columns=["keyword", "count", "doc_freq", "tfidf_score"])

    valid_docs = df["tokens_str"][df["tokens_str"].str.len() > 0].tolist()
    tfidf_scores: dict[str, float] = {}
    if valid_docs:
        vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)
        matrix = vectorizer.fit_transform(valid_docs)
        feature_names = vectorizer.get_feature_names_out()
        mean_weights = matrix.mean(axis=0).A1
        tfidf_scores = {word: float(score) for word, score in zip(feature_names, mean_weights)}

    rows = [
        {
            "keyword": word,
            "count": count,
            "doc_freq": doc_freq[word],
            "tfidf_score": round(tfidf_scores.get(word, 0.0), 4),
        }
        for word, count in term_freq.most_common(top_n * 2)
    ]
    result = pd.DataFrame(rows).sort_values(by=["count", "tfidf_score"], ascending=False).head(top_n)
    return result.reset_index(drop=True)


def compute_hashtag_stats(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """統計最常出現的 #Hashtag 標籤排行。"""
    if df.empty or "hashtags" not in df.columns:
        return pd.DataFrame(columns=["hashtag", "count"])

    counter: Counter[str] = Counter()
    for tags in df["hashtags"]:
        if tags:
            counter.update(f"#{tag}" for tag in tags)

    if not counter:
        return pd.DataFrame(columns=["hashtag", "count"])

    rows = [{"hashtag": tag, "count": cnt} for tag, cnt in counter.most_common(top_n)]
    return pd.DataFrame(rows)


def compute_cooccurrence(
    df: pd.DataFrame,
    top_k_words: int = 24,
    min_edge_weight: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """計算高頻關鍵字之間的共現關聯（同一則貼文中共同出現次數）。"""
    if df.empty or "tokens" not in df.columns:
        return (
            pd.DataFrame(columns=["word", "freq"]),
            pd.DataFrame(columns=["source", "target", "weight"]),
        )

    word_counts: Counter[str] = Counter()
    for tokens in df["tokens"]:
        if tokens:
            word_counts.update(set(tokens))

    top_words = {word for word, _ in word_counts.most_common(top_k_words)}
    if len(top_words) < 2:
        return (
            pd.DataFrame(columns=["word", "freq"]),
            pd.DataFrame(columns=["source", "target", "weight"]),
        )

    pair_counts: Counter[tuple[str, str]] = Counter()
    for tokens in df["tokens"]:
        filtered = sorted({tok for tok in tokens if tok in top_words})
        if len(filtered) >= 2:
            pair_counts.update(combinations(filtered, 2))

    edge_rows = [
        {"source": a, "target": b, "weight": weight}
        for (a, b), weight in pair_counts.items()
        if weight >= min_edge_weight
    ]
    if not edge_rows:
        return (
            pd.DataFrame(columns=["word", "freq"]),
            pd.DataFrame(columns=["source", "target", "weight"]),
        )

    edges_df = pd.DataFrame(edge_rows).sort_values("weight", ascending=False).head(45).reset_index(drop=True)
    connected_words = set(edges_df["source"]).union(set(edges_df["target"]))
    nodes_df = (
        pd.DataFrame([{"word": w, "freq": word_counts[w]} for w in connected_words])
        .sort_values("freq", ascending=False)
        .reset_index(drop=True)
    )
    return nodes_df, edges_df
