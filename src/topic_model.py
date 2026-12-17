"""基於 TF-IDF 與 NMF 的話題分類與自動命名模組。"""

from __future__ import annotations

import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer


def fit_topic_model(
    df: pd.DataFrame,
    n_topics: int = 3,
    top_words_per_topic: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """對斷詞後的貼文進行無監督話題分類，回傳標註後的 DataFrame 與話題摘要表。"""
    working = df.copy()
    if working.empty or "tokens_str" not in working.columns:
        working["predicted_topic"] = pd.Series(dtype="object")
        working["topic_confidence"] = pd.Series(dtype="float64")
        return working, pd.DataFrame(columns=["topic_label", "count", "percentage", "top_keywords", "sample_post"])

    valid_mask = working["tokens_str"].str.strip().str.len() > 0
    valid_docs = working.loc[valid_mask, "tokens_str"].tolist()

    if len(valid_docs) < 3:
        working["predicted_topic"] = "綜合討論"
        working["topic_confidence"] = 1.0
        sample = working["text"].iloc[0] if not working.empty else ""
        summary = pd.DataFrame(
            [
                {
                    "topic_label": "綜合討論",
                    "count": len(working),
                    "percentage": 100.0,
                    "top_keywords": "資料量較少，暫不進行分群",
                    "sample_post": sample,
                }
            ]
        )
        return working, summary

    effective_k = max(1, min(int(n_topics), len(valid_docs) // 2))
    if effective_k == 1:
        working["predicted_topic"] = "綜合討論"
        working["topic_confidence"] = 1.0
        summary = pd.DataFrame(
            [
                {
                    "topic_label": "綜合討論",
                    "count": len(working),
                    "percentage": 100.0,
                    "top_keywords": "",
                    "sample_post": working["text"].iloc[0],
                }
            ]
        )
        return working, summary

    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        max_features=1200,
        min_df=1,
    )
    tfidf_matrix = vectorizer.fit_transform(valid_docs)
    feature_names = vectorizer.get_feature_names_out()

    if len(feature_names) < effective_k:
        working["predicted_topic"] = "綜合討論"
        working["topic_confidence"] = 1.0
        return working, pd.DataFrame(
            [
                {
                    "topic_label": "綜合討論",
                    "count": len(working),
                    "percentage": 100.0,
                    "top_keywords": "、".join(feature_names[:top_words_per_topic]),
                    "sample_post": working["text"].iloc[0],
                }
            ]
        )

    nmf = NMF(n_components=effective_k, random_state=42, max_iter=350, init="nndsvda")
    doc_topic = nmf.fit_transform(tfidf_matrix)

    topic_names: dict[int, str] = {}
    topic_keywords: dict[int, str] = {}
    for idx, comp in enumerate(nmf.components_):
        top_indices = comp.argsort()[::-1][:top_words_per_topic]
        words = [str(feature_names[i]) for i in top_indices if comp[i] > 0]
        short_title = " · ".join(words[:3]) if words else f"子話題 {idx + 1}"
        topic_names[idx] = f"話題 {idx + 1}｜{short_title}"
        topic_keywords[idx] = "、".join(words)

    best_topic_ids = doc_topic.argmax(axis=1)
    row_sums = doc_topic.sum(axis=1)
    confidences = [
        round(float(doc_topic[i, tid] / row_sums[i]), 3) if row_sums[i] > 0 else 0.0
        for i, tid in enumerate(best_topic_ids)
    ]

    working["predicted_topic"] = "其他討論"
    working["topic_confidence"] = 0.0
    working.loc[valid_mask, "predicted_topic"] = [topic_names[tid] for tid in best_topic_ids]
    working.loc[valid_mask, "topic_confidence"] = confidences

    total_posts = len(working)
    summary_rows: list[dict[str, object]] = []
    for tid in range(effective_k):
        label = topic_names[tid]
        subset = working[working["predicted_topic"] == label]
        if subset.empty:
            continue
        best_row = subset.sort_values("topic_confidence", ascending=False).iloc[0]
        summary_rows.append(
            {
                "topic_label": label,
                "count": len(subset),
                "percentage": round(len(subset) / total_posts * 100, 1),
                "top_keywords": topic_keywords[tid],
                "sample_post": str(best_row["text"]),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("count", ascending=False).reset_index(drop=True)
    return working, summary_df
