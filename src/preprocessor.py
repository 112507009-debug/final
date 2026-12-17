"""文字清理、重複過濾與繁體中文斷詞（jieba）模組。"""

from __future__ import annotations

import re
from pathlib import Path

import jieba
import pandas as pd

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_PATTERN = re.compile(r"@[A-Za-z0-9_.\-]+")
_HASHTAG_PATTERN = re.compile(r"#([\w\u4e00-\u9fff]+)")
_NON_WORD_PATTERN = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9\s]")
_MULTI_SPACE_PATTERN = re.compile(r"\s+")

_DICT_LOADED = False


def ensure_custom_dict(dict_path: str | Path | None = None) -> None:
    """載入 K-POP 與社群領域自訂斷詞詞典（僅載入一次）。"""
    global _DICT_LOADED
    if _DICT_LOADED:
        return
    if dict_path is not None:
        resolved = Path(dict_path)
        if resolved.exists():
            jieba.load_userdict(str(resolved))
    _DICT_LOADED = True


def load_stopwords(stopwords_path: str | Path | None = None, extra_stopwords: list[str] | None = None) -> set[str]:
    """讀取預設停用詞表並合併使用者自訂停用詞。"""
    stopwords: set[str] = set()
    if stopwords_path is not None:
        path = Path(stopwords_path)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                word = line.strip().lower()
                if word:
                    stopwords.add(word)
    if extra_stopwords:
        for word in extra_stopwords:
            cleaned = word.strip().lower()
            if cleaned:
                stopwords.add(cleaned)
    return stopwords


def extract_hashtags(text: str) -> list[str]:
    """從原始貼文中擷取所有 #Hashtag 標籤。"""
    if not text:
        return []
    return [tag.strip() for tag in _HASHTAG_PATTERN.findall(text) if tag.strip()]


def clean_text(text: str) -> str:
    """清除網址、@帳號與多餘標點符號，保留中英數與標籤核心字詞。"""
    if not text:
        return ""
    cleaned = _URL_PATTERN.sub(" ", text)
    cleaned = _MENTION_PATTERN.sub(" ", cleaned)
    cleaned = cleaned.replace("#", " ")
    cleaned = _NON_WORD_PATTERN.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def tokenize_text(text: str, stopwords: set[str], min_len: int = 2) -> list[str]:
    """使用 jieba 斷詞並過濾停用詞、純數字與過短詞彙。"""
    if not text:
        return []
    raw_tokens = jieba.lcut(text)
    tokens: list[str] = []
    for tok in raw_tokens:
        word = tok.strip()
        if not word:
            continue
        word_lower = word.lower()
        if word_lower in stopwords:
            continue
        if word.isdigit():
            continue
        if len(word) < min_len and not word.isascii():
            continue
        if word.isascii() and len(word) < 2:
            continue
        tokens.append(word_lower if word.isascii() else word)
    return tokens


def preprocess_dataframe(
    df: pd.DataFrame,
    dict_path: str | Path | None = None,
    stopwords_path: str | Path | None = None,
    extra_stopwords: list[str] | None = None,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """執行完整前處理流程，回傳處理後的 DataFrame 與清理統計資訊。"""
    ensure_custom_dict(dict_path)
    stopwords = load_stopwords(stopwords_path, extra_stopwords)

    working = df.copy()
    raw_count = len(working)

    working["hashtags"] = working["text"].apply(extract_hashtags)
    working["clean_text"] = working["text"].apply(clean_text)

    non_empty_mask = working["clean_text"].str.len() > 0
    empty_removed = int((~non_empty_mask).sum())
    working = working[non_empty_mask].copy()

    dedup_removed = 0
    if deduplicate and not working.empty:
        before_dedup = len(working)
        working = working.drop_duplicates(subset=["clean_text"]).copy()
        dedup_removed = before_dedup - len(working)

    working["tokens"] = working["clean_text"].apply(lambda x: tokenize_text(x, stopwords))
    working["tokens_str"] = working["tokens"].apply(lambda toks: " ".join(toks))

    stats = {
        "raw_count": raw_count,
        "empty_removed": empty_removed,
        "dedup_removed": dedup_removed,
        "final_count": len(working),
    }
    return working.reset_index(drop=True), stats
