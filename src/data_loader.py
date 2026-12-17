"""資料載入、格式解析與欄位標準化模組。"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

STANDARD_COLUMNS = ["text", "timestamp", "topic", "platform", "likes"]

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "text": ("text", "content", "comment", "body", "post", "message", "貼文", "內容", "留言", "評論", "文字"),
    "timestamp": ("timestamp", "time", "created_at", "date", "datetime", "時間", "日期", "發文時間"),
    "topic": ("topic", "event", "category", "subject", "theme", "主題", "事件", "話題", "分類"),
    "platform": ("platform", "source", "channel", "site", "平台", "來源"),
    "likes": ("likes", "like_count", "engagement", "score", "upvotes", "按讚", "讚數", "互動數"),
}


def load_sample_dataset(path: str | Path) -> pd.DataFrame:
    """讀取內建的 K-POP 粉圈模擬資料集。"""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到範例資料集：{csv_path}")
    return pd.read_csv(csv_path, encoding="utf-8-sig")


def load_uploaded_file(uploaded_file: Any) -> pd.DataFrame:
    """讀取使用者上傳的 CSV 或 JSON 檔案，自動處理常見編碼。"""
    filename = getattr(uploaded_file, "name", "").lower()
    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()

    if filename.endswith(".json"):
        text_data = _decode_bytes(raw_bytes)
        parsed = json.loads(text_data)
        if isinstance(parsed, dict):
            for key in ("data", "items", "posts", "records", "results"):
                if isinstance(parsed.get(key), list):
                    parsed = parsed[key]
                    break
        if not isinstance(parsed, list):
            raise ValueError("JSON 檔案格式需為物件陣列（例如 [{'text': '...'}, ...]）。")
        return pd.DataFrame(parsed)

    for enc in ("utf-8-sig", "utf-8", "cp950", "big5"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("無法解析 CSV 檔案編碼，請確認檔案為 UTF-8 或 Big5 編碼。")


def load_pasted_texts(raw_text: str, topic_name: str = "手動輸入", platform_name: str = "即時分析") -> pd.DataFrame:
    """將使用者直接貼上的多行文字轉換為標準 DataFrame。"""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not lines:
        return pd.DataFrame(columns=STANDARD_COLUMNS)
    return pd.DataFrame(
        {
            "text": lines,
            "timestamp": pd.NaT,
            "topic": topic_name or "手動輸入",
            "platform": platform_name or "即時分析",
            "likes": 1,
        }
    )


def guess_column_mapping(columns: list[str]) -> dict[str, str | None]:
    """根據常見欄位名稱自動猜測與系統標準欄位的對應關係。"""
    lowered = {str(col).strip().lower(): col for col in columns}
    mapping: dict[str, str | None] = {}

    for std_col, aliases in COLUMN_ALIASES.items():
        matched: str | None = None
        for alias in aliases:
            if alias.lower() in lowered:
                matched = lowered[alias.lower()]
                break
        if matched is None:
            for col in columns:
                col_lower = str(col).strip().lower()
                if any(alias.lower() in col_lower for alias in aliases):
                    matched = col
                    break
        mapping[std_col] = matched

    return mapping


def standardize_dataframe(df: pd.DataFrame, col_mapping: dict[str, str | None]) -> pd.DataFrame:
    """將原始 DataFrame 依欄位對應表轉換為統一的標準欄位結構。"""
    text_col = col_mapping.get("text")
    if not text_col or text_col not in df.columns:
        raise ValueError("必須指定對應到『貼文文字 (text)』的欄位。")

    result = pd.DataFrame()
    result["text"] = df[text_col].fillna("").astype(str).str.strip()
    result = result[result["text"] != ""].copy()

    ts_col = col_mapping.get("timestamp")
    if ts_col and ts_col in df.columns:
        result["timestamp"] = pd.to_datetime(df.loc[result.index, ts_col], errors="coerce")
    else:
        result["timestamp"] = pd.NaT

    topic_col = col_mapping.get("topic")
    if topic_col and topic_col in df.columns:
        result["topic"] = df.loc[result.index, topic_col].fillna("未分類主題").astype(str).str.strip()
        result.loc[result["topic"] == "", "topic"] = "未分類主題"
    else:
        result["topic"] = "未分類主題"

    platform_col = col_mapping.get("platform")
    if platform_col and platform_col in df.columns:
        result["platform"] = df.loc[result.index, platform_col].fillna("自訂匯入").astype(str).str.strip()
        result.loc[result["platform"] == "", "platform"] = "自訂匯入"
    else:
        result["platform"] = "自訂匯入"

    likes_col = col_mapping.get("likes")
    if likes_col and likes_col in df.columns:
        likes_series = pd.to_numeric(df.loc[result.index, likes_col], errors="coerce").fillna(1)
        result["likes"] = likes_series.clip(lower=0).astype(int)
    else:
        result["likes"] = 1

    return result.reset_index(drop=True)


def _decode_bytes(raw_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp950", "big5"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("無法解析檔案編碼，請使用 UTF-8 編碼的檔案。")
