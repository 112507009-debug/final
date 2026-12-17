"""繁體中文社群輿情情緒傾向分析模組（含 K-POP 領域詞彙與否定/程度副詞規則）。"""

from __future__ import annotations

import pandas as pd

POSITIVE_WORDS: set[str] = {
    "好聽", "神曲", "封神", "驚豔", "全開麥", "穩", "超穩", "圈粉", "入坑",
    "可愛", "完美", "神顏", "高級", "買到", "搶到", "成功", "順暢", "感動",
    "期待", "進步", "喜歡", "棒", "讚", "推", "滿足", "驕傲", "治癒", "精彩",
    "震撼", "亮眼", "一位", "給力", "流利", "優雅", "霸氣", "抗打", "值得",
    "沸騰", "圓滿", "幸福", "推薦", "美", "帥", "仙", "甜", "舒服", "清晰",
    "豐富", "親切", "友好", "大方", "超值", "耐聽", "洗腦", "抓耳", "大發",
    "炸裂", "出圈", "豐收", "天花板", "教科書", "實力派", "底氣", "寵粉",
    "奇蹟", "慶祝", "好消息", "很棒", "好看", "好強", "好帥", "好美", "真準",
    "質感", "高訂", "氛圍感", "連號", "原價", "實名制",
}

NEGATIVE_WORDS: set[str] = {
    "難聽", "失望", "難過", "生氣", "氣到", "黃牛", "當機", "轉圈圈", "離譜",
    "吃相難看", "吐槽", "掉線", "顯老", "顯矮", "擋住", "缺貨", "詐騙", "檢討",
    "沒搶到", "秒殺", "心疼", "疲勞", "過度", "遺憾", "切太快", "破音", "對嘴",
    "墊音", "敷衍", "不合理", "無奈", "退票", "煩惱", "慘", "糟糕", "差", "貴",
    "怪", "老氣", "疲態", "失敗", "吵", "哀鴻遍野", "檢舉", "抵制", "傻眼",
    "中暑", "地獄", "可惜", "踢出來", "囂張", "太貴", "太短", "太晃", "太慢",
    "打不進去", "漲價", "黑粉", "抗議", "看不下去", "挨打", "奇怪", "厭煩",
    "視線不良區", "壓線", "難辨識", "缺點", "冷場", "車禍",
}

NEGATION_WORDS: set[str] = {
    "不", "沒", "沒有", "無", "非", "別", "不要", "未能", "無法", "不太", "不算", "並沒", "沒辦法",
}

INTENSIFIERS: dict[str, float] = {
    "超": 1.4,
    "超級": 1.5,
    "非常": 1.4,
    "很": 1.2,
    "太": 1.35,
    "極": 1.4,
    "真的": 1.2,
    "完全": 1.35,
    "簡直": 1.4,
    "特別": 1.25,
    "有點": 0.75,
    "稍微": 0.7,
    "略": 0.7,
}


def analyze_sentiment(tokens: list[str], raw_text: str = "") -> tuple[str, float]:
    """依據斷詞序列與詞典規則判定情緒標籤（正向 / 中性 / 負向）與強度分數。"""
    if not tokens and not raw_text:
        return "中性", 0.0

    score = 0.0
    matched = 0
    n = len(tokens)

    for idx, tok in enumerate(tokens):
        polarity = 0.0
        if tok in POSITIVE_WORDS:
            polarity = 1.0
        elif tok in NEGATIVE_WORDS:
            polarity = -1.0

        if polarity == 0.0:
            continue

        matched += 1
        weight = 1.0
        window_start = max(0, idx - 2)
        for prev in tokens[window_start:idx]:
            if prev in NEGATION_WORDS:
                polarity *= -0.8
            elif prev in INTENSIFIERS:
                weight *= INTENSIFIERS[prev]

        score += polarity * weight

    # 補充檢查部分未被 jieba 切分出的關鍵二字/三字片語
    if matched == 0 and raw_text:
        for pos in ("好聽", "超穩", "好看", "滿意", "感動", "超棒", "好讚"):
            if pos in raw_text:
                score += 1.0
                matched += 1
        for neg in ("難聽", "失望", "傻眼", "生氣", "當機", "黃牛", "好貴", "太貴"):
            if neg in raw_text:
                score -= 1.0
                matched += 1

    if matched == 0:
        return "中性", 0.0

    normalized = max(-1.0, min(1.0, score / max(1.5, matched * 1.2)))
    if normalized >= 0.15:
        return "正向", round(normalized, 3)
    if normalized <= -0.15:
        return "負向", round(normalized, 3)
    return "中性", round(normalized, 3)


def apply_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """為資料集每筆貼文加上情緒標籤與分數欄位。"""
    working = df.copy()
    if working.empty:
        working["sentiment_label"] = pd.Series(dtype="object")
        working["sentiment_score"] = pd.Series(dtype="float64")
        return working

    results = [
        analyze_sentiment(tokens, text)
        for tokens, text in zip(working["tokens"], working["text"])
    ]
    working["sentiment_label"] = [r[0] for r in results]
    working["sentiment_score"] = [r[1] for r in results]
    return working
