# K-POP 社群熱門話題與輿情分析系統

一套結合 **繁體中文自然語言處理（NLP）**、**話題分群**、**情緒傾向分析** 與 **Plotly / 文字雲互動視覺化** 的 Streamlit 網頁儀表板專案，可直接在 GitHub 管理並免費部署至 Streamlit Community Cloud。

---

## 功能亮點

1. **多元資料匯入模式**
   - **內建 K-POP 示範資料集**（`data/sample_idol_events.csv`）：涵蓋「回歸與打歌舞台」、「世巡演唱會搶票」、「品牌代言與造型」三大粉圈事件，跨 Threads、Twitter (X)、Instagram 與小紅書，開啟網頁即可互動展示。
   - **CSV / JSON 上傳與自動欄位對應**：支援上傳外部公開資料集，並在側邊欄自由對應欄位名稱。
   - **即時文字分析**：直接貼上多筆評論或留言，立即產生關鍵字、文字雲與情緒統計。
2. **文字清理與繁體中文斷詞**
   - 清除網址、`@帳號` 與雜訊字元，保留 `#Hashtag` 供獨立統計，並自動移除重複貼文。
   - 使用 `jieba` 搭配 `data/kpop_dict.txt`（收錄全開麥、安可、生圖、實名制、黃牛、打歌舞台等粉圈專有名詞）與 `data/stopwords_zh.txt`。
3. **關鍵字探勘、文字雲與詞彙共現網路**
   - 支援切換 **詞頻 (Count)** 與 **TF-IDF 重要度**，同步產出繁體中文文字雲與 Top N 排行長條圖。
   - 計算同貼文詞彙共現關聯，繪製互動式關聯網路圖，觀察不同關鍵字之間的連結關係。
4. **NMF 話題分類與繁中情緒傾向分析**
   - 使用 Scikit-learn `TfidfVectorizer` + `NMF` 自動分群話題並擷取代表關鍵字與貼文範例。
   - 結合繁體中文與 K-POP 正負詞典、否定詞與程度副詞規則進行情緒判讀（正向 / 中性 / 負向）。
   - *註：情緒與話題分析結果皆為演算法依文字特徵推估，僅供觀察整體趨勢參考，不代表作者真實感受。*
5. **時間趨勢追蹤與分析結果匯出**
   - 支援依日 / 依小時觀察討論聲量、情緒變化與特定關鍵字熱度走勢，並可一鍵下載分析結果 CSV。

---

## 專案架構

```text
social-topic-sentiment-analyzer/
├── app.py                      # Streamlit 互動儀表板主程式
├── requirements.txt            # Python 套件依賴
├── packages.txt                # Streamlit Cloud 系統字型依賴 (fonts-noto-cjk)
├── .streamlit/config.toml      # 網頁配色與上傳設定
├── data/
│   ├── sample_idol_events.csv  # 內建 K-POP 模擬粉圈資料集
│   ├── kpop_dict.txt           # K-POP 領域自訂斷詞詞典
│   └── stopwords_zh.txt        # 繁體中文與社群停用詞表
├── src/
│   ├── data_loader.py          # 資料讀取與欄位標準化
│   ├── preprocessor.py         # 文字清洗、去重與 jieba 斷詞
│   ├── keywords.py             # 詞頻、TF-IDF、Hashtag 與共現計算
│   ├── topic_model.py          # NMF 無監督話題分群
│   ├── sentiment.py            # 繁中情緒分析引擎
│   ├── trends.py               # 時間序列彙整與自動研究摘要
│   └── visualizations.py       # Plotly 互動圖表與中文文字雲
└── tests/
    └── test_pipeline.py        # 核心流程單元測試
```

---

## 本機安裝與啟動方式

1. 確認電腦已安裝 Python 3.10 以上版本。
2. 安裝相依套件：

```bash
pip install -r requirements.txt
```

3. 啟動 Streamlit 網頁儀表板：

```bash
streamlit run app.py
```

4. （選用）執行單元測試：

```bash
pytest
```

---

## 推送至 GitHub 並免費部署為公開網頁

1. 在 GitHub 建立新的 Repository（例如 `social-topic-sentiment-analyzer`）。
2. 將本專案目錄內所有檔案推送至 GitHub `main` 分支：

```bash
git init
git add .
git commit -m "Initial commit: K-POP social sentiment dashboard"
git branch -M main
git remote add origin https://github.com/<你的帳號>/social-topic-sentiment-analyzer.git
git push -u origin main
```

3. 前往 [Streamlit Community Cloud](https://share.streamlit.io/) 使用 GitHub 登入並點選 **New app**。
4. 選擇剛建立的 Repository、分支 `main`、主程式 `app.py`，點選 **Deploy** 即可獲得公開網址（專案內的 `packages.txt` 會自動安裝 Noto CJK 中文字型，確保雲端文字雲正常顯示）。
