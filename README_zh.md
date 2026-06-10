# IMNTPU at ML-ESG-3 @ FinNLP-IJCAI-2023（中文說明）

> **[English README](README.md)**

本 repo 為 IMNTPU 團隊參加 [FinNLP @ IJCAI-2023](https://sites.google.com/nlg.csie.ntu.edu.tw/finnlp-agentscen/shared-tasks/ml-esg-3) **多語言 ESG 影響持續時間推論（ML-ESG-3）** 共同任務的系統程式碼。

---

## 目錄

- [任務說明](#任務說明)
- [資料集](#資料集)
- [方法](#方法)
  - [英文：雙分支 LSTM 模型](#英文雙分支-lstm-模型)
  - [法文：多語言 BERT（mBERT）](#法文多語言-bertmbert)
- [實驗結果](#實驗結果)
- [專案結構](#專案結構)
- [環境需求](#環境需求)
- [使用方式](#使用方式)
- [參考資料](#參考資料)

---

## 任務說明

ML-ESG-3 是一個多語言共同任務，目標是從金融新聞文章中推論 **ESG（環境、社會、公司治理）影響**。給定新聞標題與內文，系統需預測：

| 子任務 | 標籤 | 類別 |
|---|---|---|
| **影響程度（Impact Level）** | ESG 影響的嚴重程度 | `low` / `medium` / `high` |
| **影響持續時間（Impact Duration）** | 影響持續多久 | `< 1 週 (0)` / `2–5 週 (1)` / `> 1 個月 (2)` |

本 repo 涵蓋**英文**與**法文**兩種語言的實作。

---

## 資料集

### 英文資料集

| 分割 | 筆數 |
|---|---|
| 訓練集（80%） | 436 |
| 驗證集（20%） | 109 |
| **合計** | **545** |

欄位：`URL`、`news_title`、`news_content`、`impact_level`、`impact_length`

### 法文資料集

| 分割 | 筆數 |
|---|---|
| 訓練集（90%） | 9,093 |
| 驗證集（10%） | 1,011 |
| **合計** | **10,104** |

欄位：`impact_level`、`news_content`、`impact_duration`

影響持續時間分佈：`0` → 3,192 &ensp;|&ensp; `1` → 3,348 &ensp;|&ensp; `2` → 3,564  
影響程度分佈：`low` → 4,773 &ensp;|&ensp; `medium` → 4,726 &ensp;|&ensp; `high` → 605

---

## 方法

### 英文：雙分支 LSTM 模型

**Notebook：** `[Code] ESG impact classification for English dataset_LSTM.ipynb`

採用雙分支 LSTM 網路，分別對新聞標題與內文進行獨立編碼，再合併為多輸出分類。

#### 流程

```
news_title   ──► NLTK 斷詞 ──► 數值化 ──► 填補（長度=216）──► Embedding(6950, 128)──► LSTM(128)──┐
                                                                                                  ├── Concat(256)──► Dense(64, ReLU)──► 輸出1：impact_level（softmax, 3類）
news_content ──► NLTK 斷詞 ──► 數值化 ──► 填補（長度=216）──► Embedding(6950, 128)──► LSTM(128)──┘
                                                                                                  └────────────────────────────────────► 輸出2：impact_length（softmax, 3類）
```

#### 模型架構摘要

| 層 | 輸出形狀 | 參數量 |
|---|---|---|
| Embedding × 2 | (None, 216, 128) | 889,600 × 2 |
| LSTM × 2 | (None, 128) | 131,584 × 2 |
| Concatenate | (None, 256) | 0 |
| Dense（ReLU） | (None, 64) | 16,448 |
| 輸出層 × 2（Softmax） | (None, 3) | 195 × 2 |
| **總計** | | **2,059,206** |

訓練設定：Adam 優化器、Binary Cross-Entropy 損失函數、7 epochs、batch size 32。

---

### 法文：多語言 BERT（mBERT）

**Notebook：** `[Code] ESG impact classification for French dataset_.ipynb`

使用 [`bert-base-multilingual-cased`](https://huggingface.co/bert-base-multilingual-cased)（mBERT）在法文資料集上進行微調，分別執行兩個分類任務：

1. **影響持續時間（Impact Duration）** — 3 類（`0`、`1`、`2`），訓練 3 epochs
2. **影響程度（Impact Level）** — 3 類（`low`、`medium`、`high`），訓練 1 epoch

#### 流程

```
news_content ──► BertTokenizer（max_length=512）──► BertForSequenceClassification ──► 預測標籤
```

訓練設定：使用 Hugging Face `Trainer` API，weight decay 0.01，warmup 500 步，每 epoch 評估，checkpoint 儲存至 Google Drive。

---

## 實驗結果

### 英文（驗證集，LSTM）

**輸出 1 — 影響程度**

| 類別 | Precision | Recall | F1 |
|---|---|---|---|
| high | 0.58 | 0.61 | 0.59 |
| low | 0.43 | 0.33 | 0.38 |
| medium | 0.48 | 0.55 | 0.51 |
| **Macro avg** | **0.49** | **0.50** | **0.49** |
| **準確率** | | | **0.50** |

**輸出 2 — 影響持續時間**

| 類別 | Precision | Recall | F1 |
|---|---|---|---|
| < 1 週 | 0.56 | 0.55 | 0.55 |
| 2–5 週 | 0.37 | 0.35 | 0.36 |
| > 1 個月 | 0.60 | 0.62 | 0.61 |
| **Macro avg** | **0.51** | **0.51** | **0.51** |
| **準確率** | | | **0.54** |

> 訓練準確率接近 100%，驗證準確率僅約 50%，存在明顯過擬合。這是英文資料集樣本量過少（545 筆）所導致的已知限制。

---

### 法文（驗證集，mBERT）

**影響持續時間**（3 epochs）

| 指標 | 數值 |
|---|---|
| 準確率 | **95.25%** |
| F1（weighted） | 0.9525 |
| Precision（weighted） | 0.9526 |
| Recall（weighted） | 0.9525 |

**影響程度**（1 epoch）

| 類別 | Precision | Recall | F1 |
|---|---|---|---|
| high | 0.96 | 0.95 | 0.95 |
| low | 0.94 | 0.95 | 0.94 |
| medium | 0.96 | 0.96 | 0.96 |
| **準確率** | | | **95.25%** |

---

## 專案結構

```
IMNTPU-at-ML-ESG-3-at-FinNLP-IJCAI-2023/
├── [Code] ESG impact classification for English dataset_LSTM.ipynb   # 英文 LSTM 模型
├── [Code] ESG impact classification for French dataset_.ipynb         # 法文 mBERT 模型
├── README.md                                                          # 英文說明
└── README_zh.md                                                       # 本檔案（中文說明）
```

> **注意：** 資料集（`ML-ESG-3_Trainset_English.json`、`ML-ESG3_Testset_French.json`、`FR.xlsx`）未納入本 repo，請至官方共同任務頁面下載。

---

## 環境需求

```
tensorflow>=2.x
keras
torch
transformers>=4.37
scikit-learn
pandas
numpy
nltk
matplotlib
openpyxl
accelerate
```

所有 notebook 均在 **Google Colab**（GPU 執行環境）上開發。法文 notebook 的 checkpoint 儲存需掛載 Google Drive。

---

## 使用方式

1. Clone 此 repo：
   ```bash
   git clone https://github.com/tingchi-wang/imntpu-at-ml-esg-3-at-finnlp-ijcai-2023.git
   ```

2. 在 Google Colab 中開啟對應的 notebook。

3. 將資料集上傳至 `/content/`（或掛載 Google Drive）。

4. 依序執行所有 cell。

---

## 參考資料

- [ML-ESG-3 共同任務官方頁面](https://sites.google.com/nlg.csie.ntu.edu.tw/finnlp-agentscen/shared-tasks/ml-esg-3)
- [bert-base-multilingual-cased — Hugging Face](https://huggingface.co/bert-base-multilingual-cased)
- Label Encoding 與 One-Hot Encoding 教學：https://medium.com/@PatHuang/%E5%88%9D%E5%AD%B8python%E6%89%8B%E8%A8%98-3-%E8%B3%87%E6%96%99%E5%89%8D%E8%99%95%E7%90%86-label-encoding-one-hot-encoding-85c983d63f87
- LSTM 介紹：https://hsin-life.com/archives/2328
- Keras LSTM 教學：https://ithelp.ithome.com.tw/articles/10308248
