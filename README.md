# IMNTPU at ML-ESG-3 @ FinNLP-IJCAI-2023

> **[中文版說明請點此連結](README_zh.md)**

System description paper submission for the **Multi-Lingual ESG Impact Duration Inference (ML-ESG-3)** shared task at [FinNLP @ IJCAI-2023](https://sites.google.com/nlg.csie.ntu.edu.tw/finnlp-agentscen/shared-tasks/ml-esg-3).

---

## Table of Contents

- [Task Overview](#task-overview)
- [Dataset](#dataset)
- [Approach](#approach)
  - [English: Dual-LSTM Model](#english-dual-lstm-model)
  - [French: Multilingual BERT (mBERT)](#french-multilingual-bert-mbert)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Usage](#usage)
- [References](#references)

---

## Task Overview

ML-ESG-3 is a multi-lingual shared task focused on inferring the **ESG (Environmental, Social, and Governance) impact** of financial news articles. Given a news title and body, the system must predict:

| Sub-task | Label | Classes |
|---|---|---|
| **Impact Level** | Severity of ESG impact | `low` / `medium` / `high` |
| **Impact Duration** | How long the impact lasts | `< 1 week (0)` / `2–5 weeks (1)` / `> 1 month (2)` |

Two languages are covered in this repository: **English** and **French**.

---

## Dataset

### English

| Split | Samples |
|---|---|
| Train (80%) | 436 |
| Validation (20%) | 109 |
| **Total** | **545** |

Fields: `URL`, `news_title`, `news_content`, `impact_level`, `impact_length`

### French

| Split | Samples |
|---|---|
| Train (90%) | 9,093 |
| Validation (10%) | 1,011 |
| **Total** | **10,104** |

Fields: `impact_level`, `news_content`, `impact_duration`

Impact duration distribution (French): `0` → 3,192 &ensp;|&ensp; `1` → 3,348 &ensp;|&ensp; `2` → 3,564  
Impact level distribution (French): `low` → 4,773 &ensp;|&ensp; `medium` → 4,726 &ensp;|&ensp; `high` → 605

---

## Approach

### English: Dual-LSTM Model

**Notebook:** `[Code] ESG impact classification for English dataset_LSTM.ipynb`

A dual-branch LSTM network that encodes both the news title and news content independently, then merges them for multi-output classification.

#### Pipeline

```
news_title  ──► NLTK Tokenize ──► Numericalize ──► Pad (len=216) ──► Embedding(6950, 128) ──► LSTM(128) ──┐
                                                                                                            ├── Concat(256) ──► Dense(64, ReLU) ──► output1: impact_level (softmax, 3)
news_content ──► NLTK Tokenize ──► Numericalize ──► Pad (len=216) ──► Embedding(6950, 128) ──► LSTM(128) ──┘
                                                                                                            └──────────────────────────────────────► output2: impact_length (softmax, 3)
```

#### Model Summary

| Layer | Output Shape | Parameters |
|---|---|---|
| Embedding × 2 | (None, 216, 128) | 889,600 × 2 |
| LSTM × 2 | (None, 128) | 131,584 × 2 |
| Concatenate | (None, 256) | 0 |
| Dense (ReLU) | (None, 64) | 16,448 |
| Output × 2 (Softmax) | (None, 3) | 195 × 2 |
| **Total** | | **2,059,206** |

**Training:** Adam optimizer, binary cross-entropy loss, 7 epochs, batch size 32.

---

### French: Multilingual BERT (mBERT)

**Notebook:** `[Code] ESG impact classification for French dataset_.ipynb`

Fine-tunes [`bert-base-multilingual-cased`](https://huggingface.co/bert-base-multilingual-cased) (mBERT) on the French dataset for two separate classification tasks:

1. **Impact Duration** — 3 classes (`0`, `1`, `2`), 3 epochs
2. **Impact Level** — 3 classes (`low`, `medium`, `high`), 1 epoch

#### Pipeline

```
news_content ──► BertTokenizer (max_length=512) ──► BertForSequenceClassification ──► predicted label
```

**Training:** Hugging Face `Trainer` API, weight decay 0.01, warmup 500 steps, evaluation per epoch, checkpoints saved to Google Drive.

---

## Results

### English (Validation Set, LSTM)

**Output 1 — Impact Level**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| high | 0.58 | 0.61 | 0.59 |
| low | 0.43 | 0.33 | 0.38 |
| medium | 0.48 | 0.55 | 0.51 |
| **Macro avg** | **0.49** | **0.50** | **0.49** |
| **Accuracy** | | | **0.50** |

**Output 2 — Impact Length**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| < 1 week | 0.56 | 0.55 | 0.55 |
| 2–5 weeks | 0.37 | 0.35 | 0.36 |
| > 1 month | 0.60 | 0.62 | 0.61 |
| **Macro avg** | **0.51** | **0.51** | **0.51** |
| **Accuracy** | | | **0.54** |

> Training accuracy reached ~100% while validation accuracy stayed around 50%, indicating overfitting. This is a known limitation of LSTM trained on the small English dataset (545 samples).

---

### French (Validation Set, mBERT)

**Impact Duration** (3 epochs)

| Metric | Score |
|---|---|
| Accuracy | **95.25%** |
| F1 (weighted) | 0.9525 |
| Precision (weighted) | 0.9526 |
| Recall (weighted) | 0.9525 |

**Impact Level** (1 epoch)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| high | 0.96 | 0.95 | 0.95 |
| low | 0.94 | 0.95 | 0.94 |
| medium | 0.96 | 0.96 | 0.96 |
| **Accuracy** | | | **95.25%** |

---

## Repository Structure

```
IMNTPU-at-ML-ESG-3-at-FinNLP-IJCAI-2023/
├── [Code] ESG impact classification for English dataset_LSTM.ipynb   # LSTM model for English
├── [Code] ESG impact classification for French dataset_.ipynb         # mBERT model for French
├── README.md                                                          # This file (English)
└── README_zh.md                                                       # 中文說明
```

> **Note:** Datasets (`ML-ESG-3_Trainset_English.json`, `ML-ESG3_Testset_French.json`, `FR.xlsx`) are not included in this repository. Please refer to the official shared task page to obtain them.

---

## Requirements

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

All notebooks were developed on **Google Colab** (GPU runtime). Mount your Google Drive for checkpoint saving in the French notebook.

---

## Usage

1. Clone this repository:
   ```bash
   git clone https://github.com/tingchi-wang/imntpu-at-ml-esg-3-at-finnlp-ijcai-2023.git
   ```

2. Open the desired notebook in Google Colab.

3. Upload the corresponding dataset file to `/content/` (or mount Google Drive).

4. Run all cells in order.

---

## References

- [ML-ESG-3 Shared Task @ FinNLP-IJCAI-2023](https://sites.google.com/nlg.csie.ntu.edu.tw/finnlp-agentscen/shared-tasks/ml-esg-3)
- [bert-base-multilingual-cased — Hugging Face](https://huggingface.co/bert-base-multilingual-cased)
- Label Encoding & One-Hot Encoding tutorial (Chinese): https://medium.com/@PatHuang/%E5%88%9D%E5%AD%B8python%E6%89%8B%E8%A8%98-3-%E8%B3%87%E6%96%99%E5%89%8D%E8%99%95%E7%90%86-label-encoding-one-hot-encoding-85c983d63f87
- LSTM introduction (Chinese): https://hsin-life.com/archives/2328
- Keras LSTM tutorial (Chinese): https://ithelp.ithome.com.tw/articles/10308248
