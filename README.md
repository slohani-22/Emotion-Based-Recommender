# Emotion-Based Resource Recommendation System

Florida International University — 2025

A hybrid recommendation system that predicts a user's emotional state from free-text input and surfaces relevant resources tailored to that emotion. Emotion classification is handled by a fine-tuned DistilBERT model; recommendations are produced by combining TF-IDF content-based filtering with SVD collaborative filtering.

---

## Overview

Users type how they feel in natural language. The system:

1. Classifies the input into one of 28 emotion categories using a DistilBERT model trained on the GoEmotions dataset.
2. Filters the resource database to entries tagged with the predicted emotion.
3. Ranks those resources using a hybrid score — 70% TF-IDF cosine similarity against the user's text, 30% SVD-derived collaborative signal from aggregated user ratings.
4. Returns the top-5 results with title, description, link, type, and emotion tag.

---

## System Architecture

```
User Input (free text)
        │
        ▼
┌─────────────────────┐
│   EmotionPredictor  │  DistilBERT fine-tuned on GoEmotions (28 classes)
│  emotion_predictor  │  → predicted_emotion, confidence
└─────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│               ResourceRecommender (Hybrid)              │
│                    recommender.py                       │
│                                                         │
│  Content signal (70%)          Collaborative (30%)      │
│  ┌──────────────────┐    ┌──────────────────────────┐   │
│  │  TF-IDF Matrix   │    │  CollaborativeRecommender│   │
│  │  cosine_sim vs   │    │  TruncatedSVD (20 dims)  │   │
│  │  user input text │    │  on user×resource matrix │   │
│  └──────────────────┘    └──────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
        │
        ▼
   Top-5 Resources
```

### Components

| Class | File | Role |
|---|---|---|
| `EmotionPredictor` | `src/emotion_predictor.py` | Tokenizes input, runs DistilBERT inference, returns label + softmax confidence |
| `ResourceRecommender` | `src/recommender.py` | Builds TF-IDF matrix over the resource database; combines content + collaborative scores |
| `CollaborativeRecommender` | `src/collaborative.py` | Pivots the ratings CSV into a user–item matrix and decomposes it with TruncatedSVD |

---

## File Structure

```
Emotion_Recommender/
├── main.py                        # Entry point — interactive CLI pipeline
├── gpu_test.py                    # Quick CUDA availability check
├── .gitignore
│
├── data/
│   ├── rsrc.csv                   # Resource database (title, description, link, type, emotion)
│   ├── ratings.csv                # User–resource ratings for collaborative filtering
│   ├── syn_rss.csv                # Supplementary synthetic RSS resources
│   ├── articleyt.csv              # Supplementary article/YouTube resources
│   └── get_emotions.py            # Utility: map GoEmotions labels to resource tags
│
├── src/
│   ├── emotion_predictor.py       # EmotionPredictor class
│   ├── recommender.py             # ResourceRecommender class (TF-IDF + hybrid)
│   ├── collaborative.py           # CollaborativeRecommender class (SVD)
│   ├── train_emotion_model.py     # Fine-tune DistilBERT on cleaned GoEmotions data
│   ├── evaluate_emotion_model.py  # Evaluate trained model (accuracy, F1, precision, recall)
│   ├── clean_goemotions.py        # Preprocess raw GoEmotions CSVs → cleaned_goemotions.csv
│   ├── build_recommender.py       # Quick smoke-test for recommender pipeline
│   └── evaluation.py             # Standalone recommendation evaluation script
│
└── models/
    └── distilbert_emotion/        # Trained model (gitignored — see Model Setup below)
        ├── config.json
        ├── model.safetensors
        ├── tokenizer.json
        ├── tokenizer_config.json
        ├── vocab.txt
        └── special_tokens_map.json
```

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone <repo-url>
cd Emotion_Recommender
```

### 2. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118  # GPU (CUDA 11.8)
# or for CPU only:
pip install torch

pip install transformers>=4.57 datasets pandas numpy scikit-learn
```

### 4. Model Setup

The trained model is not included in this repository due to file size. You have two options:

**Option A — Train locally** (requires the GoEmotions dataset, ~30–60 min on GPU):

```bash
# Step 1: Download the GoEmotions dataset CSVs into data/
#   goemotions_1.csv, goemotions_2.csv, goemotions_3.csv
#   Available at: https://github.com/google-research/google-research/tree/master/goemotions

# Step 2: Preprocess
python src/clean_goemotions.py

# Step 3: Train
python src/train_emotion_model.py
# Model saved to: models/distilbert_emotion/
```

**Option B — Use the pretrained base** (no GoEmotions data needed):

The training script initializes from `distilbert-base-uncased` via Hugging Face. Running it will automatically download the base weights and fine-tune on your local cleaned dataset.

---

## How to Run

```bash
python main.py
```

**Example session:**

```
==============================
Emotion-Based Recommendation System
==============================

Loading models...

Enter a sentence about how you feel:
> I feel overwhelmed and exhausted, nothing seems to be going right.

==============================
Emotion Prediction Result
==============================
Predicted Emotion: sadness
Confidence: 0.7831

==============================
Hybrid Recommended Resources
==============================

----------------------------------
Title: Managing Emotional Burnout
Description: Practical strategies for coping with exhaustion and emotional overload.
Link: https://example.com/burnout
Type: Article
Emotion Tag: sadness
...
```

---

## Model Training Details

| Parameter | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Dataset | GoEmotions (Google Research) |
| Emotion classes | 28 |
| Train/test split | 90% / 10% |
| Epochs | 2 |
| Batch size | 16 |
| Learning rate | 5e-5 |
| Warmup steps | 200 |
| Weight decay | 0.01 |
| Max sequence length | 128 tokens |
| Mixed precision | FP16 (if CUDA available) |
| Early stopping patience | 1 epoch |
| Total training steps | 23,380 |

### Emotion Classes (28)

`admiration` · `amusement` · `anger` · `annoyance` · `approval` · `caring` · `confusion` · `curiosity` · `desire` · `disappointment` · `disapproval` · `disgust` · `embarrassment` · `excitement` · `fear` · `gratitude` · `grief` · `joy` · `love` · `nervousness` · `neutral` · `optimism` · `pride` · `realization` · `relief` · `remorse` · `sadness` · `surprise`

---

## Evaluation

Run the evaluation script against the held-out test split:

```bash
python src/evaluate_emotion_model.py
```

Outputs weighted accuracy, precision, recall, and F1 score across all 28 classes.

---

## Requirements

| Package | Purpose |
|---|---|
| `torch` | DistilBERT inference and training |
| `transformers >= 4.57` | DistilBERT model + Trainer API |
| `datasets` | HuggingFace Dataset loading for training |
| `pandas` | CSV I/O for resource and ratings data |
| `numpy` | Score normalization and matrix operations |
| `scikit-learn` | TF-IDF vectorizer, cosine similarity, TruncatedSVD |

A CUDA-capable GPU is strongly recommended for training. Inference runs on CPU in reasonable time.

---

## Notes

- The `models/` directory is gitignored. Only `models/.gitkeep` is tracked to preserve the folder structure.
- Large GoEmotions source files (`goemotions_1.csv`, `goemotions_2.csv`, `goemotions_3.csv`, `cleaned_goemotions.csv`) are also gitignored.
- The hybrid scorer weights are currently fixed at 70/30 (content/collaborative) — see `recommender.py:56`.
