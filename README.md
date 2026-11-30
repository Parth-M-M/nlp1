# ✈️ Airline Tweet Sentiment Analyzer — NLP Practical Report 1 (PR 1)

> **Live Streamlit App URL:** `https://airline-tweet-sentiment-pr1.streamlit.app` *(Replace with your deployed share.streamlit.io URL after pushing to GitHub)*
>
> **Video Walkthrough Link:** `[Paste your Google Drive / Unlisted YouTube MP4 link here]`
>
> **Dataset Source:** [Twitter US Airline Sentiment (Kaggle — CrowdFlower / Figure Eight)](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)

## 1. Project Overview

This project implements a complete, end-to-end **Natural Language Processing (NLP)** sentiment analysis system on **14,640 real US airline tweets** (`14,452` unique tweets after deduplicating `188` repeated entries across `text`, `airline_sentiment`, and `airline`). It progresses from raw, noisy social-media text (`@mentions`, URLs, `#hashtags`, slang, emojis, and negations) through Regular Expression cleaning, negation-aware stop-word filtering, feature engineering (**Bag-of-Words**, **TF-IDF**, **N-Grams**, and **Word2Vec CBoW & Skip-Gram**), **Part-of-Speech (POS) tagging**, and supervised classification, culminating in an interactive **Streamlit** web application (`app.py`).

### Class Distribution (`Tweets.csv`)

* **Negative:** `9,087` tweets (`62.88%`)

* **Neutral:** `3,067` tweets (`21.22%`)

* **Positive:** `2,298` tweets (`15.90%`)

Because the dataset is strongly skewed toward negative complaints, **Macro-F1** is used as the primary evaluation metric alongside `class_weight='balanced'` in Logistic Regression.

## 2. End-to-End NLP Pipeline Summary

```
Raw Tweet (Tweets.csv)
   │
   ▼
1. Deduplication & Stratified 80/20 Split (11,562 Train / 2,890 Test, random_state=42)
   │
   ▼
2. RegEx Cleaning (nlp_utils.clean_text)
   ├── Lowercase conversion
   ├── Strip URLs (https?://\S+) & @mentions (@\w+)
   ├── Keep hashtag words (#(\w+) -> \1)
   └── Keep alphabetic tokens [a-z\s] & collapse whitespace
   │
   ▼
3. Tokenisation & Negation-Safe Stop-Word Filtering
   └── Remove NLTK English stop-words while KEEPING negations (not, no, nor, never, cant, dont...)
   │
   ▼
4. Feature Extraction (Fitted on Training Data ONLY to prevent leakage)
   ├── Sparse: Bag-of-Words (CountVectorizer) & TF-IDF Unigrams/Bigrams/Trigrams
   ├── Dense : Word2Vec CBoW (sg=0) & Skip-Gram (sg=1) 100-D document centroids
   └── Syntactic: Penn Treebank POS Tagging & POS-filtered TF-IDF (JJ*, RB*, VB* + negations)
   │
   ▼
5. Model Training, 5-Fold Cross-Validation & Streamlit Deployment (app.py + sentiment_model.joblib)

```

## 3. Results Comparison Table (Evaluated on Held-Out Test Set: 2,890 Tweets)

| Approach Family | Features | Classifier / Engine | Test Accuracy | **Test Macro-F1** | Precision (Negative) | Recall (Positive) | Training Time | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Heuristic (Rules)** | 72-Word Airline Lexicon + 2-Word Negation Flip | `heuristic_sentiment()` | `57.75%` | `0.5902` | `0.9186` | `0.7130` | `0.00s` | 
| **API / Ready-Made** | Raw Social Text (Punctuation + Caps + Emojis) | `NLTK VADER` (`compound`) | `58.24%` | `0.5880` | `0.8962` | `0.7457` | `0.00s` | 
| **ML (POS-Filtered)** | POS-Filtered (`JJ/RB/VB` + Negation) TF-IDF `(1,2)` | `LogisticRegression (balanced)` | `71.21%` | `0.6555` | `0.8555` | `0.6457` | `0.49s` | 
| **ML (Embeddings)** | Word2Vec Skip-Gram (`100-D` mean vector) | `LogisticRegression (balanced)` | `72.01%` | `0.6658` | `0.8741` | `0.7283` | `0.63s` | 
| **ML (Sparse BoW)** | Bag-of-Words `(1,1)` (`min_df=2`) | `MultinomialNB` | `78.37%` | `0.7092` | `0.8151` | `0.6891` | `0.01s` | 
| **ML (Sparse BoW)** | Bag-of-Words `(1,1)` (`min_df=2`) | `LogisticRegression (balanced)` | `77.37%` | `0.7265` | `0.8952` | `0.7783` | `0.51s` | 
| **ML (Sparse TF-IDF)** | TF-IDF Unigrams `(1,1)` (`min_df=2`) | `LogisticRegression (balanced)` | `78.06%` | `0.7356` | `0.8969` | `0.7870` | `0.50s` | 
| **ML (Best Deployed)** | **TF-IDF Unigrams + Bigrams `(1,2)` (`min_df=2`)** | **`LogisticRegression (balanced)`** | **`80.62%`** | **`0.7572`** | **`0.8856`** | **`0.7652`** | **`0.85s`** | 

* **5-Fold Stratified Cross-Validation (Training Set):** `0.7357 ± 0.0124` Macro-F1 (confirming strong generalisation with no data leakage).

## 4. Core NLP Topics Covered

1. **RegEx Text Cleaning & Negation Preservation (`Task 2`):** Reduces raw vocabulary from `30,105` noisy tokens to `11,175` clean alphabetic words (`11,026` after stop-word filtering, with `49.9%` hapax legomena). Preserving `not`, `no`, `never` prevents `"not happy with the delay"` from flipping into `"happy delay"`.

2. **Heuristic vs. API-Based Approaches (`Task 3`):** Compares our 72-word airline lexicon against `NLTK VADER`. Both achieve `~0.59` Macro-F1 because general rules miss implicit operational complaints (*"enormous lines at customer service and two agents"*).

3. **Bag-of-Words, TF-IDF & N-Grams (`Task 4`):** Verifies manual BoW and unsmoothed TF-IDF ($\text{tf} \cdot (\ln(N/\text{df}) + 1)$) against `scikit-learn` (`np.allclose == True`), and demonstrates how bigrams capture `"on hold"`, `"customer service"`, `"thank you"`, and `"cancelled flightled"`.

4. **Word2Vec CBoW & Skip-Gram (`Task 5`):** Trains 100-dimensional embeddings (`window=5, min_count=3, epochs=20, seed=42`) on `3,522` vocabulary words, comparing nearest neighbours (`rude` $\rightarrow$ `unhelpful`, `yelled`, `arrogant`) and projecting the top 60 words into 2-D via PCA.

5. **Part-of-Speech (POS) Tagging (`Task 7`):** Uses Penn Treebank POS tags to disambiguate context-dependent words (`park`, `book`), analyses tag distributions across sentiment classes, and shows why dropping nouns (`NN*`) hurts airline sentiment Macro-F1 (`0.7572` $\rightarrow$ `0.6555`).

## 5. Repository Structure

```
├── NLP_PR1.ipynb            # Complete executed Jupyter/Colab notebook (Tasks 1–7 + Task 8 plan & reflection)
├── NLP_PR1.html             # Standalone HTML export of the executed notebook with all plots
├── app.py                   # Streamlit web application (Task 8)
├── nlp_utils.py             # Shared RegEx cleaning & heuristic lexicon module used by notebook & app
├── sentiment_model.joblib   # Trained TF-IDF (1,2) + LogisticRegression model artifact
├── requirements.txt         # Pinned dependencies (written by notebook Task 6.7 with the versions used for training)
├── screenshots/             # Notebook plots + 5 app screenshots
└── README.md                # Project documentation, results table, and setup guide

```

## Screenshots

| Screen | File |
| ----- | ----- |
| App start screen | `screenshots/app_1_start.png` |
| Positive prediction | `screenshots/app_2_positive.png` |
| Negative prediction | `screenshots/app_3_negative.png` |
| ML probability chart | `screenshots/app_4_probabilities.png` |
| POS tags expander | `screenshots/app_5_pos.png` |
| EDA, top words, confusion matrices, feature size, PCA, comparison, POS | `screenshots/task*.png` |

## Video

`[Paste your Google Drive / Unlisted YouTube link here]`

## 6. How to Run in Google Colab & Locally

### Option A: Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and upload **`NLP_PR1.ipynb`** and **`Tweets.csv`**.

2. Click **Runtime → Run all**. The first cell automatically installs all packages, downloads NLTK corpora, writes `nlp_utils.py`, trains all models, and exports `sentiment_model.joblib`.

### Option B: Run the Streamlit App Locally

```
# 1. Clone the repository and install dependencies
pip install -r requirements.txt

# 2. Launch the Streamlit web app
streamlit run app.py

```

### Option C: Deploy on Streamlit Community Cloud (Recommended 3 Git Commits)

```
git init
git add nlp_utils.py NLP_PR1.ipynb NLP_PR1.html
git commit -m "Add RegEx cleaning pipeline, nlp_utils module, and EDA notebook"

git add sentiment_model.joblib
git commit -m "Add BoW, TF-IDF, N-gram and Word2Vec experiments with trained sentiment model"

git add app.py requirements.txt README.md
git commit -m "Add Streamlit app, pinned requirements, and project documentation"

```

## 7. Tools & Pinned Library Versions

* **Python:** `3.10+` / `3.11+`

* **scikit-learn:** `1.6.1` *(Pinned in `requirements.txt` for `joblib` model compatibility)*

* **Streamlit:** `1.42.0`

* **NLTK:** `3.9.1`

* **pandas:** `2.2.3`

* **NumPy:** `2.1.3`

* **SciPy:** `1.15.2`

* **joblib:** `1.4.2`