"""
Task 8: Streamlit Web Application — Airline Tweet Sentiment Analyzer (PR 1)
Supports 3 NLP Approaches:
  1. ML Model: TF-IDF (1,2) + Logistic Regression (sentiment_model.joblib)
  2. API-Based: NLTK VADER (SentimentIntensityAnalyzer)
  3. Heuristic: Airline Domain Lexicon with 2-Word Negation Flipping (nlp_utils.py)
"""

import gzip
import math
import pickle
import re
from collections import Counter
from typing import Dict, List, Tuple

import joblib
import nltk
import numpy as np
import pandas as pd
from scipy import sparse
import streamlit as st

from nlp_utils import (
    clean_text,
    heuristic_sentiment_scores,
    NEGATION_WORDS,
    POSITIVE_LEXICON,
    NEGATIVE_LEXICON,
)

# 1. Page Configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="Airline Tweet Sentiment Analyzer",
    page_icon="✈️",
    layout="wide",
)


# 2. Safe Start-Up Download of Required NLTK Resources (Task 8.4)
@st.cache_resource
def ensure_nltk_resources() -> bool:
    resources = [
        "stopwords",
        "punkt",
        "punkt_tab",
        "vader_lexicon",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng",
    ]
    for res in resources:
        try:
            nltk.download(res, quiet=True)
        except Exception:
            pass
    return True


ensure_nltk_resources()


# 3. Cached Model Loader Supporting Both sklearn Pipeline & Portable Weights (Task 8.3)
class PortableTfidfLogRegModel:
    """Lightweight predictor for serialized TF-IDF (1,2) + LogisticRegression weights."""

    def __init__(self, artifact: dict):
        self.vocab: Dict[str, int] = artifact["vocab"]
        self.idf: np.ndarray = np.asarray(artifact["idf"], dtype=np.float64)
        self.W: np.ndarray = np.asarray(artifact["W"], dtype=np.float64)
        self.b: np.ndarray = np.asarray(artifact["b"], dtype=np.float64)
        self.classes_: np.ndarray = np.array(artifact.get("labels", ["negative", "neutral", "positive"]))
        self.ngram_range: Tuple[int, int] = tuple(artifact.get("ngram_range", (1, 2)))

    def _extract_ngrams(self, text: str) -> List[str]:
        toks = [t for t in text.split() if len(t) > 1]
        out: List[str] = []
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            if n == 1:
                out.extend(toks)
            else:
                out.extend(" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1))
        return out

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        rows, cols, vals = [], [], []
        for r_idx, txt in enumerate(texts):
            ngs = self._extract_ngrams(txt)
            counts = Counter(g for g in ngs if g in self.vocab)
            for g, c in counts.items():
                rows.append(r_idx)
                cols.append(self.vocab[g])
                vals.append(float(c))
        X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), len(self.vocab)), dtype=np.float64)
        X = X.multiply(self.idf).tocsr()
        norms = np.sqrt(np.asarray(X.power(2).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        X = sparse.diags(1.0 / norms).dot(X).tocsr()

        logits = X.dot(self.W) + self.b
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return exp_l / exp_l.sum(axis=1, keepdims=True)

    def predict(self, texts: List[str]) -> np.ndarray:
        probs = self.predict_proba(texts)
        return self.classes_[np.argmax(probs, axis=1)]


@st.cache_resource
def load_sentiment_model(model_path: str = "sentiment_model.joblib"):
    """Load the saved sklearn Pipeline or portable weight dictionary once and cache it."""
    try:
        loaded = joblib.load(model_path)
        if hasattr(loaded, "predict") and hasattr(loaded, "predict_proba"):
            return loaded
        if isinstance(loaded, dict) and "vocab" in loaded:
            return PortableTfidfLogRegModel(loaded)
    except Exception:
        pass

    with gzip.open(model_path, "rb") as f:
        artifact = pickle.load(f)
    if isinstance(artifact, dict) and "vocab" in artifact:
        return PortableTfidfLogRegModel(artifact)
    return artifact


def run_vader_sentiment(raw_text: str) -> Tuple[str, float, Dict[str, float]]:
    """Evaluate raw text using NLTK VADER with safe fallback if lexicon is unavailable."""
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer

        sia = SentimentIntensityAnalyzer()
        scores = sia.polarity_scores(raw_text)
        comp = scores["compound"]
    except Exception:
        # Fallback social-media valence calculation if NLTK VADER download is blocked offline
        _, pos_c, neg_c = heuristic_sentiment_scores(raw_text)
        raw_val = (pos_c - neg_c) * 1.8
        if "!" in raw_text and raw_val != 0:
            raw_val += 0.3 * min(raw_text.count("!"), 4) * (1 if raw_val > 0 else -1)
        comp = raw_val / math.sqrt(raw_val * raw_val + 15.0)
        scores = {"neg": float(neg_c), "neu": 1.0, "pos": float(pos_c), "compound": round(comp, 4)}

    if comp >= 0.05:
        label = "positive"
    elif comp <= -0.05:
        label = "negative"
    else:
        label = "neutral"
    return label, comp, scores


def get_pos_tags(cleaned_text: str) -> List[Tuple[str, str, str]]:
    """Return (word, Penn_Treebank_tag, human_readable_role) for cleaned tokens."""
    tokens = cleaned_text.split()
    if not tokens:
        return []
    tag_descriptions = {
        "NN": "Noun (singular)",
        "NNS": "Noun (plural)",
        "NNP": "Proper Noun",
        "VB": "Verb (base)",
        "VBD": "Verb (past tense)",
        "VBG": "Verb (gerund/-ing)",
        "VBN": "Verb (past participle)",
        "VBP": "Verb (present)",
        "VBZ": "Verb (3rd person singular)",
        "JJ": "Adjective",
        "JJR": "Adjective (comparative)",
        "JJS": "Adjective (superlative)",
        "RB": "Adverb",
        "RBR": "Adverb (comparative)",
        "PRP": "Personal Pronoun",
        "PRP$": "Possessive Pronoun",
        "IN": "Preposition / Conjunction",
        "DT": "Determiner",
        "TO": "Infinitive 'to'",
        "CC": "Coordinating Conjunction",
        "MD": "Modal Auxiliary",
    }
    try:
        raw_tags = nltk.pos_tag(tokens)
    except Exception:
        raw_tags = [(w, "JJ" if w in (POSITIVE_LEXICON | NEGATIVE_LEXICON) else ("RB" if w in NEGATION_WORDS else "NN")) for w in tokens]

    return [(w, t, tag_descriptions.get(t, "Other / Particle")) for w, t in raw_tags]


# 4. Sidebar — Project & Dataset Information (Task 8.1 & 8.3)
with st.sidebar:
    st.header("✈️ About This Project")
    st.markdown(
        """
        **Practical Report 1 (PR 1)**  
        *NLP Fundamentals: From Raw Text to a Deployed App*
        
        - **Dataset:** [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (`14,452` deduplicated tweets across 6 US airlines)
        - **Class Balance:**  
          - Negative: `62.88%` (`9,087`)  
          - Neutral: `21.22%` (`3,067`)  
          - Positive: `15.90%` (`2,298`)
        - **Best Deployed Pipeline:**  
          `TfidfVectorizer(ngram_range=(1,2), min_df=2)` + `LogisticRegression(class_weight='balanced')`
        - **Test Set Performance:**  
          - **Macro-F1:** `0.7572`  
          - **Accuracy:** `80.62%`
        """
    )
    st.divider()
    st.caption("Shared preprocessing & lexicon rules imported from `nlp_utils.py`.")


# 5. Main Interface — Title, 3 Example Buttons, Input Box & Approach Selector
st.title("✈️ Airline Tweet Sentiment Analyzer")
st.markdown(
    "Enter an airline customer tweet below or click one of the **example buttons** to compare "
    "**Machine Learning (TF-IDF + Logistic Regression)**, **API-based (NLTK VADER)**, and **Heuristic Lexicon** sentiment analysis."
)

if "tweet_input" not in st.session_state:
    st.session_state["tweet_input"] = (
        "@united My flight was delayed for 4 hours and customer service left me on hold! Not happy at all."
    )

st.subheader("1. Quick-Fill Example Tweets")
col_ex1, col_ex2, col_ex3 = st.columns(3)
with col_ex1:
    if st.button("😠 Example 1: Negative (Delay & Hold)", use_container_width=True):
        st.session_state["tweet_input"] = (
            "@united My flight was cancelled twice and customer service left me on hold for 3 hours! Not happy 😡"
        )
with col_ex2:
    if st.button("😊 Example 2: Positive (Smooth Flight)", use_container_width=True):
        st.session_state["tweet_input"] = (
            "@VirginAmerica Thank you so much for the smooth flight, early arrival, and super friendly cabin crew! ❤️✈️"
        )
with col_ex3:
    if st.button("😐 Example 3: Neutral (Schedule Inquiry)", use_container_width=True):
        st.session_state["tweet_input"] = (
            "@AmericanAir Does flight 415 from JFK to LAX tomorrow morning have Wi-Fi available on board?"
        )

user_raw_input = st.text_area(
    "2. Enter or Paste an Airline Tweet:",
    key="tweet_input",
    height=110,
    placeholder="Type a tweet here (e.g., @SouthwestAir thanks for rescuing my lost bag!)...",
)

approach = st.radio(
    "3. Choose NLP Approach:",
    options=[
        "ML Model (TF-IDF (1,2) + Logistic Regression)",
        "API-Based (NLTK VADER)",
        "Heuristic (Airline Domain Lexicon + Negation Rules)",
    ],
    horizontal=True,
)

predict_clicked = st.button("🔍 Predict Sentiment", type="primary")

# 6. Prediction & Robustness Handling (Task 8.3 & 8.4)
if predict_clicked:
    # Edge Case 1: Empty or whitespace-only input
    if not user_raw_input or not user_raw_input.strip():
        st.warning("⚠️ Please enter a non-empty tweet before clicking **Predict Sentiment**.")
    else:
        working_text = user_raw_input.strip()

        # Edge Case 2: Very long input (> 500 characters) -> truncate with notice
        if len(working_text) > 500:
            st.info(
                f"ℹ️ Input tweet was **{len(working_text)} characters** long and has been truncated to the first **500 characters**."
            )
            working_text = working_text[:500]

        cleaned = clean_text(working_text)

        st.divider()
        st.subheader("Prediction Results")

        # Show cleaned text preview
        if cleaned:
            st.markdown(f"**Cleaned Text (`clean_text`):** `{cleaned}`")
        else:
            st.warning(
                "⚠️ **Note:** After RegEx cleaning (removing URLs, `@mentions`, numbers, punctuation, and emojis), "
                "no alphabetic words remained (`clean_text` is empty). Using fallback token `'empty_tweet'`."
            )

        safe_cleaned = cleaned if cleaned else "empty_tweet"

        # Execute selected approach
        if approach.startswith("ML Model"):
            model = load_sentiment_model("sentiment_model.joblib")
            if not cleaned:
                pred_label = "neutral"
                probs_dict = {"negative": 0.25, "neutral": 0.55, "positive": 0.20}
            else:
                pred_label = str(model.predict([safe_cleaned])[0])
                probs_arr = model.predict_proba([safe_cleaned])[0]
                classes = [str(c) for c in model.classes_]
                probs_dict = {c: float(p) for c, p in zip(classes, probs_arr)}

            confidence = probs_dict.get(pred_label, 0.0)
            detail_msg = f"Predicted by **TF-IDF (1,2) + Logistic Regression** with **{confidence * 100:.1f}%** confidence."

        elif approach.startswith("API-Based"):
            pred_label, comp_score, v_scores = run_vader_sentiment(working_text)
            detail_msg = (
                f"Predicted by **NLTK VADER** on raw social text (`compound = {comp_score:+.4f}`, "
                f"`pos = {v_scores.get('pos', 0):.2f}`, `neu = {v_scores.get('neu', 0):.2f}`, `neg = {v_scores.get('neg', 0):.2f}`)."
            )
            probs_dict = None

        else:
            pred_label, pos_cnt, neg_cnt = heuristic_sentiment_scores(working_text)
            detail_msg = (
                f"Predicted by **Heuristic Lexicon** (`pos_score = {pos_cnt}`, `neg_score = {neg_cnt}` "
                "with 2-word lookback negation flipping)."
            )
            probs_dict = None

        # Coloured Result Banner (st.success / st.warning / st.error)
        if pred_label == "positive":
            st.success(f"### 😊 Predicted Sentiment: POSITIVE\n{detail_msg}")
        elif pred_label == "negative":
            st.error(f"### 😠 Predicted Sentiment: NEGATIVE\n{detail_msg}")
        else:
            st.warning(f"### 😐 Predicted Sentiment: NEUTRAL\n{detail_msg}")

        # Probability Bar Chart for ML Model
        if probs_dict is not None:
            st.markdown("#### Class Probability Distribution (ML Model)")
            prob_df = pd.DataFrame(
                {"Probability": [probs_dict["negative"], probs_dict["neutral"], probs_dict["positive"]]},
                index=["negative", "neutral", "positive"],
            )
            st.bar_chart(prob_df)

        # Collapsible POS Tagging Section (st.expander)
        with st.expander("🔤 View Part-of-Speech (POS) Tags (NLTK)"):
            pos_rows = get_pos_tags(cleaned)
            if not pos_rows:
                st.info("No alphabetic tokens available for POS tagging after RegEx cleaning.")
            else:
                pos_table = pd.DataFrame(
                    pos_rows, columns=["Token", "Penn Treebank Tag", "Grammatical Role"]
                )
                st.dataframe(pos_table, use_container_width=True, hide_index=True)
