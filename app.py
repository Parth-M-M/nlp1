"""
Task 8: Streamlit Web Application — Airline Tweet Sentiment Analyzer (PR 1)
Supports 3 NLP Approaches:
  1. ML Model: TF-IDF (1,2) + Logistic Regression (sentiment_model.joblib)
  2. API-Based: NLTK VADER (SentimentIntensityAnalyzer)
  3. Heuristic: Airline Domain Lexicon with 2-Word Negation Flipping (nlp_utils.py)
"""

from typing import Dict, List, Tuple

import joblib
import nltk
import pandas as pd
import streamlit as st

from nlp_utils import clean_text, heuristic_sentiment_scores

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


# 3. Cached loading of the sklearn Pipeline saved by the notebook (Task 6.7 / 8.3)
@st.cache_resource
def load_sentiment_model(model_path: str = "sentiment_model.joblib"):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    model = joblib.load(model_path)

    # If it's already a Pipeline (has predict_proba), return as-is
    if hasattr(model, "predict_proba"):
        return model

    # Otherwise, reconstruct Pipeline from the saved dict (vocab, idf, W, b, labels, ngram_range)
    if isinstance(model, dict):
        vocab = model.get("vocab")
        idf = model.get("idf")
        W = model.get("W")  # shape (n_features, n_classes)
        b = model.get("b")  # shape (n_classes,)
        labels = model.get("labels")
        ngram_range = model.get("ngram_range", (1, 2))

        if vocab is None or idf is None or W is None or b is None or labels is None:
            st.error("sentiment_model.joblib dict is missing required keys (vocab, idf, W, b, labels).")
            st.stop()

        # Reconstruct TfidfVectorizer
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=2,
            vocabulary=vocab,
            lowercase=True,
        )
        # Set the fitted idf_ attribute
        vectorizer.idf_ = np.array(idf)
        vectorizer._tfidf._idf_diag = np.diag(idf)  # internal sparse diag matrix

        # Reconstruct LogisticRegression
        n_classes = len(labels)
        n_features = W.shape[0]

        clf = LogisticRegression(
            class_weight='balanced',
            solver='lbfgs',
            max_iter=1000,
            random_state=42,
        )
        # Set fitted attributes
        clf.classes_ = np.array(labels)
        clf.coef_ = W.T  # shape (n_classes, n_features)
        clf.intercept_ = b  # shape (n_classes,)

        # Create Pipeline
        pipeline = Pipeline([
            ("tfidf", vectorizer),
            ("clf", clf),
        ])

        # Mark as fitted
        pipeline._sklearn_is_fitted_ = True

        return pipeline

    st.error("sentiment_model.joblib is not a scikit-learn Pipeline or a compatible dict. Re-run notebook Task 6.7 and commit the new file.")
    st.stop()


@st.cache_resource
def get_vader():
    from nltk.sentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()


def run_vader_sentiment(raw_text: str) -> Tuple[str, float, Dict[str, float]]:
    """Score raw text with NLTK VADER (designed for social-media text, so no cleaning)."""
    scores = get_vader().polarity_scores(raw_text)
    comp = scores["compound"]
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
    raw_tags = nltk.pos_tag(tokens)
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
                "⚠️ After RegEx cleaning (removing URLs, `@mentions`, numbers, punctuation and emojis) "
                "no words are left. The ML model has nothing to read; try VADER, which reads emojis in the raw text."
            )

        # Execute selected approach
        if approach.startswith("ML Model"):
            if not cleaned:
                st.stop()
            model = load_sentiment_model("sentiment_model.joblib")
            pred_label = str(model.predict([cleaned])[0])
            probs_arr = model.predict_proba([cleaned])[0]
            probs_dict = {str(c): float(p) for c, p in zip(model.classes_, probs_arr)}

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
