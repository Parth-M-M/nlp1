"""
Shared NLP utility module for PR 1: Airline Tweet Sentiment Analyzer.
Used by both NLP_PR1.ipynb and the Streamlit web application (app.py).
"""

import re
from typing import Dict, List, Set, Tuple

# Negation words preserved during stop-word removal and used for polarity flipping
NEGATION_WORDS: Set[str] = {
    "no", "not", "nor", "never", "none", "neither", "cannot", "cant",
    "dont", "didnt", "wasnt", "isnt", "arent", "wont", "wouldnt",
    "shouldnt", "couldnt", "doesnt", "havent", "hasnt", "hadnt", "without"
}

# Domain-specific positive lexicon (36 words chosen from Task 2.5 airline tweet analysis)
POSITIVE_LEXICON: Set[str] = {
    "thanks", "thank", "great", "love", "awesome", "best", "good", "amazing",
    "helpful", "friendly", "nice", "appreciate", "excellent", "smooth", "happy",
    "wonderful", "fantastic", "sweet", "kudos", "comfortable", "early", "upgraded",
    "upgrade", "fast", "pleasant", "impressed", "polite", "efficient", "super",
    "enjoyed", "perfect", "safe", "rock", "rocks", "rescued", "outstanding"
}

# Domain-specific negative lexicon (36 words chosen from Task 2.5 airline tweet analysis)
NEGATIVE_LEXICON: Set[str] = {
    "cancelled", "delayed", "delay", "hours", "hold", "lost", "rude", "worst",
    "bad", "stuck", "late", "luggage", "bag", "bags", "waiting", "wait",
    "terrible", "horrible", "awful", "missed", "broken", "unacceptable", "poor",
    "pathetic", "useless", "ridiculous", "disappointed", "frustrated", "stranded",
    "overbooked", "charged", "fee", "fees", "ruined", "slow", "dirty"
}

# Standard English stop-words (NLTK list) with negation words removed
DEFAULT_STOPWORDS: Set[str] = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "only",
    "own", "same", "so", "than", "too", "very", "s", "t", "can", "will",
    "just", "should", "now", "d", "ll", "m", "o", "re", "ve", "y"
} - NEGATION_WORDS


def clean_text(s: str) -> str:
    """
    Clean raw airline tweet text using Regular Expressions:
    1. Convert to lowercase
    2. Remove URLs (http/https/www)
    3. Remove @mentions
    4. Convert #hashtags to the word itself (strip '#' symbol)
    5. Remove HTML character entities (e.g. &amp;, &gt;)
    6. Remove numbers, punctuation, and special symbols (keep a-z and whitespace)
    7. Collapse repeated whitespace and strip leading/trailing spaces
    """
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"#(\w+)", r"\1", s)
    s = re.sub(r"&\w+;", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize_and_filter(cleaned_text: str, stopwords: Set[str] = DEFAULT_STOPWORDS) -> List[str]:
    """Tokenise cleaned text and remove English stop-words while preserving negation words."""
    if not isinstance(cleaned_text, str) or not cleaned_text.strip():
        return []
    return [tok for tok in cleaned_text.split() if tok not in stopwords and len(tok) > 1]


def heuristic_sentiment_scores(text: str) -> Tuple[str, int, int]:
    """
    Compute positive and negative lexicon counts with 2-word lookback negation flipping.
    Returns (predicted_label, pos_score, neg_score).
    """
    cleaned = clean_text(text)
    tokens = cleaned.split()
    pos_score = 0
    neg_score = 0

    for i, word in enumerate(tokens):
        prev_window = tokens[max(0, i - 2):i]
        is_negated = any(prev_word in NEGATION_WORDS for prev_word in prev_window)

        if word in POSITIVE_LEXICON:
            if is_negated:
                neg_score += 1
            else:
                pos_score += 1
        elif word in NEGATIVE_LEXICON:
            if is_negated:
                pos_score += 1
            else:
                neg_score += 1

    if pos_score > neg_score:
        label = "positive"
    elif neg_score > pos_score:
        label = "negative"
    else:
        label = "neutral"

    return label, pos_score, neg_score


def heuristic_sentiment(text: str) -> str:
    """Return 'positive', 'negative', or 'neutral' using the domain lexicon and negation rules."""
    label, _, _ = heuristic_sentiment_scores(text)
    return label
