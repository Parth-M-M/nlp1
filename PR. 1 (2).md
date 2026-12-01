

**RED & WHITE SKILL EDUCATION**

**NATURAL LANGUAGE PROCESSING**

NLP Fundamentals: From Raw Text to a Deployed App

PR 1

*Project Definition*

*Topics: NLP Pipeline · RegEx Cleaning · Heuristic & API-based Approaches · Bag-of-Words · TF-IDF · N-Grams · Word2Vec (CBoW & Skip-gram) · Text Classification · POS Tagging · Streamlit Deployment*

> > **Total Marks: 10  ·  Project Duration: 2 Days (2 Hours per Day)**

| Field | Detail |
| :---- | :---- |
| **Institute** | Red & White Skill Education |
| **Subject** | Natural Language Processing (NLP) |
| **Project** | Practical Report 1 (PR 1\) — Airline Tweet Sentiment Analyzer: from raw tweets to a deployed Streamlit app |
| **Total Marks** | 10 |
| **Project Duration** | 2 Days · 2 Hours per Day \= 4 Hours |
| **Dataset** | Twitter US Airline Sentiment (Kaggle) — about 14,640 real, noisy tweets labelled negative / neutral / positive |
| **Task Type** | 3-class text classification (sentiment analysis), compared across three NLP approaches |
| **Framework** | Python 3.9+, pandas, re, NLTK, scikit-learn, gensim, matplotlib, Streamlit (Jupyter Notebook \+ app.py) |
| **Deliverables** | NLP\_PR1.ipynb \+ app.py \+ saved model \+ requirements.txt \+ GitHub repository \+ live Streamlit URL \+ video |
| **Scope** | Only the NLP Fundamentals topics listed below. Deep learning models (LSTM, Transformers, BERT), Hugging Face models and large-language-model APIs are NOT part of this practical. |

**Lecture Topic Coverage Map — NLP Fundamentals**

| Task | Lecture Topics Covered (NLP Fundamentals) |
| :---- | :---- |
| **Task 1** | What is NLP, need and applications, common NLP tasks and approaches, challenges in NLP, the NLP pipeline |
| **Task 2** | Sentiment analysis project: text cleaning with Regular Expressions (RegEx) and tokenisation |
| **Task 3** | Different NLP approaches: Heuristic approach and API-based approach |
| **Task 4** | Feature extraction and techniques: Bag-of-Words, TF-IDF, N-Grams |
| **Task 5** | Word Embeddings, Word2Vec, CBoW and Skip-gram |
| **Task 6** | What is text classification, classification pipeline, comparison of BoW / N-grams / TF-IDF / Word2Vec approaches |
| **Task 7** | POS Tagging and how POS tagging works |
| **Task 8** | Build the NLP project and deploy on Streamlit |

# **§ 1 · Dataset**

This project uses the Twitter US Airline Sentiment dataset, a collection of real tweets about six major US airlines from February 2015 that were labelled by human contributors as positive, neutral or negative. Tweets are exactly the kind of text that makes NLP hard: @mentions, URLs, hashtags, emojis, slang, misspellings, sarcasm and negation ('not happy', 'never again'). That makes it ideal for practising RegEx cleaning, comparing approaches and understanding why a pipeline is needed before any model can read the text.

| Field | Detail |
| :---- | :---- |
| **Dataset Name** | Twitter US Airline Sentiment |
| **Kaggle URL** | https\://www\.kaggle.com/datasets/crowdflower/twitter-airline-sentiment |
| **File** | Tweets.csv (the SQLite file in the download is not needed) |
| **Rows / Columns** | About 14,640 tweets and 15 columns; only 3 columns are needed in this project (listed below) |
| **Class Balance** | Strongly imbalanced: roughly 63% negative, 21% neutral, 16% positive — so accuracy alone is misleading; macro-F1 is the main metric |
| **Known Data Issues** | A few dozen exact duplicate tweets, every tweet starts with an airline @mention, many URLs and hashtags, mixed case and informal spelling |
| **Source / Licence** | Originally published by CrowdFlower (Figure Eight); freely available on Kaggle for educational use — cite the Kaggle page in your README |

**Columns used in this project:**

| Column | Type | Description |
| :---- | :---- | :---- |
| **text** | *Text* | The raw tweet. This is the only input to the NLP pipeline. |
| **airline\_sentiment** | *Text* | Target label: negative, neutral or positive. |
| **airline** | *Text* | Airline named in the tweet — used only for EDA (sentiment by airline), NOT as a model feature. |

**Note:** Download Tweets.csv from Kaggle (a free account is needed to download). Keep the raw file untouched and create a new column clean\_text for every cleaned version. Split the data with train\_test\_split(test\_size=0.2, random\_state=42, stratify=y) BEFORE fitting any vectorizer or Word2Vec model so that no information from the test tweets leaks into training.

| Field | Detail |
| :---- | :---- |
| **Install** | pip install pandas numpy scikit-learn nltk gensim matplotlib seaborn joblib streamlit |
| **NLTK resources** | nltk.download for: stopwords, punkt, vader\_lexicon, averaged\_perceptron\_tagger. If a LookupError names a different resource (for example punkt\_tab or averaged\_perceptron\_tagger\_eng), download exactly the name shown in the error message — resource names changed in recent NLTK versions. |
| **Reproducibility** | Set random\_state=42 everywhere and np.random.seed(42). For Word2Vec use seed=42 and workers=1 to get repeatable vectors. |

# **§ 2 · Project Tasks — What to Do**

Complete ALL tasks. Tasks 1-7 go in one notebook named NLP\_PR1.ipynb; Task 8 is the Streamlit app (app.py). Begin every notebook task with a Markdown cell stating the task title, a one-sentence objective and the expected output. Keep Markdown explanations short and in your own words. Your goal is to understand WHY each step of the NLP pipeline exists, not just to run the code.

## **Task 1: NLP Fundamentals, Pipeline & Data Exploration**

| \# | Action | Details / Configuration |
| :---: | :---- | :---- |
| **1.1** | **What is NLP and why we need it — Markdown** | In 5-8 sentences explain: what NLP is, why computers need it (text is unstructured and humans produce huge amounts of it), and five real applications (for example search engines, spam filtering, chatbots, machine translation, customer-review analysis). Link at least two applications to Indian use cases. |
| **1.2** | **Common NLP tasks and approaches — Markdown table** | Make a table of at least 6 common NLP tasks (text classification, sentiment analysis, named-entity recognition, POS tagging, machine translation, summarisation, question answering) with a one-line description and an example. Add a second small table of the three approach families covered in this practical: Heuristic (rules), API-based (ready-made service) and Machine-Learning-based (BoW / N-grams / TF-IDF / Word2Vec). |
| **1.3** | **The NLP pipeline — Markdown diagram** | Describe or draw the pipeline stages: data collection → text cleaning → tokenisation → stop-word handling → feature extraction → model training → evaluation → deployment. Under each stage write the concrete step you will perform on the airline tweets and name the task in this document where you do it. |
| **1.4** | **Load and inspect** | df \= pd.read\_csv('Tweets.csv'). Print df.shape, df\[\['text','airline\_sentiment','airline'\]\].head(), isnull counts for the 3 columns and the number of duplicate tweets. Drop duplicate rows. Print 5 raw tweets in full. |
| **1.5** | **EDA plots** | Plot (a) sentiment class counts with percentages, (b) sentiment by airline as a stacked or grouped bar chart, (c) histogram of tweet length in words with mean and median marked. Markdown: state the class imbalance and what it means for choosing metrics. |
| **1.6** | **Challenges in NLP — evidence from real tweets** | Find at least 5 real tweets in the dataset that demonstrate NLP challenges (use pandas filtering or keyword search): (a) negation, (b) sarcasm or irony, (c) slang or misspelling, (d) emojis or special symbols, (e) a tweet whose true sentiment would be hard for a person to label. Display them in a table with a one-sentence explanation of why each is hard for a computer. Do NOT invent tweets — they must come from the file. |

## **Task 2: Text Cleaning with RegEx & Tokenisation**

| \# | Action | Details / Configuration |
| :---: | :---- | :---- |
| **2.1** | **Design the cleaning rules — Markdown** | List every cleaning rule you will apply and why: lowercase, remove URLs, remove @mentions, handle hashtags (keep the word, drop the symbol), remove numbers and punctuation, collapse extra spaces. Note which rules might remove useful information (for example punctuation such as '\!\!\!' or emojis can carry sentiment). |
| **2.2** | **RegEx practice cells** | Before writing the final function, test each pattern on small example strings with re.sub / re.findall and print the result: URLs ('https?://\\S+'), @mentions ('@\\w+'), hashtags ('\#(\\w+)' replaced by the captured word), numbers, punctuation ('\[^a-z\\s\]'), repeated whitespace ('\\s+'). Add a short Markdown table: pattern, meaning of each symbol, example match. |
| **2.3** | **clean\_text() function** | Write clean\_text(s) that applies all rules in a sensible order (lowercase first, URLs and mentions BEFORE punctuation removal). Add a column clean\_text. Print 5 raw and cleaned tweets side by side. Check that no tweet becomes completely empty; report how many tweets are empty after cleaning and how you handled them. |
| **2.4** | **Tokenisation and stop-words** | Tokenise the cleaned text with nltk.word\_tokenize (or str.split) and remove English stop-words using the NLTK list BUT keep negation words such as no, not, nor, never (remove them from your stop-word set). Show a before/after example with 'not happy with the delay'. Markdown: explain why blindly removing all stop-words can reverse the meaning of a sentiment sentence. |
| **2.5** | **Vocabulary statistics** | Count the vocabulary size before and after cleaning, the 20 most frequent tokens per sentiment class and the number of words that appear only once. Plot the top 15 words for the negative and positive classes side by side. Markdown: which words are surprising and what does the frequency distribution suggest about min\_df and max\_features settings you will use in Task 4? |

## **Task 3: Different NLP Approaches — Heuristic & API-based**

| \# | Action | Details / Configuration |
| :---: | :---- | :---- |
| **3.1** | **Approaches overview — Markdown** | Explain the three approaches in your own words with advantages and disadvantages: (1) Heuristic — hand-written rules and word lists; (2) API-based — send text to a ready-made engine and receive a sentiment score; (3) ML-based — learn from labelled data (Tasks 4-6). State when you would choose each in a real company (budget, data availability, accuracy needed, privacy). |
| **3.2** | **Heuristic approach** | Build your own tiny sentiment lexicon: 30-40 positive words and 30-40 negative words chosen after studying Task 2.5 (they must be specific to airline tweets, for example delay, lost, rude, cancelled versus thanks, great, friendly). Write heuristic\_sentiment(text) that counts positive and negative words, flips the polarity of a word when one of the previous two words is a negation (not, no, never), and returns positive / negative / neutral (neutral when the scores are equal or no word matches). Test on 5 hand-picked tweets and show the scores. |
| **3.3** | **API-based approach** | Use a ready-made sentiment engine without any training: NLTK VADER (SentimentIntensityAnalyzer) or TextBlob. For VADER use the compound score: 0.05 or above \= positive, \-0.05 or below \= negative, otherwise neutral. Apply it to the raw tweets (VADER is designed for social-media text). Markdown: explain that cloud services (Google Cloud Natural Language, AWS Comprehend, Azure Text Analytics) work the same way — you send text, they return JSON with a sentiment — but need an account, API key and billing, so you only DESCRIBE them here. |
| **3.4** | **Evaluate both on the same test set** | After your stratified split (80/20, random\_state=42), run the heuristic and API-based approaches on the TEST tweets. Report accuracy, macro-F1, per-class precision and recall and a confusion matrix for each. Put the numbers in a small table. Do not assume which approach will win — report what you measure. |
| **3.5** | **Where do rules and ready-made tools fail?** | Show 4 test tweets that each approach got wrong (2 per approach) and explain the cause in one sentence each (for example domain words like 'delay' that the general-purpose engine does not treat as negative, or sarcasm). Markdown: what does this tell you about the need for a model trained on domain data? |

## **Task 4: Feature Extraction — Bag-of-Words, TF-IDF & N-Grams**

| \# | Action | Details / Configuration |
| :---: | :---- | :---- |
| **4.1** | **Why feature extraction — Markdown** | Explain that models need numbers, not text, and that feature extraction converts each document into a numeric vector. Add a comparison table of Bag-of-Words, TF-IDF and N-grams: what each captures, what it ignores (word order, meaning), vector size, sparsity and a typical weakness. |
| **4.2** | **Bag-of-Words by hand and with sklearn** | Take 4 tiny sentences you write yourself (include one negation). Build the BoW matrix manually with a Python dictionary or Counter, then with CountVectorizer. Display both as DataFrames with the vocabulary as column names and confirm they match. Markdown: why are 'the movie was good, not bad' and 'the movie was bad, not good' hard to separate with BoW? |
| **4.3** | **TF-IDF by hand** | For the same 4 sentences compute TF-IDF manually in NumPy / pandas using: tf \= count of the word in the document, idf \= ln(N / df) \+ 1 (N \= number of documents, df \= number of documents containing the word). Compare with TfidfVectorizer(smooth\_idf=False, norm=None), which uses exactly this formula, using np.allclose. Then show that the default TfidfVectorizer() output differs and explain the two differences (smoothing and L2 normalisation). Markdown: why does a word that appears in every document get a low weight? |
| **4.4** | **BoW and TF-IDF on the airline tweets** | Fit CountVectorizer and TfidfVectorizer on the TRAINING clean\_text only; transform train and test. Print the matrix shapes, vocabulary size, number of non-zero entries and sparsity percentage. Try min\_df=2 and max\_features=5000 and show how vocabulary size changes. Markdown: why must the vectoriser be fitted on training data only? |
| **4.5** | **N-Grams** | Use ngram\_range=(1,1), (1,2) and (1,3) with TfidfVectorizer. Report the vocabulary size for each. Show the 15 highest-weighted bigrams for the negative class and the positive class (hint: average the TF-IDF rows of each class). Markdown: give two examples from your output where a bigram (for example 'not happy' or 'customer service') carries meaning that its separate words do not, and explain the cost of larger n (vocabulary explosion, sparsity). |
| **4.6** | **Feature-size experiment** | Plot vocabulary size and training-matrix memory (use X.data.nbytes) against ngram\_range and against max\_features (1000, 3000, 5000, 10000). One chart with two lines is enough. Markdown: how would you choose a sensible setting? |

## **Task 5: Word Embeddings, Word2Vec — CBoW & Skip-gram**

| \# | Action | Details / Configuration |
| :---: | :---- | :---- |
| **5.1** | **Word embeddings — Markdown** | Explain: BoW / TF-IDF treat every word as an unrelated column (sparse, no meaning), while word embeddings place each word as a short dense vector (for example 100 numbers) so that words used in similar contexts get similar vectors. Include the idea 'a word is known by the company it keeps'. |
| **5.2** | **CBoW vs Skip-gram — Markdown table** | Explain the two Word2Vec architectures: CBoW predicts the centre word from its surrounding context words; Skip-gram predicts the context words from the centre word. Add a table: input, output, training speed, performance on rare words, performance on frequent words, when to prefer each. Include a hand-drawn or typed example for the sentence 'the flight was delayed again' with window \= 2 showing the (context → centre) pairs for CBoW and the (centre → context) pairs for Skip-gram. |
| **5.3** | **Train both models** | With gensim: Word2Vec(sentences=train\_tokens, vector\_size=100, window=5, min\_count=3, sg=0, epochs=20, seed=42, workers=1) for CBoW and the same with sg=1 for Skip-gram, where train\_tokens is the list of token lists from the TRAINING tweets. Print vocabulary size, vector shape and training time for each. |
| **5.4** | **Explore the vectors** | For both models, print the 5 most similar words (wv.most\_similar) for at least 6 query words such as delayed, flight, thanks, rude, luggage, great. Show the results in one table. Compute the cosine similarity of 3 word pairs you choose (for example delayed-late, good-great, flight-banana). Markdown: are the neighbours sensible? State honestly that this corpus is small (a few hundred thousand tokens), so vectors are noisier than ones trained on huge corpora. |
| **5.5** | **Visualise embeddings** | Take the 60 most frequent words, reduce their Skip-gram vectors to 2-D with PCA (sklearn) and plot them with word labels. Describe any clusters (for example airline names, complaint words, thank-you words). |
| **5.6** | **From word vectors to document vectors** | Write doc\_vector(tokens, model) that averages the vectors of the tokens present in the model vocabulary and returns zeros when none is present. Build X\_train\_w2v and X\_test\_w2v for the better of the two models (justify your choice using 5.4). Print shapes — these dense features are used in Task 6\. Markdown: what information is lost when you average word vectors? |

## **Task 6: Text Classification Pipeline & Approach Comparison**

| \# | Action | Details / Configuration |
| :---: | :---- | :---- |
| **6.1** | **Text classification and the pipeline — Markdown** | Explain what text classification is (assigning one label to a whole document) and describe the classification pipeline stage by stage using your own project: raw text → cleaning → features → classifier → prediction → evaluation. Explain why wrapping vectoriser and classifier in a scikit-learn Pipeline prevents data leakage and makes deployment easy. |
| **6.2** | **Build the baseline pipeline** | Pipeline(\[('tfidf', TfidfVectorizer(ngram\_range=(1,2), min\_df=2)), ('clf', LogisticRegression(max\_iter=1000, class\_weight='balanced'))\]). Fit on the training clean\_text and evaluate on the test set: accuracy, macro-F1, classification\_report and confusion matrix heatmap. Markdown: why class\_weight='balanced' for this dataset? |
| **6.3** | **Compare feature approaches** | Evaluate at least these 5 combinations on the same split: (a) BoW \+ Multinomial Naive Bayes, (b) BoW \+ Logistic Regression, (c) TF-IDF unigrams \+ Logistic Regression, (d) TF-IDF unigrams+bigrams \+ Logistic Regression, (e) Word2Vec averaged vectors \+ Logistic Regression. You may add a Linear SVM if time permits. Present a results table: Features \| Classifier \| Accuracy \| Macro-F1 \| Precision (negative) \| Recall (positive) \| Training time. Highlight the best macro-F1. Do not tune on the test set. |
| **6.4** | **Compare all three NLP approaches** | Add the heuristic (Task 3.2) and API-based (Task 3.3) results to the same table so the full comparison is in one place: Heuristic \| API-based \| BoW \| TF-IDF \| N-gram \| Word2Vec. Plot a bar chart of macro-F1 for all of them. Markdown: rank the approaches, explain the ranking and say which one you would deploy and why. |
| **6.5** | **Cross-validation of the best pipeline** | Run 5-fold stratified cross-validation (cross\_val\_score with scoring='f1\_macro') on the TRAINING data only for the best pipeline. Report mean and standard deviation and compare with the test macro-F1. Markdown: what does a large gap between the two suggest? |
| **6.6** | **Error analysis** | Print 8 misclassified test tweets (original text, true label, predicted label, probability). Group the errors into patterns (for example neutral confused with negative, sarcasm, very short tweets, mixed sentiment). List two concrete ideas to improve the model that stay inside the topics of this practical (for example adding trigrams, adjusting min\_df, adding POS-filtered features). |
| **6.7** | **Save the final pipeline** | Save the best end-to-end pipeline (cleaning is done separately, vectoriser \+ classifier inside the Pipeline) with joblib.dump(pipeline, 'sentiment\_model.joblib'). Reload it in a fresh cell and predict 3 new sentences you write. Note the scikit-learn version used (print sklearn.\_\_version\_\_) — the same version must be pinned in requirements.txt for deployment. |

## **Task 7: POS Tagging**

| \# | Action | Details / Configuration |
| :---: | :---- | :---- |
| **7.1** | **What is POS tagging — Markdown** | Explain what part-of-speech tagging is, show the common tags (noun, verb, adjective, adverb, pronoun, preposition) with the Penn Treebank codes you will see (NN, VB, JJ, RB, PRP, IN), and why it is useful (information extraction, grammar checking, better features, disambiguation). |
| **7.2** | **How POS tagging works — Markdown** | Explain the idea in simple steps: (1) a rule-based tagger uses dictionaries and hand-written rules; (2) a statistical tagger learns from a tagged corpus the probability of a tag given the word and its neighbouring tags (for example Hidden Markov Models, averaged perceptron); (3) ambiguity is solved with context — show the word 'park' or 'book' tagged differently in two sentences you write. State which tagger NLTK's pos\_tag uses (a trained averaged-perceptron model) and note that it was trained on news-style text. |
| **7.3** | **Tag sentences** | Tag 5 tweets (use the cleaned but NOT stop-word-filtered tokens, because the tagger needs full sentences) plus your 2 ambiguity sentences with nltk.pos\_tag. Show the (word, tag) pairs in a table. Mark at least 2 tags that look wrong and explain why tweets are harder than news (informal language, missing punctuation). |
| **7.4** | **POS distribution by sentiment** | Tag a sample of 2,000 training tweets. Count the proportion of adjectives (JJ\*), adverbs (RB\*), verbs (VB\*) and nouns (NN\*) for each sentiment class and plot a grouped bar chart. Print the 10 most frequent adjectives for the negative and the positive class. Markdown: what do you observe? |
| **7.5** | **POS-filtered features** | Build a version of the text that keeps only adjectives, adverbs and verbs (and negation words), then repeat the TF-IDF \+ Logistic Regression pipeline from Task 6.2 on it. Compare macro-F1 with the full-text pipeline in the results table. Markdown: did POS filtering help, hurt or make no difference, and why? (Report honestly — either result is fine.) |

## **Task 8: Build the NLP Project and Deploy on Streamlit**

| \# | Action | Details / Configuration |
| :---: | :---- | :---- |
| **8.1** | **Plan the app — Markdown** | Sketch the app layout in Markdown or on paper: title, sidebar (about the project and dataset), main area with a text box, example tweets, an approach selector (Heuristic / VADER / ML model), a Predict button and a results panel. State what the user sees after pressing Predict. |
| **8.2** | **Project structure** | Create a clean folder: app.py, sentiment\_model.joblib, nlp\_utils.py (contains clean\_text, heuristic lexicon and heuristic\_sentiment, so the notebook and the app use the SAME code), requirements.txt, README.md, /screenshots. Do not put the raw dataset in the repository unless it is small enough to be allowed; link to the Kaggle page instead. |
| **8.3** | **Write app.py** | Use Streamlit: st.set\_page\_config(page\_title='Airline Tweet Sentiment Analyzer'); a st.text\_area for input; 3 example buttons that fill the box; st.radio or st.selectbox to choose the approach; a Predict button. Load the model once with @st.cache\_resource. Display: the cleaned text, the predicted label with a coloured message (st.success / st.warning / st.error), and for the ML model a bar chart of class probabilities (st.bar\_chart). Add a collapsible section (st.expander) that shows the POS tags of the tweet using NLTK. |
| **8.4** | **Robustness** | Handle: empty input (show a warning, do not crash), very long input (truncate to 500 characters with a message), input that becomes empty after cleaning, missing NLTK data (download it at start-up inside try/except with quiet=True). Test at least 6 inputs including an empty string, only emojis, an all-caps angry tweet, a negation and a URL-only tweet. |
| **8.5** | **Run locally** | Run streamlit run app.py. Take screenshots of: the start screen, a positive prediction, a negative prediction, the probability chart and the POS expander. Save them in /screenshots. |
| **8.6** | **requirements.txt** | List only the libraries the app needs (streamlit, scikit-learn, nltk, pandas, numpy, joblib) with the versions you used for training (pip freeze, then keep only these). Mismatched scikit-learn versions can break loading of a saved model — state in the README which version was used. |
| **8.7** | **Deploy on Streamlit Community Cloud** | Push the project to a PUBLIC GitHub repository. On share.streamlit.io sign in with GitHub, choose New app, select the repository, branch and app.py, and deploy. Wait for the build to finish, open the public URL and test 3 predictions on the live app. If the build fails, read the log and fix requirements.txt or missing NLTK data. Put the live URL at the TOP of your README and in your video. |
| **8.8** | **Reflection — Markdown** | In the notebook add a final section 'What I learned' covering: (a) which pipeline stage had the biggest effect on accuracy, (b) which approach you deployed and why, (c) one weakness of your app that a user could notice, (d) one improvement that would need topics beyond this practical (for example a Transformer model) — name it only, do not implement it. |

# **§ 3 · Transparent Marking Scheme (10 Marks)**

Total Marks: 10 — distributed across 3 components as follows:

| Component | Marks | Weight | Deliverable |
| :---- | :---: | :---: | :---- |
| A. Technical Completion (Notebook \+ Streamlit App) | 5 Marks | 50% | NLP\_PR1.ipynb (Tasks 1-7) clean run \+ working app.py deployed on Streamlit Cloud |
| B. Recorded Video Explanation (Face \+ Screen) | 3 Marks | 30% | 5–10 min MP4/MOV: face \+ screen, verbal explanations and live app demo |
| C. GitHub Repository \+ README.md | 2 Marks | 20% | Public repo with notebook, app, model, requirements, screenshots, README with live URL and video link |
| **TOTAL** | **10 Marks** | **100%** |  |

### **Component A: Technical Completion (5 Marks)**

| Criterion | Marks | Excellent (Full) | Good (75%) | Average (50%) | Poor (25%) | Zero |
| :---- | :---: | :---- | :---- | :---- | :---- | :---- |
| **A1** | **0.5** | NLP, applications, tasks, approaches and pipeline explained and mapped to the project; dataset loaded and de-duplicated; 3 EDA plots with imbalance discussion; 5 challenge examples taken from real tweets with explanations; clean\_text() built from tested RegEx patterns with before/after examples; negation words kept in stop-word handling with justification; vocabulary statistics | Fundamentals, EDA and cleaning done; challenges table or RegEx tests thin | Cleaning function and basic EDA only; little Markdown | Text loaded and lower-cased only | Not done |
| **A2** | **1.0** | Heuristic lexicon approach with negation handling and API-based approach (VADER or TextBlob) both evaluated on the same test set; BoW and TF-IDF built by hand AND with sklearn and matched; TF-IDF formula difference explained; unigram / bigram / trigram comparison with top bigrams per class; feature-size experiment | Both approaches evaluated; BoW / TF-IDF / N-grams done; one manual verification or experiment missing | One approach evaluated; vectorisers used without manual verification | Only library calls with no explanation | None |
| **A3** | **0.5** | CBoW and Skip-gram both trained with stated hyperparameters; similar-word table for 6 words for both models; cosine similarity of 3 pairs; PCA plot of 60 words; document-vector function and features built; small-corpus limitation stated honestly | Both models trained and explored; PCA plot or doc vectors missing | One model trained; little exploration | Word2Vec imported but not trained properly | None |
| **A4** | **1.0** | Pipeline built with vectoriser fitted on training data only; 5 or more feature/classifier combinations compared in one table with macro-F1; all 3 NLP approaches in one chart; 5-fold CV; 8 errors analysed with patterns; model saved and reloaded with sklearn version noted | Pipeline and 4+ combinations compared; CV or error analysis missing | Single pipeline evaluated; no comparison | Model trained; evaluation incomplete or leakage present | None |
| **A5** | **0.5** | POS tagging explained (how it works, ambiguity example); 5 tweets tagged with errors discussed; POS distribution by sentiment chart; POS-filtered features compared honestly with the full-text pipeline | Tagging and distribution chart done; POS-filtered comparison missing | Tagged sentences only | pos\_tag called once without analysis | None |
| **A6** | **1.5** | app.py runs locally and is DEPLOYED with a working public Streamlit URL; approach selector, cached model loading, coloured result, probability chart and POS expander; shared nlp\_utils.py used by notebook and app; edge cases handled (empty, long, emoji-only, URL-only); requirements.txt pins versions; 5 screenshots; reflection written | App deployed and works; one feature (POS expander, approach selector or edge-case handling) missing | App works locally but not deployed, or deployed with major missing features | Streamlit app crashes on common input | No app |

**Subtotal A:** 0.5 \+ 1.0 \+ 0.5 \+ 1.0 \+ 0.5 \+ 1.5 \= 5.0 Marks

### **Component B: Recorded Video — Face \+ Screen (3 Marks)**

Record a video showing your face (webcam picture-in-picture) and your screen. Explain concepts verbally — do not just run cells silently.

| Criterion | Marks | Excellent (Full) | Good (75%) | Average (50%) | Poor (25%) | Zero |
| :---- | :---: | :---- | :---- | :---- | :---- | :---- |
| **B1** | **1.0** | Clear audio and video; face visible via PiP throughout; notebook outputs, tables and the live app clearly visible; all 8 tasks shown in order | Clear audio; face mostly visible; most tasks shown | Audio unclear; face partially visible | Very poor quality, hard to follow | No video |
| **B2** | **1.5** | Verbally explains: (1) the NLP pipeline stages and why each exists; (2) key RegEx patterns used and why negations are kept; (3) heuristic vs API-based vs ML approach — with your measured results; (4) BoW vs TF-IDF and WHY TF-IDF down-weights common words; (5) what N-grams add and what they cost; (6) CBoW vs Skip-gram and what a word vector is; (7) how a POS tagger decides a tag using context; (8) why the vectoriser is fitted on training data only | Explains 6–7 concepts with reasoning | Demonstrates steps without explaining | Reads from cells; no original explanation | No verbal explanation |
| **B3** | **0.5** | 5–10 min; shows the results comparison table and a LIVE test of the DEPLOYED Streamlit URL with at least 3 new inputs including a negation or sarcasm example | 4–5 min; app demonstrated locally only | 2–4 min; app not shown | Under 2 min or very incomplete | Not submitted |

**Subtotal B:** 1.0 \+ 1.5 \+ 0.5 \= 3.0 Marks

### **Video Requirements**

| Requirement | Detail |
| :---- | :---- |
| **Format** | MP4 or MOV, maximum 500 MB |
| **Face visibility** | Webcam picture-in-picture overlay visible throughout the full recording |
| **Screen content** | Notebook (results table, vectoriser and Word2Vec outputs, POS chart) and the live deployed Streamlit app |
| **Duration** | 5 to 10 minutes |
| **Naming convention** | NLP\_PR1\_YourName\_GRID.mp4 |
| **Upload location** | Google Drive (Anyone with link can view) or YouTube (Unlisted) |
| **Link placement** | Paste the video URL in your GitHub README.md under the Video section |

### **Component C: GitHub Repository \+ README.md (2 Marks)**

Create a public GitHub repository specifically for this project. It must be public so that Streamlit Community Cloud can deploy from it.

| Criterion | Marks | Excellent (Full) | Good (75%) | Average (50%) | Poor (25%) | Zero |
| :---- | :---: | :---- | :---- | :---- | :---- | :---- |
| **C1** | **0.5** | Repo contains: NLP\_PR1.ipynb \+ NLP\_PR1.html \+ app.py \+ nlp\_utils.py \+ sentiment\_model.joblib \+ requirements.txt \+ /screenshots (5+ app and analysis screenshots) — clearly named and organised | Key files present; a few screenshots or files missing | Notebook and app only; no screenshots | Repo exists but incomplete or broken | No repo |
| **C2** | **1.0** | README: LIVE STREAMLIT URL at the top \+ project title \+ Kaggle dataset link \+ pipeline summary \+ results comparison table (heuristic / API / BoW / TF-IDF / N-gram / Word2Vec) \+ short explanation of each topic used \+ how to run locally \+ screenshots with captions \+ video link \+ tools and versions | Title \+ dataset \+ live URL \+ partial explanation | Title and dataset only; no live URL or results | Blank README or single line | No README |
| **C3** | **0.5** | 3+ meaningful commits, e.g. 'Add RegEx cleaning pipeline and EDA'; 'Add BoW, TF-IDF, N-gram and Word2Vec experiments with comparison table'; 'Add Streamlit app, requirements and deployment' | 2–3 adequate commits | 1 bulk commit with all files | Unclear or auto-generated messages | No commits |

**Subtotal C:** 0.5 \+ 1.0 \+ 0.5 \= 2.0 Marks

# **§ 4 · Submission Checklist**

Tick every item below before submitting. All items are required for full marks.

* Tweets.csv downloaded from the Kaggle URL in § 1; libraries installed; NLTK resources downloaded; seeds set  
* Markdown: what is NLP, why it is needed, 5 applications (2 with Indian use cases)  
* Table of common NLP tasks and table of the three approach families  
* NLP pipeline diagram or stage list mapped to the airline-tweet project  
* Dataset loaded; shape, nulls and duplicates reported; duplicates dropped  
* EDA plots: class counts, sentiment by airline, tweet-length histogram; imbalance discussion  
* 5 real tweets demonstrating NLP challenges (negation, sarcasm, slang, emoji, hard-to-label) with explanations  
* Cleaning rules listed with reasons; RegEx patterns tested on small examples with a pattern table  
* clean\_text() applied; 5 raw vs cleaned tweets shown; empty-after-cleaning tweets handled  
* Tokenisation and stop-word removal with negation words kept; 'not happy with the delay' example  
* Vocabulary statistics and top-15 words per class plotted  
* Markdown: heuristic vs API-based vs ML approaches with advantages and disadvantages  
* Heuristic lexicon (30-40 words per polarity) with negation handling built and tested  
* API-based sentiment (VADER or TextBlob) applied; cloud APIs described in Markdown only  
* Stratified 80/20 split done before any vectoriser or Word2Vec fitting  
* Heuristic and API-based approaches evaluated on the same test set with accuracy, macro-F1 and confusion matrices  
* Four failure cases (2 per approach) explained  
* BoW and TF-IDF comparison table; BoW built manually and with CountVectorizer and matched  
* TF-IDF computed manually with ln(N/df)+1 and matched with TfidfVectorizer(smooth\_idf=False, norm=None); default-version differences explained  
* BoW / TF-IDF fitted on training data only; shapes, vocabulary size and sparsity reported; min\_df and max\_features effect shown  
* N-gram ranges (1,1), (1,2), (1,3) compared; top bigrams for negative and positive classes; cost of larger n explained  
* Feature-size experiment chart (ngram\_range and max\_features)  
* Markdown: word embeddings idea and CBoW vs Skip-gram table with the 'flight was delayed' window example  
* CBoW and Skip-gram trained with stated hyperparameters (seed=42, workers=1); vocabulary and training time printed  
* Similar-word table for 6 words for both models; 3 cosine similarities; small-corpus limitation stated  
* PCA plot of 60 frequent words with labels and cluster description  
* doc\_vector() function and Word2Vec features built for train and test  
* Markdown: text classification and classification pipeline explained for this project  
* Baseline TF-IDF (1,2) \+ Logistic Regression pipeline with class\_weight='balanced'; report and confusion matrix  
* Results table with 5+ feature/classifier combinations, macro-F1 best highlighted  
* Combined results of heuristic, API-based, BoW, TF-IDF, N-gram and Word2Vec in one table and one bar chart; deployment decision justified  
* 5-fold stratified cross-validation on training data; mean and standard deviation compared with test macro-F1  
* 8 misclassified tweets analysed with patterns and two improvement ideas  
* Final pipeline saved with joblib, reloaded and tested on 3 new sentences; scikit-learn version noted  
* Markdown: what POS tagging is, tag examples; how POS tagging works (rule-based, statistical, context, ambiguity example)  
* 5 tweets plus 2 ambiguity sentences tagged; wrongly tagged examples explained  
* POS distribution (JJ, RB, VB, NN) by sentiment chart; top adjectives per class  
* POS-filtered features compared honestly with the full-text pipeline  
* Notebook has an opening Markdown cell per task; Restart & Run All with zero errors; exported to HTML  
* App planned (layout sketch); folder with app.py, nlp\_utils.py, sentiment\_model.joblib, requirements.txt, README.md, /screenshots  
* app.py: text area, 3 example buttons, approach selector, Predict button, cached model loading  
* App shows cleaned text, coloured prediction, probability bar chart and POS expander  
* App handles empty input, very long input, emoji-only and URL-only input; NLTK data downloaded safely at start-up  
* App tested locally with 6 inputs; 5 screenshots saved  
* requirements.txt contains only needed libraries with pinned versions including scikit-learn  
* Public GitHub repository created and app deployed on Streamlit Community Cloud; 3 predictions tested on the live URL  
* Live Streamlit URL placed at the top of README.md  
* Reflection section 'What I learned' written in the notebook  
* Video: face (PiP) \+ screen, 5–10 min, MP4/MOV, named NLP\_PR1\_YourName\_GRID.mp4  
* Video explains the 8 core concepts and tests the DEPLOYED app live with at least 3 new inputs  
* GitHub: public repo with notebook, HTML export, app.py, nlp\_utils.py, model file, requirements.txt, /screenshots  
* README.md: live URL, Kaggle link, pipeline summary, results table, topic explanations, how to run, screenshots with captions, video link, tools and versions  
* 3+ meaningful Git commits with descriptive messages  
* Video link pasted in README.md under the Video section

*Red & White Skill Education · Since 2008 · "Shaping Skills for Scaling Higher...\!\!\!"*

© 2026 Red & White Skill Education. All Rights Reserved.