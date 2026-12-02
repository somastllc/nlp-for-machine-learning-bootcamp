"""Assignment 5 - Word Embeddings: SMS spam classification.
Run from this folder after creating dataset/clean_sms_spam.csv.
"""
import re
import numpy as np
import pandas as pd
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.model_selection import train_test_split

DATA_PATH = "dataset/clean_sms_spam.csv"
RANDOM_STATE = 7


def tokenize_message(message):
    """Lowercase, tokenize with NLTK, and discard punctuation-only tokens."""
    tokens = word_tokenize(str(message).lower(), preserve_line=True)
    return [token for token in tokens if re.match(r"\w", token)]


def mean_vectors(token_lists, model, vector_size=50):
    matrix = []
    zero_count = 0
    for tokens in token_lists:
        known = [model.wv[token] for token in tokens if token in model.wv]
        if known:
            matrix.append(np.mean(known, axis=0))
        else:
            matrix.append(np.zeros(vector_size, dtype=np.float32))
            zero_count += 1
    return np.asarray(matrix, dtype=np.float32), zero_count


def report_scores(name, y_true, predictions):
    cm = confusion_matrix(y_true, predictions, labels=["spam", "ham"])
    # With labels=[spam, ham], matrix positions are [[TP, FN], [FP, TN]].
    tp, fn, fp, tn = cm.ravel()
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Spam precision": precision_score(y_true, predictions, pos_label="spam", zero_division=0),
        "Spam recall": recall_score(y_true, predictions, pos_label="spam", zero_division=0),
        "Spam F1": f1_score(y_true, predictions, pos_label="spam", zero_division=0),
        "False alarms": int(fp),
    }


def print_confusion(name, y_true, predictions):
    cm = confusion_matrix(y_true, predictions, labels=["spam", "ham"])
    print(f"\n{name} confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(cm, index=["Actual spam", "Actual ham"],
                       columns=["Predicted spam", "Predicted ham"]))


# 1. Explore and split
print("\n=== 1) EXPLORE AND SPLIT ===")
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["text", "label"]).copy()
df["text"] = df["text"].astype(str)
df["label"] = df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
df = df[df["label"].isin(["ham", "spam"])].drop_duplicates(subset=["text"]).reset_index(drop=True)
print("Cleaned messages:", len(df))
print("Label counts:", df["label"].value_counts().to_dict())
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=RANDOM_STATE,
    stratify=df["label"])
print("Training messages:", len(X_train), "| spam share:", round((y_train == "spam").mean() * 100, 2), "%")
print("Test messages:    ", len(X_test), "| spam share:", round((y_test == "spam").mean() * 100, 2), "%")
print("Stratification preserves approximately the same class proportions in both splits.")

# 2. Tokenize
print("\n=== 2) TOKENIZE ===")
train_tokens = X_train.apply(tokenize_message).tolist()
test_tokens = X_test.apply(tokenize_message).tolist()
example = X_train.iloc[0]
print("Before:", example)
print("After: ", tokenize_message(example))
print("Rule: lowercase text, tokenize with NLTK word_tokenize, then remove punctuation-only tokens; tokens beginning with a word character are kept.")

# 3. Train CBOW and skip-gram
print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")
common = dict(vector_size=50, window=3, min_count=2, workers=1, seed=7, epochs=20)
cbow_model = Word2Vec(sentences=train_tokens, sg=0, **common)
skipgram_model = Word2Vec(sentences=train_tokens, sg=1, **common)
print("CBOW vocabulary size:", len(cbow_model.wv))
print("Skip-gram vocabulary size:", len(skipgram_model.wv))
preferred = ["call", "free", "you", "text", "win", "claim"]
chosen_word = next((w for w in preferred if w in cbow_model.wv and w in skipgram_model.wv),
                   next(iter(cbow_model.wv.index_to_key)))
print("Chosen word:", chosen_word)
print("CBOW first five coordinates:", np.round(cbow_model.wv[chosen_word][:5], 4).tolist())
print("Skip-gram first five coordinates:", np.round(skipgram_model.wv[chosen_word][:5], 4).tolist())

# 4. Inspect embeddings
print("\n=== 4) INSPECT THE EMBEDDINGS ===")
print("CBOW five nearest neighbors:", cbow_model.wv.most_similar(chosen_word, topn=5))
print("Skip-gram five nearest neighbors:", skipgram_model.wv.most_similar(chosen_word, topn=5))
pairs_candidates = [("free", "win"), ("call", "claim"), ("meeting", "tomorrow"), ("mobile", "phone")]
pairs = [(a, b) for a, b in pairs_candidates if a in cbow_model.wv and b in cbow_model.wv][:2]
if len(pairs) < 2:
    keys = cbow_model.wv.index_to_key
    for a, b in zip(keys[:4], keys[1:5]):
        if (a, b) not in pairs:
            pairs.append((a, b))
        if len(pairs) == 2:
            break
for a, b in pairs:
    c = float(cbow_model.wv.similarity(a, b))
    s = float(skipgram_model.wv.similarity(a, b))
    print(f"Cosine {a!r} vs {b!r} | CBOW: {c:.6f} | Skip-gram: {s:.6f}")
# Manual cosine calculation for first pair in CBOW.
a, b = pairs[0]
va, vb = cbow_model.wv[a], cbow_model.wv[b]
dot = float(np.dot(va, vb))
norm_a, norm_b = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
manual = dot / (norm_a * norm_b)
model_value = float(cbow_model.wv.similarity(a, b))
print(f"Manual CBOW cosine for {a!r} and {b!r}: dot={dot:.6f}, |a|={norm_a:.6f}, |b|={norm_b:.6f}")
print("Manual cosine:", round(manual, 6), "| Word2Vec cosine:", round(model_value, 6),
      "| Match:", bool(np.isclose(manual, model_value)))

# 5. Build message vectors
print("\n=== 5) BUILD MESSAGE VECTORS ===")
X_train_mean, train_zero = mean_vectors(train_tokens, cbow_model)
X_test_mean, test_zero = mean_vectors(test_tokens, cbow_model)
print("Training mean-vector matrix shape:", X_train_mean.shape)
print("Test mean-vector matrix shape:    ", X_test_mean.shape)
print("Test messages assigned zero vectors (no known tokens):", test_zero)

# 6. Train three models
print("\n=== 6) TRAIN THREE CLASSIFIERS ===")
rf_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=7)
cbow_lr_model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=7)
tfidf_lr_model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=7)
rf_model.fit(X_train_mean, y_train)
cbow_lr_model.fit(X_train_mean, y_train)
tfidf_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)
tfidf_lr_model.fit(X_train_tfidf, y_train)
print("Random Forest trained on mean CBOW vectors.")
print("Logistic Regression trained on mean CBOW vectors.")
print("Logistic Regression trained on TF-IDF features.")
print("TF-IDF vocabulary size:", len(tfidf_vectorizer.vocabulary_))

# 7. Evaluate and compare
print("\n=== 7) EVALUATE AND COMPARE ===")
pred_rf = rf_model.predict(X_test_mean)
pred_cbow_lr = cbow_lr_model.predict(X_test_mean)
pred_tfidf_lr = tfidf_lr_model.predict(X_test_tfidf)
rows = [
    report_scores("Mean CBOW + Random Forest", y_test, pred_rf),
    report_scores("Mean CBOW + Logistic Regression", y_test, pred_cbow_lr),
    report_scores("TF-IDF + Logistic Regression", y_test, pred_tfidf_lr),
]
score_table = pd.DataFrame(rows)
for col in ["Accuracy", "Spam precision", "Spam recall", "Spam F1"]:
    score_table[col] = score_table[col].map(lambda x: f"{x:.4f}")
print(score_table.to_string(index=False))
print_confusion("Model 2: Mean CBOW + Logistic Regression", y_test, pred_cbow_lr)
print_confusion("Model 3: TF-IDF + Logistic Regression", y_test, pred_tfidf_lr)

# 8. Analyze mistakes for model 1
print("\n=== 8) ANALYZE MISTAKES (MODEL 1: RANDOM FOREST) ===")
error_frame = pd.DataFrame({"text": X_test.values, "actual": y_test.values, "predicted": pred_rf})
missed = error_frame[(error_frame.actual == "spam") & (error_frame.predicted == "ham")]
false_alarms = error_frame[(error_frame.actual == "ham") & (error_frame.predicted == "spam")]
print("Missed spam:", len(missed), "| False alarms:", len(false_alarms))
print("Up to five missed spam messages:")
for msg in missed.text.head(5):
    print(" -", msg)
print("Up to five false alarms:")
for msg in false_alarms.text.head(5):
    print(" -", msg)

# 9. Inspect effect of averaging
print("\n=== 9) INSPECT THE EFFECT OF AVERAGING ===")
known = [w for w in ["free", "call", "claim", "win", "prize", "now"] if w in cbow_model.wv]
if len(known) < 2:
    known = cbow_model.wv.index_to_key[:3]
message_a = " ".join(known)
message_b = " ".join(reversed(known))
vec_a, _ = mean_vectors([tokenize_message(message_a)], cbow_model)
vec_b, _ = mean_vectors([tokenize_message(message_b)], cbow_model)
print("Message A:", message_a)
print("Message B:", message_b)
print("Mean vector A (first 10):", np.round(vec_a[0][:10], 5).tolist())
print("Mean vector B (first 10):", np.round(vec_b[0][:10], 5).tolist())
print("Vectors equal with np.allclose():", bool(np.allclose(vec_a, vec_b)))

# 10. Predict new messages
print("\n=== 10) PREDICT NEW MESSAGES (MODEL 1: RANDOM FOREST) ===")
new_messages = [
    "Congratulations! You have won a free cash prize. Call now to claim.",
    "URGENT: Your account has been selected for a reward. Click this link now.",
    "You have been chosen for a free vacation. Reply WIN to receive details.",
    "Hi, are we still meeting for lunch at 1 pm?",
    "I have reached home safely. Thank you for checking on me.",
]
for message in new_messages:
    tokens = tokenize_message(message)
    vector, zero = mean_vectors([tokens], cbow_model)
    prediction = rf_model.predict(vector)[0]
    print(f"{prediction.upper():4s} | zero-vector={bool(zero)} | {message}")
