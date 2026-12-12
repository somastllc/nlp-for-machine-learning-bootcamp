# Assignment 5 - Word Embeddings:

import os
import sys

if os.environ.get("PYTHONHASHSEED") != "7":
    os.environ["PYTHONHASHSEED"] = "7"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import re

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

DATA_PATH = "dataset/clean_sms_spam.csv"
RANDOM_STATE = 7
W2V_SETTINGS = dict(vector_size=50, window=3, min_count=2, epochs=20, workers=1, seed=RANDOM_STATE)

pd.set_option("display.width", 140)
np.set_printoptions(precision=3, suppress=True)


def heading(number, title):
    print(f"\n=== {number}) {title} ===")


def short(text, n=110):
    return text if len(text) <= n else text[: n - 3] + "..."


# 1) Explore and split
df = pd.read_csv(DATA_PATH)
train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
)

heading(1, "EXPLORE AND SPLIT")
print("Cleaned messages:", len(df))
print("Label counts:", df["label"].value_counts().to_dict())
print(f"{'Set':<10}{'Size':>7}{'Spam':>7}{'Spam share':>13}")
for name, labels in (("All", df["label"]), ("Train", train_labels), ("Test", test_labels)):
    spam = int((labels == "spam").sum())
    print(f"{name:<10}{len(labels):>7}{spam:>7}{spam / len(labels):>13.2%}")


# 2) Tokenize

def tokenize(message):
    tokens = word_tokenize(message.lower())
    return [token for token in tokens if re.search(r"\w", token)]


train_tokens = [tokenize(message) for message in train_text]
test_tokens = [tokenize(message) for message in test_text]

heading(2, "TOKENIZE")
example = train_text.iloc[train_labels.eq("spam").to_numpy().argmax()]
print("Original message:      ", example)
print("word_tokenize only:    ", word_tokenize(example))
print("After my preprocessing:", tokenize(example))
print("Training tokens:", sum(len(t) for t in train_tokens), "| test tokens:", sum(len(t) for t in test_tokens))

# 3) Train CBOW and skip-gram on the same training tokens only sg changes

cbow = Word2Vec(train_tokens, sg=0, **W2V_SETTINGS)
skipgram = Word2Vec(train_tokens, sg=1, **W2V_SETTINGS)
models = {"CBOW": cbow.wv, "Skip-gram": skipgram.wv}

heading(3, "TRAIN CBOW AND SKIP-GRAM")
print("Settings:", W2V_SETTINGS)
CHOSEN_WORD = "free"
for name, wv in models.items():
    print(f"{name:<10} vocabulary size: {len(wv)} | first five coordinates of '{CHOSEN_WORD}': {wv[CHOSEN_WORD][:5]}")

# 4) Inspect the embeddings

heading(4, "INSPECT THE EMBEDDINGS")
NEIGHBOR_WORD = "free"
for name, wv in models.items():
    neighbors = [(w, round(float(s), 3)) for w, s in wv.most_similar(NEIGHBOR_WORD, topn=5)]
    print(f"{name:<10} nearest to '{NEIGHBOR_WORD}': {neighbors}")

PAIRS = [("call", "phone"), ("free", "love")]
print("\nCosine similarities:")
for first, second in PAIRS:
    values = " | ".join(f"{name}: {wv.similarity(first, second):.4f}" for name, wv in models.items())
    print(f"  {first} vs {second}: {values}")

first, second = PAIRS[0]
a, b = cbow.wv[first].astype(np.float64), cbow.wv[second].astype(np.float64)
dot = float(np.dot(a, b))
norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
manual = dot / (norm_a * norm_b)
print(f"\nManual cosine for '{first}' vs '{second}' (CBOW):")
print(f"  dot product a.b = {dot:.4f}")
print(f"  |a| = {norm_a:.4f}, |b| = {norm_b:.4f}")
print(f"  cosine = {dot:.4f} / ({norm_a:.4f} * {norm_b:.4f}) = {manual:.4f}")
print(f"  gensim similarity = {cbow.wv.similarity(first, second):.4f} | match: {np.isclose(manual, cbow.wv.similarity(first, second), atol=1e-5)}")

# 5) Build message vectors by averaging the known CBOW word vectors.

def average_vector(tokens, word_vectors):
    known = [word_vectors[token] for token in tokens if token in word_vectors]
    if known:
        return np.mean(known, axis=0)
    return np.zeros(word_vectors.vector_size, dtype=np.float32)


train_vectors = np.vstack([average_vector(t, cbow.wv) for t in train_tokens])
test_vectors = np.vstack([average_vector(t, cbow.wv) for t in test_tokens])
zero_test = [i for i, t in enumerate(test_tokens) if not any(token in cbow.wv for token in t)]

heading(5, "BUILD MESSAGE VECTORS (mean CBOW)")
print("Training matrix shape:", train_vectors.shape)
print("Test matrix shape:    ", test_vectors.shape)
print("Test messages that need a zero vector (no known tokens):", len(zero_test))
for i in zero_test:
    print(f"  [{test_labels.iloc[i]}] {test_text.iloc[i]!r}")


# 6) Train three models on the same messages

tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_train = tfidf.fit_transform(train_text)
tfidf_test = tfidf.transform(test_text)

classifiers = {
    "1. Mean CBOW + Random Forest": (
        RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE),
        train_vectors, test_vectors),
    "2. Mean CBOW + Logistic Regression": (
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        train_vectors, test_vectors),
    "3. TF-IDF + Logistic Regression": (
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        tfidf_train, tfidf_test),
}

heading(6, "TRAIN THREE MODELS")
print("TF-IDF features (fitted on training text):", tfidf_train.shape[1])
predictions = {}
for name, (model, X_train, X_test) in classifiers.items():
    model.fit(X_train, train_labels)
    predictions[name] = model.predict(X_test)
    print(f"Trained {name} on {X_train.shape[0]} messages x {X_train.shape[1]} features")

# 7) Evaluate and compare spam = positive class

heading(7, "EVALUATE AND COMPARE")
rows = {}
matrices = {}
for name, pred in predictions.items():
    matrix = confusion_matrix(test_labels, pred, labels=["spam", "ham"])
    matrices[name] = matrix
    rows[name] = {
        "Accuracy": accuracy_score(test_labels, pred),
        "Spam precision": precision_score(test_labels, pred, pos_label="spam", zero_division=0),
        "Spam recall": recall_score(test_labels, pred, pos_label="spam", zero_division=0),
        "Spam F1": f1_score(test_labels, pred, pos_label="spam", zero_division=0),
        "False alarms": int(matrix[1, 0]),
    }
table = pd.DataFrame.from_dict(rows, orient="index")
print(table.round(4).to_string())

for name in ("2. Mean CBOW + Logistic Regression", "3. TF-IDF + Logistic Regression"):
    m = matrices[name]
    print(f"\nConfusion matrix - {name}")
    print(pd.DataFrame(m, index=["Actual: spam", "Actual: ham"], columns=["Pred: spam", "Pred: ham"]).to_string())
    print(f"TP={m[0, 0]}  FN={m[0, 1]}  FP={m[1, 0]}  TN={m[1, 1]}")

m2, m3 = matrices["2. Mean CBOW + Logistic Regression"], matrices["3. TF-IDF + Logistic Regression"]
print(f"\nSame Logistic Regression, CBOW -> TF-IDF: spam caught {m2[0, 0]} -> {m3[0, 0]}, "
      f"false alarms {m2[1, 0]} -> {m3[1, 0]}")

# 8) Analyze mistakes of model 1

heading(8, "ANALYZE MISTAKES (model 1)")
model1 = classifiers["1. Mean CBOW + Random Forest"][0]
spam_column = list(model1.classes_).index("spam")
p_spam = model1.predict_proba(test_vectors)[:, spam_column]
results = pd.DataFrame({"text": test_text.values, "true": test_labels.values,
                        "pred": predictions["1. Mean CBOW + Random Forest"], "p_spam": p_spam})
missed = results[(results.true == "spam") & (results.pred == "ham")].sort_values("p_spam")
alarms = results[(results.true == "ham") & (results.pred == "spam")].sort_values("p_spam", ascending=False)
print(f"Missed spam: {len(missed)} in total, showing up to 5")
for _, r in missed.head(5).iterrows():
    print(f"  p(spam)={r.p_spam:.3f} | {short(r.text)}")
print(f"False alarms: {len(alarms)} in total, showing up to 5")
for _, r in alarms.head(5).iterrows():
    print(f"  p(spam)={r.p_spam:.3f} | {short(r.text)}")
zero_alarms = [i for i in zero_test if results.pred.iloc[i] == "spam"]
print(f"False alarms that are zero-vector messages: {len(zero_alarms)} of {len(alarms)} "
      f"(the all-zero vector gets p(spam)={p_spam[zero_test[0]]:.3f})" if zero_test else "No zero-vector messages")

# 9) Inspect the effect of averaging: same words, different order

heading(9, "EFFECT OF AVERAGING")
order_a = "call me now not later"
order_b = "call me later not now"
vec_a = average_vector(tokenize(order_a), cbow.wv)
vec_b = average_vector(tokenize(order_b), cbow.wv)
for text, tokens, vec in ((order_a, tokenize(order_a), vec_a), (order_b, tokenize(order_b), vec_b)):
    print(f"{text!r} tokens={tokens}")
    print(f"  known tokens: {[t for t in tokens if t in cbow.wv]}")
    print(f"  mean vector:\n{vec}")
print("np.allclose(vector A, vector B):", np.allclose(vec_a, vec_b))

# 10) Predict new messages with model 1

heading(10, "PREDICT NEW MESSAGES (model 1)")
new_messages = [
    ("spam", "Congratulations! You have won a free holiday. Call 09061234567 now to claim your prize"),
    ("spam", "URGENT: your account has been suspended. Verify your details at the link to avoid charges"),
    ("spam", "Txt WIN to 80082 for a chance to get 500 pounds cash this week"),
    ("ham", "Hey, are we still meeting for lunch tomorrow? I'll be a bit late"),
    ("ham", "Can you call me when you get home? Mum wants to talk about the weekend"),
]
new_vectors = np.vstack([average_vector(tokenize(m), cbow.wv) for _, m in new_messages])
new_pred = model1.predict(new_vectors)
new_p = model1.predict_proba(new_vectors)[:, spam_column]
print(f"{'Expected':<9}{'Predicted':<10}{'p(spam)':>8}  Unknown tokens | Message")
for (expected, message), pred, p in zip(new_messages, new_pred, new_p):
    unknown = [t for t in tokenize(message) if t not in cbow.wv]
    flag = "" if pred == expected else "  <-- WRONG"
    print(f"{expected:<9}{pred:<10}{p:>8.3f}  {unknown} | {message}{flag}")
