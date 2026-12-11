import re

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

DATA_PATH = "dataset/clean_sms_spam.csv"
RANDOM_STATE = 7

# --------------------------------
# 1) Explore and split
# --------------------------------
df = pd.read_csv(DATA_PATH)
label_counts = df["label"].value_counts()

train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["label"],
)

print("\n=== 1) EXPLORE AND SPLIT ===")
print("Total cleaned messages:", len(df))
print(f"Overall label counts -> ham: {label_counts['ham']} | spam: {label_counts['spam']}")
print(
    f"Training set: {len(train_text)} messages | "
    f"spam: {(train_labels == 'spam').sum()} ({(train_labels == 'spam').mean():.2%})"
)
print(
    f"Test set:     {len(test_text)} messages | "
    f"spam: {(test_labels == 'spam').sum()} ({(test_labels == 'spam').mean():.2%})"
)

# --------------------------------
# 2) Tokenize
# --------------------------------
def tokenize(message):
    tokens = word_tokenize(str(message).lower())
    return [token for token in tokens if re.match(r"\w", token)]


train_tokens = [tokenize(msg) for msg in train_text]
test_tokens = [tokenize(msg) for msg in test_text]

sample_msg = train_text.iloc[0]
print("\n=== 2) TOKENIZE ===")
print("Raw message:      ", sample_msg)
print("Tokenized output: ", tokenize(sample_msg))

# --------------------------------
# 3) Train CBOW and skip-gram
# --------------------------------
cbow_model = Word2Vec(
    sentences=train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,
    epochs=20,
    workers=1,
    seed=RANDOM_STATE,
)

sg_model = Word2Vec(
    sentences=train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=1,
    epochs=20,
    workers=1,
    seed=RANDOM_STATE,
)

cbow_wv = cbow_model.wv
sg_wv = sg_model.wv

chosen_word = "claim" if "claim" in cbow_wv and "claim" in sg_wv else cbow_wv.index_to_key[0]

print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")
print("CBOW vocabulary size:     ", len(cbow_wv))
print("Skip-gram vocabulary size:", len(sg_wv))
print(f"CBOW first 5 coordinates for '{chosen_word}':     ", cbow_wv[chosen_word][:5].round(4))
print(f"Skip-gram first 5 coordinates for '{chosen_word}':", sg_wv[chosen_word][:5].round(4))

# --------------------------------
# 4) Inspect the embeddings
# --------------------------------
print("\n=== 4) INSPECT THE EMBEDDINGS ===")
print(f"Top 5 neighbors for '{chosen_word}' (CBOW):")
for word, sim in cbow_wv.most_similar(chosen_word, topn=5):
    print(f"  {word}: {sim:.4f}")

print(f"Top 5 neighbors for '{chosen_word}' (Skip-gram):")
for word, sim in sg_wv.most_similar(chosen_word, topn=5):
    print(f"  {word}: {sim:.4f}")

pairs = [("free", "prize"), ("call", "text")]
for w1, w2 in pairs:
    if w1 in cbow_wv and w2 in cbow_wv:
        print(
            f"Cosine similarity ({w1}, {w2}) -> "
            f"CBOW: {cbow_wv.similarity(w1, w2):.4f} | "
            f"Skip-gram: {sg_wv.similarity(w1, w2):.4f}"
        )

# Manual dot-product verification on the first pair
w1, w2 = pairs[0]
vec_a = cbow_wv[w1]
vec_b = cbow_wv[w2]
dot_prod = float(np.dot(vec_a, vec_b))
norm_a = float(np.linalg.norm(vec_a))
norm_b = float(np.linalg.norm(vec_b))
manual_cos = dot_prod / (norm_a * norm_b)

print(f"\nManual cosine check for '{w1}' and '{w2}' (CBOW):")
print(f"  Dot product:      {dot_prod:.6f}")
print(f"  Length('{w1}'):   {norm_a:.6f}")
print(f"  Length('{w2}'):   {norm_b:.6f}")
print(f"  Manual cosine:    {manual_cos:.6f}")
print(f"  Gensim cosine:    {float(cbow_wv.similarity(w1, w2)):.6f}")

# --------------------------------
# 5) Build message vectors
# --------------------------------
def average_vector(tokens, word_vectors):
    known = [word_vectors[t] for t in tokens if t in word_vectors]
    if known:
        return np.mean(known, axis=0)
    return np.zeros(word_vectors.vector_size, dtype=np.float32)


X_train_cbow = np.vstack([average_vector(tokens, cbow_wv) for tokens in train_tokens])
X_test_cbow = np.vstack([average_vector(tokens, cbow_wv) for tokens in test_tokens])

zero_test_count = sum(not any(t in cbow_wv for t in tokens) for tokens in test_tokens)

print("\n=== 5) BUILD MESSAGE VECTORS ===")
print("Training matrix shape:", X_train_cbow.shape)
print("Test matrix shape:    ", X_test_cbow.shape)
print("Test messages needing a zero vector (all tokens unknown):", zero_test_count)

# --------------------------------
# 6) Train three models
# --------------------------------
model_1 = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)
model_1.fit(X_train_cbow, train_labels)

model_2 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)
model_2.fit(X_train_cbow, train_labels)

tfidf = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(train_text)
X_test_tfidf = tfidf.transform(test_text)

model_3 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)
model_3.fit(X_train_tfidf, train_labels)

print("\n=== 6) TRAIN THREE MODELS ===")
print("Trained Model 1: Mean CBOW + Random Forest (200 trees)")
print("Trained Model 2: Mean CBOW + Logistic Regression")
print("Trained Model 3: TF-IDF (1-2 ngrams) + Logistic Regression")

# --------------------------------
# 7) Evaluate and compare
# --------------------------------
def evaluate_model(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=["spam", "ham"])
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Spam Precision": precision_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "Spam Recall": recall_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "Spam F1": f1_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "False Alarms": int(cm[1, 0]),
    }, cm


pred_1 = model_1.predict(X_test_cbow)
pred_2 = model_2.predict(X_test_cbow)
pred_3 = model_3.predict(X_test_tfidf)

scores_1, cm_1 = evaluate_model(test_labels, pred_1)
scores_2, cm_2 = evaluate_model(test_labels, pred_2)
scores_3, cm_3 = evaluate_model(test_labels, pred_3)

results_df = pd.DataFrame.from_dict(
    {
        "1. Mean CBOW + Random Forest": scores_1,
        "2. Mean CBOW + Logistic Regression": scores_2,
        "3. TF-IDF + Logistic Regression": scores_3,
    },
    orient="index",
)

print("\n=== 7) EVALUATE AND COMPARE ===")
print(results_df.round(3).to_string())

print("\nConfusion Matrix — Model 2 (Mean CBOW + Logistic Regression):")
print(pd.DataFrame(cm_2, index=["Actual: spam", "Actual: ham"], columns=["Pred: spam", "Pred: ham"]))

print("\nConfusion Matrix — Model 3 (TF-IDF + Logistic Regression):")
print(pd.DataFrame(cm_3, index=["Actual: spam", "Actual: ham"], columns=["Pred: spam", "Pred: ham"]))

# --------------------------------
# 8) Analyze mistakes (Model 1)
# --------------------------------
test_results = pd.DataFrame(
    {"text": test_text.values, "actual": test_labels.values, "pred": pred_1}
)

missed_spam = test_results[(test_results["actual"] == "spam") & (test_results["pred"] == "ham")]
false_alarms = test_results[(test_results["actual"] == "ham") & (test_results["pred"] == "spam")]

print("\n=== 8) ANALYZE MISTAKES (MODEL 1) ===")
print(f"Missed spam count: {len(missed_spam)} (showing up to 5):")
for i, msg in enumerate(missed_spam["text"].head(5), 1):
    print(f"  {i}. {msg}")

print(f"\nFalse alarms count: {len(false_alarms)} (showing up to 5):")
for i, msg in enumerate(false_alarms["text"].head(5), 1):
    print(f"  {i}. {msg}")

# --------------------------------
# 9) Inspect the effect of averaging
# --------------------------------
msg_order_1 = "call me now for free"
msg_order_2 = "free now call for me"

vec_order_1 = average_vector(tokenize(msg_order_1), cbow_wv)
vec_order_2 = average_vector(tokenize(msg_order_2), cbow_wv)

print("\n=== 9) INSPECT THE EFFECT OF AVERAGING ===")
print(f"Message A: '{msg_order_1}' -> first 5 dims: {vec_order_1[:5].round(4)}")
print(f"Message B: '{msg_order_2}' -> first 5 dims: {vec_order_2[:5].round(4)}")
print("Vectors identical (np.allclose):", np.allclose(vec_order_1, vec_order_2))

# --------------------------------
# 10) Predict new messages
# --------------------------------
custom_messages = [
    ("ham", "Hey, are we still grabbing coffee after class at 4?"),
    ("ham", "I left my charger on your desk, can you bring it tomorrow?"),
    ("ham", "Call me when you get home safe tonight."),
    ("spam", "URGENT! You have won a £1000 cash prize. Text WIN to 87121 now!"),
    ("spam", "Free ringtone waiting! Reply YES to claim your weekly mobile bonus."),
]

print("\n=== 10) PREDICT NEW MESSAGES ===")
for expected, msg in custom_messages:
    vec = average_vector(tokenize(msg), cbow_wv).reshape(1, -1)
    prediction = model_1.predict(vec)[0]
    print(f"[Expected: {expected:4s} | Predicted: {prediction:4s}] {msg}")