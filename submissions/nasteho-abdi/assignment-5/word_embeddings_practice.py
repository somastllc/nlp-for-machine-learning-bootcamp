# ============================================================
# ASSIGNMENT 5 - WORD EMBEDDINGS
# PART B: PRACTICAl
# Prepared by: Nasteho Abdi Aden
# ============================================================

import os
import re
import random
import numpy as np
import pandas as pd

from gensim.models import Word2Vec

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# STEP 1: SET RANDOM SEEDS AND LOAD DATA
# ============================================================

random.seed(7)
np.random.seed(7)

DATA_PATH = "dataset/clean_sms_spam_practice.csv"

print("=" * 70)
print("WORD EMBEDDINGS PRACTICE - SMS SPAM CLASSIFICATION")
print("=" * 70)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}. "
        "Check your dataset folder and filename."
    )

df = pd.read_csv(DATA_PATH)

print("\n--- STEP 1: LOAD DATASET ---")
print("Dataset shape:", df.shape)
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

df = df.dropna(subset=["label", "text"]).copy()
df["label"] = df["label"].astype(str).str.strip()
df["text"] = df["text"].astype(str)

print("\nLabel distribution:")
print(df["label"].value_counts())

# ============================================================
# STEP 2: TOKENIZATION
# ============================================================

print("\n--- STEP 2: TOKENIZATION ---")

def tokenize_text(text):
    text = text.lower()
    tokens = re.findall(r"\b[a-z]+\b", text)
    return tokens

df["tokens"] = df["text"].apply(tokenize_text)

print("Original SMS:")
print(df["text"].iloc[0])

print("\nTokens:")
print(df["tokens"].iloc[0])

# Remove empty tokenized messages
df = df[df["tokens"].map(len) > 0].copy()

# ============================================================
# STEP 3: ENCODE LABELS AND SPLIT DATA
# ============================================================

print("\n--- STEP 3: TRAIN-TEST SPLIT ---")

encoder = LabelEncoder()
y = encoder.fit_transform(df["label"])

X_train, X_test, y_train, y_test = train_test_split(
    df["tokens"],
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Classes:", list(encoder.classes_))

# ============================================================
# STEP 4: TRAIN CBOW WORD2VEC
# ============================================================

print("\n--- STEP 4: CBOW WORD2VEC ---")

cbow_model = Word2Vec(
    sentences=X_train.tolist(),
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,
    workers=1,
    seed=7,
    epochs=20
)

print("CBOW model trained successfully.")
print("Vocabulary size:", len(cbow_model.wv))

# ============================================================
# STEP 5: TRAIN SKIP-GRAM WORD2VEC
# ============================================================

print("\n--- STEP 5: SKIP-GRAM WORD2VEC ---")

skipgram_model = Word2Vec(
    sentences=X_train.tolist(),
    vector_size=50,
    window=3,
    min_count=2,
    sg=1,
    workers=1,
    seed=7,
    epochs=20
)

print("Skip-Gram model trained successfully.")
print("Vocabulary size:", len(skipgram_model.wv))

# ============================================================
# STEP 6: FIND SIMILAR WORDS
# ============================================================

print("\n--- STEP 6: MOST SIMILAR WORDS ---")

def show_similar_words(model, word):
    if word in model.wv:
        print(f"\nWords similar to '{word}':")
        for similar_word, score in model.wv.most_similar(
            word, topn=5
        ):
            print(f"{similar_word}: {score:.4f}")
    else:
        print(f"'{word}' is not in the vocabulary.")

for word in ["free", "call", "win", "money"]:
    show_similar_words(cbow_model, word)

# ============================================================
# STEP 7: WORD SIMILARITY
# ============================================================

print("\n--- STEP 7: WORD SIMILARITY ---")

word_pairs = [
    ("free", "win"),
    ("call", "text"),
    ("money", "cash")
]

for word1, word2 in word_pairs:
    if (word1 in cbow_model.wv and
            word2 in cbow_model.wv):
        similarity = cbow_model.wv.similarity(
            word1, word2
        )
        print(
            f"Similarity between {word1} and {word2}: "
            f"{similarity:.4f}"
        )
    else:
        print(f"Cannot compare {word1} and {word2}: OOV word.")

# ============================================================
# STEP 8: CREATE AVERAGE WORD VECTORS
# ============================================================

print("\n--- STEP 8: AVERAGE WORD VECTORS ---")

def average_word_vectors(tokens, model):
    vectors = [
        model.wv[word]
        for word in tokens
        if word in model.wv
    ]

    if len(vectors) == 0:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)

X_train_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in X_train
])

X_test_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in X_test
])

print("Training vector shape:", X_train_vectors.shape)
print("Testing vector shape:", X_test_vectors.shape)

# ============================================================
# STEP 9: RANDOM FOREST CLASSIFICATION
# ============================================================

print("\n--- STEP 9A: RANDOM FOREST ---")

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=7
)

rf_model.fit(X_train_vectors, y_train)

rf_predictions = rf_model.predict(X_test_vectors)

# ============================================================
# STEP 10: LOGISTIC REGRESSION
# ============================================================

print("\n--- STEP 10A: LOGISTIC REGRESSION (WORD2VEC) ---")

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=7
)

lr_model.fit(X_train_vectors, y_train)

lr_predictions = lr_model.predict(X_test_vectors)

# ============================================================
# STEP 11: TF-IDF + LOGISTIC REGRESSION
# ============================================================

print("\n--- STEP 11: TF-IDF + LOGISTIC REGRESSION ---")

train_texts = [
    " ".join(tokens) for tokens in X_train
]

test_texts = [
    " ".join(tokens) for tokens in X_test
]

tfidf_vectorizer = TfidfVectorizer()

X_train_tfidf = tfidf_vectorizer.fit_transform(
    train_texts
)

X_test_tfidf = tfidf_vectorizer.transform(
    test_texts
)

tfidf_model = LogisticRegression(
    max_iter=1000,
    random_state=7
)

tfidf_model.fit(X_train_tfidf, y_train)

tfidf_predictions = tfidf_model.predict(X_test_tfidf)

print("TF-IDF training shape:", X_train_tfidf.shape)
print("TF-IDF testing shape:", X_test_tfidf.shape)

# ============================================================
# STEP 12: EVALUATE MODELS
# ============================================================

print("\n--- STEP 12: MODEL EVALUATION ---")

def evaluate_model(name, y_true, predictions):
    print("\n" + "-" * 60)
    print(name)
    print("-" * 60)

    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(
        y_true, predictions, zero_division=0
    )
    recall = recall_score(
        y_true, predictions, zero_division=0
    )
    f1 = f1_score(
        y_true, predictions, zero_division=0
    )

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        predictions,
        target_names=encoder.classes_,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, predictions))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

results = []

results.append(evaluate_model(
    "CBOW + Random Forest",
    y_test, rf_predictions
))

results.append(evaluate_model(
    "CBOW + Logistic Regression",
    y_test, lr_predictions
))

results.append(evaluate_model(
    "TF-IDF + Logistic Regression",
    y_test, tfidf_predictions
))

# ============================================================
# STEP 13: COMPARE MODELS
# ============================================================

print("\n--- STEP 13: MODEL COMPARISON ---")

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

best_model = results_df.loc[
    results_df["F1 Score"].idxmax()
]

print("\nBest Model:", best_model["Model"])
print("Best F1 Score:", round(best_model["F1 Score"], 4))

# ============================================================
# STEP 14: ERROR ANALYSIS
# ============================================================

print("\n--- STEP 14: ERROR ANALYSIS ---")

test_original_texts = df.loc[X_test.index, "text"]

error_data = pd.DataFrame({
    "Original Text": test_original_texts.values,
    "Actual": encoder.inverse_transform(y_test),
    "Predicted": encoder.inverse_transform(tfidf_predictions)
})

errors = error_data[
    error_data["Actual"] != error_data["Predicted"]
]

print("Total incorrect predictions:", len(errors))
print("\nSample errors:")
print(errors.head(10).to_string(index=False))

# ============================================================
# STEP 15: PREDICT FIVE NEW SMS MESSAGES
# ============================================================

print("\n--- STEP 15: NEW SMS PREDICTIONS ---")

new_messages = [
    "Congratulations! You have won a free prize. Call now!",
    "Hey, are we meeting for lunch today?",
    "URGENT! Claim your cash reward now.",
    "I will call you when I arrive home.",
    "Free entry in our weekly competition. Text WIN now!"
]

new_messages_clean = [
    " ".join(tokenize_text(message))
    for message in new_messages
]

new_vectors = tfidf_vectorizer.transform(
    new_messages_clean
)

new_predictions = tfidf_model.predict(new_vectors)

for message, prediction in zip(
    new_messages, new_predictions
):
    label = encoder.inverse_transform([prediction])[0]
    print("\nMessage:", message)
    print("Prediction:", label.upper())

# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    "word_embeddings_results.csv",
    index=False
)

cbow_model.save("cbow_model.model")
skipgram_model.save("skipgram_model.model")

print("\n" + "=" * 70)
print("WORD EMBEDDINGS PRACTICE COMPLETED SUCCESSFULLY!")
print("=" * 70)