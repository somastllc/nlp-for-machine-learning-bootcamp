# ==========================================
# ASSIGNMENT 5: WORD EMBEDDINGS
# ==========================================

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import nltk

from gensim.models import Word2Vec

from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# Download NLTK tokenizer data
nltk.download("punkt_tab")


# STEP 2: LOAD DATASET

print("\n========== STEP 1: LOAD DATASET ==========")

df = pd.read_csv("dataset/clean_sms_spam_practice.csv")

print("Dataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nLabel distribution:")
print(df["label"].value_counts())


# STEP 3: SPLIT DATASET

print("\n========== STEP 2: SPLIT DATA ==========")

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# STEP 4: TOKENIZATION

print("\n========== STEP 3: TOKENIZATION ==========")

train_tokens = [
    word_tokenize(str(sentence).lower())
    for sentence in X_train
]

test_tokens = [
    word_tokenize(str(sentence).lower())
    for sentence in X_test
]

print("Original message:", X_train.iloc[0])
print("Tokenized message:", train_tokens[0])


# ==========================================
# STEP 5: TRAIN WORD2VEC MODELS
# ==========================================

print("\n========== STEP 4: TRAIN WORD2VEC ==========")

# CBOW Model
cbow_model = Word2Vec(
    sentences=train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    workers=1,
    sg=0,
    seed=7,
    epochs=20
)

print("\nCBOW model trained successfully!")

# Skip-gram Model
skipgram_model = Word2Vec(
    sentences=train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    workers=1,
    sg=1,
    seed=7,
    epochs=20
)

print("Skip-gram model trained successfully!")


# ==========================================
# STEP 6: EXPLORE WORD VECTORS
# ==========================================

print("\n========== STEP 5: WORD VECTORS ==========")

word = "good"

if word in cbow_model.wv:
    print(f"\nVector for '{word}':")
    print(cbow_model.wv[word])

    print("\nSimilar words:")
    print(cbow_model.wv.most_similar(word, topn=5))

else:
    print(f"'{word}' is not in the vocabulary.")


# ==========================================
# STEP 7: COSINE SIMILARITY
# ==========================================

print("\n========== STEP 6: COSINE SIMILARITY ==========")

word1 = "good"
word2 = "great"

if word1 in cbow_model.wv and word2 in cbow_model.wv:
    similarity = cbow_model.wv.similarity(word1, word2)
    print(f"Similarity between {word1} and {word2}: {similarity}")
else:
    print("One or both words are not in the vocabulary.")

    # ==========================================
# STEP 8: AVERAGE WORD VECTORS
# ==========================================

print("\n========== STEP 7: SENTENCE EMBEDDINGS ==========")

def average_word_vectors(tokens, model):
    vectors = [
        model.wv[word]
        for word in tokens
        if word in model.wv
    ]

    if len(vectors) == 0:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)


# Convert training and testing messages into vectors

X_train_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in train_tokens
])

X_test_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in test_tokens
])

print("Training vector shape:", X_train_vectors.shape)
print("Testing vector shape:", X_test_vectors.shape)

print("Each message is represented by 50 numerical values.")

# ==========================================
# STEP 9: RANDOM FOREST WITH CBOW
# ==========================================

print("\n========== STEP 8: RANDOM FOREST ==========")

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=7
)

rf_model.fit(X_train_vectors, y_train)

rf_predictions = rf_model.predict(X_test_vectors)

print("Random Forest Accuracy:",
      accuracy_score(y_test, rf_predictions))

print(classification_report(y_test, rf_predictions))


# ==========================================
# STEP 10: LOGISTIC REGRESSION WITH CBOW
# ==========================================

print("\n========== STEP 9: LOGISTIC REGRESSION CBOW ==========")

cbow_lr = LogisticRegression(max_iter=1000)

cbow_lr.fit(X_train_vectors, y_train)

cbow_predictions = cbow_lr.predict(X_test_vectors)

print("CBOW Logistic Regression Accuracy:",
      accuracy_score(y_test, cbow_predictions))

print(classification_report(y_test, cbow_predictions))


# ==========================================
# STEP 11: TF-IDF BASELINE
# ==========================================

print("\n========== STEP 10: TF-IDF ==========")

tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

tfidf_model = LogisticRegression(max_iter=1000)

tfidf_model.fit(X_train_tfidf, y_train)

tfidf_predictions = tfidf_model.predict(X_test_tfidf)

print("TF-IDF Accuracy:",
      accuracy_score(y_test, tfidf_predictions))

print(classification_report(y_test, tfidf_predictions))

# ==========================================
# STEP 12: CONFUSION MATRICES
# ==========================================

print("\n========== STEP 11: CONFUSION MATRICES ==========")

print("\nRandom Forest:")
print(confusion_matrix(y_test, rf_predictions))

print("\nCBOW Logistic Regression:")
print(confusion_matrix(y_test, cbow_predictions))

print("\nTF-IDF Logistic Regression:")
print(confusion_matrix(y_test, tfidf_predictions))

# ==========================================
# STEP 13: MISTAKE ANALYSIS
# ==========================================

print("\n========== STEP 12: MISTAKE ANALYSIS ==========")

results = pd.DataFrame({
    "Message": X_test.values,
    "Actual": y_test.values,
    "Predicted": tfidf_predictions
})

mistakes = results[
    results["Actual"] != results["Predicted"]
]

print("Total mistakes:", len(mistakes))
print("\nFirst 10 mistakes:")
print(mistakes.head(10).to_string(index=False))

# ==========================================
# STEP 14: ORDER INVARIANCE
# ==========================================

print("\n========== STEP 13: ORDER INVARIANCE ==========")

words = ["good", "very", "nice"]

vector1 = average_word_vectors(words, cbow_model)
vector2 = average_word_vectors(words[::-1], cbow_model)

print("Original vector:", vector1[:5])
print("Reversed vector:", vector2[:5])

print("Are vectors equal:", np.allclose(vector1, vector2))

# ==========================================
# STEP 15: NEW MESSAGE PREDICTIONS
# ==========================================

print("\n========== STEP 14: NEW MESSAGE PREDICTIONS ==========")

new_messages = [
    "Congratulations! You have won a free prize. Call now!",
    "Hey, are we meeting tomorrow?",
    "URGENT! Claim your cash reward today!",
    "I will call you when I reach home.",
    "You have been selected for a free gift."
]

new_tokens = [
    word_tokenize(message.lower())
    for message in new_messages
]

new_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in new_tokens
])

new_predictions = cbow_lr.predict(new_vectors)

for message, prediction in zip(new_messages, new_predictions):
    print(f"\nMessage: {message}")
    print(f"Prediction: {prediction}")