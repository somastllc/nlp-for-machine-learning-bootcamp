"""
Assignment 5: Word Embeddings
Author: atikamTech

Run from the repository root:
    py -3.14 submissions/atikamTech/assignment-05/word_embeddings_practice.py

Requirements: pandas, numpy, nltk, gensim, scikit-learn.
The cleaned dataset should be at dataset/clean_sms_spam.csv.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# Find the cleaned dataset whether the script is run from the repo root
# or from inside the assignment folder.
possible_paths = [
    Path("dataset/clean_sms_spam.csv"),
    Path("../../dataset/clean_sms_spam.csv"),
    Path("clean_sms_spam.csv"),
]
data_path = next((p for p in possible_paths if p.exists()), None)
if data_path is None:
    raise FileNotFoundError(
        "Could not find dataset/clean_sms_spam.csv. "
        "Run this script from the repository root."
    )

df = pd.read_csv(data_path)
print("=== DATASET ===")
print("Dataset path:", data_path)
print("Shape:", df.shape)
print("Label counts:")
print(df["label"].value_counts())

X = df["text"].astype(str)
y = df["label"].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7, stratify=y
)
print("\n=== STRATIFIED TRAIN/TEST SPLIT ===")
print("Total messages:", len(df))
print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))
print("Training label counts:\n", y_train.value_counts())
print("Testing label counts:\n", y_test.value_counts())
print("Training spam share: {:.2%}".format((y_train == "spam").mean()))
print("Testing spam share: {:.2%}".format((y_test == "spam").mean()))

nltk.download("punkt_tab", quiet=True)
X_train_tokens = [word_tokenize(message.lower()) for message in X_train]
X_test_tokens = [word_tokenize(message.lower()) for message in X_test]

print("\n=== TOKENIZATION ===")
print("Original message:", X_train.iloc[0])
print("Tokens:", X_train_tokens[0])

cbow_model = Word2Vec(
    sentences=X_train_tokens, vector_size=50, window=3, min_count=2,
    workers=1, sg=0, seed=7, epochs=20
)
skipgram_model = Word2Vec(
    sentences=X_train_tokens, vector_size=50, window=3, min_count=2,
    workers=1, sg=1, seed=7, epochs=20
)

print("\n=== WORD2VEC MODELS ===")
print("CBOW vocabulary size:", len(cbow_model.wv))
print("Skip-gram vocabulary size:", len(skipgram_model.wv))
print("CBOW 'good' first five coordinates:", cbow_model.wv["good"][:5])
print("Skip-gram 'good' first five coordinates:", skipgram_model.wv["good"][:5])

print("\n=== NEAREST NEIGHBORS FOR 'good' ===")
print("CBOW:", cbow_model.wv.most_similar("good", topn=5))
print("Skip-gram:", skipgram_model.wv.most_similar("good", topn=5))

good_nice = cbow_model.wv.similarity("good", "nice")
good_free = cbow_model.wv.similarity("good", "free")
v1 = cbow_model.wv["good"]
v2 = cbow_model.wv["nice"]
dot_product = float(np.dot(v1, v2))
length1 = float(np.linalg.norm(v1))
length2 = float(np.linalg.norm(v2))
manual_cosine = dot_product / (length1 * length2)

print("\n=== COSINE SIMILARITY ===")
print("CBOW good/nice:", round(float(good_nice), 4))
print("CBOW good/free:", round(float(good_free), 4))
print("Manual good/nice dot product:", round(dot_product, 4))
print("Length of good vector:", round(length1, 4))
print("Length of nice vector:", round(length2, 4))
print("Manual cosine:", round(manual_cosine, 4))

def message_vector(tokens, model):
    known_vectors = [model.wv[token] for token in tokens if token in model.wv]
    if not known_vectors:
        return np.zeros(model.vector_size)
    return np.mean(known_vectors, axis=0)

X_train_vectors = np.array([
    message_vector(tokens, cbow_model) for tokens in X_train_tokens
])
X_test_vectors = np.array([
    message_vector(tokens, cbow_model) for tokens in X_test_tokens
])
zero_test_count = int(np.all(X_test_vectors == 0, axis=1).sum())

print("\n=== MEAN CBOW MESSAGE VECTORS ===")
print("Training vector shape:", X_train_vectors.shape)
print("Testing vector shape:", X_test_vectors.shape)
print("Test messages with zero vectors:", zero_test_count)

rf_model = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=7
)
rf_model.fit(X_train_vectors, y_train)
rf_predictions = rf_model.predict(X_test_vectors)

cbow_lr = LogisticRegression(
    max_iter=1000, class_weight="balanced", random_state=7
)
cbow_lr.fit(X_train_vectors, y_train)
cbow_lr_predictions = cbow_lr.predict(X_test_vectors)

tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
tfidf_lr = LogisticRegression(
    max_iter=1000, class_weight="balanced", random_state=7
)
tfidf_lr.fit(X_train_tfidf, y_train)
tfidf_predictions = tfidf_lr.predict(X_test_tfidf)

def show_metrics(name, predictions):
    print("\n", name)
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Spam precision:", round(precision_score(
        y_test, predictions, pos_label="spam", zero_division=0
    ), 4))
    print("Spam recall:", round(recall_score(
        y_test, predictions, pos_label="spam", zero_division=0
    ), 4))
    print("Spam F1:", round(f1_score(
        y_test, predictions, pos_label="spam", zero_division=0
    ), 4))
    matrix = confusion_matrix(y_test, predictions, labels=["ham", "spam"])
    print("Confusion matrix [[ham correct, ham false alarms],")
    print("                   [spam missed, spam caught]]:")
    print(matrix)
    print("False alarms:", int(matrix[0, 1]))

print("\n=== CLASSIFIER COMPARISON ===")
show_metrics("CBOW mean + Random Forest", rf_predictions)
show_metrics("CBOW mean + Logistic Regression", cbow_lr_predictions)
show_metrics("TF-IDF + Logistic Regression", tfidf_predictions)

print("\n=== RANDOM FOREST ERROR EXAMPLES ===")
test_results = pd.DataFrame({
    "text": X_test.values,
    "actual": y_test.values,
    "predicted": rf_predictions
})
missed_spam = test_results[
    (test_results["actual"] == "spam") & (test_results["predicted"] == "ham")
]
false_alarms = test_results[
    (test_results["actual"] == "ham") & (test_results["predicted"] == "spam")
]
print("Missed spam examples:")
for message in missed_spam["text"].head(5):
    print("-", message)
print("False alarm examples:")
for message in false_alarms["text"].head(5):
    print("-", message)

print("\n=== WORD ORDER EXPERIMENT ===")
sentence_a = "good morning friend"
sentence_b = "friend morning good"
vector_a = message_vector(word_tokenize(sentence_a.lower()), cbow_model)
vector_b = message_vector(word_tokenize(sentence_b.lower()), cbow_model)
print("Sentence A:", sentence_a)
print("Sentence B:", sentence_b)
print("Vectors equal:", np.allclose(vector_a, vector_b))
print("Sentence A first five coordinates:", vector_a[:5])
print("Sentence B first five coordinates:", vector_b[:5])

print("\n=== MY OWN MESSAGE PREDICTIONS ===")
my_messages = [
    "Hello friend how are you today",
    "I will meet you tomorrow morning",
    "Thank you for helping me with my work",
    "Congratulations you have won a free prize call now",
    "URGENT claim your cash reward by texting STOP",
]
my_tokens = [word_tokenize(message.lower()) for message in my_messages]
my_vectors = np.array([message_vector(tokens, cbow_model) for tokens in my_tokens])
my_predictions = rf_model.predict(my_vectors)
for message, prediction in zip(my_messages, my_predictions):
    print("Message:", message)
    print("Prediction:", prediction.upper())
    print("-" * 50)
