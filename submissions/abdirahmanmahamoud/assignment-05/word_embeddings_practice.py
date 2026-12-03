import re

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

DATA_PATH = "../assignment-04/dataset/sms_spam_clean.csv"
RANDOM_STATE = 42

# Load the clean data and reproduce Project 1's split
df = pd.read_csv(DATA_PATH)
train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"], df["label"], test_size=0.3, random_state=RANDOM_STATE, stratify=df["label"]
)

print("\nCLEAN DATA AND STRATIFIED SPLIT")
print("Training messages:", len(train_text), "| spam:", (train_labels == "spam").sum())
print("Test messages:    ", len(test_text), "| spam:", (test_labels == "spam").sum())

# Tokenize and train Word2Vec
def tokenize(message):
    tokens = word_tokenize(message.lower())
    return [token for token in tokens if re.match(r"\w", token)]


train_tokens = [tokenize(message) for message in train_text]
test_tokens = [tokenize(message) for message in test_text]
word2vec = Word2Vec(
    train_tokens, vector_size=50, window=3, min_count=2, sg=0,
    epochs=20, workers=1, seed=RANDOM_STATE,
)
word_vectors = word2vec.wv

print("\nTOKENIZE AND TRAIN WORD2VEC")
example_message = "Claim your FREE prize now!"
print("Example message:", example_message)
print("Lowercase and split:", example_message.lower().split())
print("NLTK with filtering:", tokenize(example_message))
print("Vocabulary size:", len(word_vectors), "| dimensions per word:", word2vec.vector_size)

# Inspect the fitted word vectors
print("\nINSPECT WORD VECTORS")
for word in ("free", "good"):
    if word in word_vectors:
        vector = word_vectors[word]
        print(word, "| first five coordinates:", vector[:5].round(3), "| nonzero values:", np.count_nonzero(vector))
        print("Nearest to", word, ":", [neighbor for neighbor, _ in word_vectors.most_similar(word, topn=5)])

for first, second in (("good", "great"), ("good", "free"), ("free", "win"), ("home", "house")):
    if first in word_vectors and second in word_vectors:
        print("Cosine similarity:", first, "vs", second, "=", round(float(word_vectors.similarity(first, second)), 2))

coverage_example = "the delivery was superb"
unknown_tokens = [token for token in tokenize(coverage_example) if token not in word_vectors]
print("Tokens without a vector in", repr(coverage_example), ":", unknown_tokens)

# Average the word vectors to get one vector per SMS
def average_vector(tokens, word_vectors):
    known_vectors = [word_vectors[token] for token in tokens if token in word_vectors]
    if known_vectors:
        return np.mean(known_vectors, axis=0)
    return np.zeros(word_vectors.vector_size, dtype=np.float32)


train_vectors = np.vstack([average_vector(tokens, word_vectors) for tokens in train_tokens])
test_vectors = np.vstack([average_vector(tokens, word_vectors) for tokens in test_tokens])

print("\nAVERAGE INTO MESSAGE VECTORS")
print("Training matrix:", train_vectors.shape, "| test matrix:", test_vectors.shape)
print("First five values of the first training message:", train_vectors[0, :5].round(3))
no_known_words = sum(not any(token in word_vectors for token in tokens) for tokens in test_tokens)
print("Test messages with no known tokens:", no_known_words)

# Train a Random Forest
classifier = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE,
)
classifier.fit(train_vectors, train_labels)
predictions = classifier.predict(test_vectors)

print("\nTRAIN THE RANDOM FOREST")
print("Trees trained:", len(classifier.estimators_))

# Evaluate on the held-out messages
def scores(labels, predictions):
    return {
        "Accuracy": accuracy_score(labels, predictions),
        "Spam precision": precision_score(labels, predictions, pos_label="spam", zero_division=0),
        "Spam recall": recall_score(labels, predictions, pos_label="spam", zero_division=0),
        "Spam F1": f1_score(labels, predictions, pos_label="spam", zero_division=0),
    }


embedding_scores = scores(test_labels, predictions)
matrix = confusion_matrix(test_labels, predictions, labels=["spam", "ham"])

print("\nEVALUATE THE RANDOM FOREST")
for metric, value in embedding_scores.items():
    print(metric, ":", round(value, 3))
print(pd.DataFrame(
    matrix, index=["Actual: spam", "Actual: ham"], columns=["Pred: spam", "Pred: ham"],
))
print("Missed spam:", matrix[0, 1], "| false alarms:", matrix[1, 0])

# Predict new messages
messages = ["Are we still meeting tonight?", "WIN a free prize, claim now!"]
message_vectors = np.vstack([average_vector(tokenize(message), word_vectors) for message in messages])

print("\nPREDICT NEW MESSAGES")
for message, label in zip(messages, classifier.predict(message_vectors)):
    print(message, "->", label)

# Compare with Project 1
tfidf = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
tfidf_train = tfidf.fit_transform(train_text)
tfidf_test = tfidf.transform(test_text)

print("\nCOMPARE WITH TF-IDF")
tfidf_example = tfidf.transform(["free prize"])
print("TF-IDF row for 'free prize':", tfidf_example.shape[1], "columns |", tfidf_example.nnz, "nonzero values")
good, great = tfidf.transform(["good", "great"])
if good.nnz and great.nnz:
    print("TF-IDF cosine similarity for 'good' vs 'great':", cosine_similarity(good, great)[0, 0])

baselines = {
    "TF-IDF + Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "TF-IDF + Naive Bayes": MultinomialNB(),
    "TF-IDF + balanced Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE,
    ),
}

comparison = {"Word2Vec + Random Forest": embedding_scores.copy()}
comparison["Word2Vec + Random Forest"]["False alarms"] = matrix[1, 0]
for name, model in baselines.items():
    model.fit(tfidf_train, train_labels)
    baseline_predictions = model.predict(tfidf_test)
    comparison[name] = scores(test_labels, baseline_predictions)
    baseline_matrix = confusion_matrix(test_labels, baseline_predictions, labels=["spam", "ham"])
    comparison[name]["False alarms"] = baseline_matrix[1, 0]

print("\nResults on the same test messages")
print(pd.DataFrame.from_dict(comparison, orient="index").round(3).to_string())
