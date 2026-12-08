# Assignment 5 — Word Embeddings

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

# --------------------------------
# 1) Explore and split
# --------------------------------
df = pd.read_csv(DATA_PATH)
train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=RANDOM_STATE,
    stratify=df["label"],
)

print("\n=== 1) EXPLORE AND SPLIT ===")
print("Clean messages:", len(df))
print("Label counts:", df["label"].value_counts().to_dict())
print("Training:", len(train_text), "| spam share:", round((train_labels == "spam").mean() * 100, 2), "%")
print("Testing: ", len(test_text), "| spam share:", round((test_labels == "spam").mean() * 100, 2), "%")

# --------------------------------
# 2) Tokenize the messages
# --------------------------------
def tokenize(message):
    tokens = word_tokenize(message.lower(), preserve_line=True)
    return [token for token in tokens if re.match(r"\w", token)]


train_tokens = [tokenize(message) for message in train_text]
test_tokens = [tokenize(message) for message in test_text]

print("\n=== 2) TOKENIZATION ===")
print("Original:", train_text.iloc[0])
print("Tokens:  ", train_tokens[0])

# --------------------------------
# 3) Train CBOW and skip-gram
# --------------------------------
cbow = Word2Vec(train_tokens, vector_size=50, window=3, min_count=2,
                sg=0, epochs=20, workers=1, seed=RANDOM_STATE)
skipgram = Word2Vec(train_tokens, vector_size=50, window=3, min_count=2,
                    sg=1, epochs=20, workers=1, seed=RANDOM_STATE)
cbow_vectors = cbow.wv
skipgram_vectors = skipgram.wv
chosen_word = "free"

print("\n=== 3) CBOW AND SKIP-GRAM ===")
print("CBOW vocabulary size:", len(cbow_vectors))
print("Skip-gram vocabulary size:", len(skipgram_vectors))
print("Word:", chosen_word)
print("CBOW first five coordinates:", cbow_vectors[chosen_word][:5].round(3))
print("Skip-gram first five coordinates:", skipgram_vectors[chosen_word][:5].round(3))

# --------------------------------
# 4) Nearest words and cosine similarity
# --------------------------------
print("\n=== 4) INSPECT WORD EMBEDDINGS ===")
print("CBOW nearest to", chosen_word, ":", cbow_vectors.most_similar(chosen_word, topn=5))
print("Skip-gram nearest to", chosen_word, ":", skipgram_vectors.most_similar(chosen_word, topn=5))

for first, second in [("good", "great"), ("free", "win")]:
    print(first, "vs", second,
          "| CBOW:", round(float(cbow_vectors.similarity(first, second)), 4),
          "| Skip-gram:", round(float(skipgram_vectors.similarity(first, second)), 4))

first_vector = cbow_vectors["good"]
second_vector = cbow_vectors["great"]
dot_product = float(np.dot(first_vector, second_vector))
first_length = float(np.linalg.norm(first_vector))
second_length = float(np.linalg.norm(second_vector))
manual_cosine = dot_product / (first_length * second_length)
model_cosine = float(cbow_vectors.similarity("good", "great"))
print("CBOW good/great dot product:", round(dot_product, 6))
print("Length of good:", round(first_length, 6), "| Length of great:", round(second_length, 6))
print("Manual cosine:", round(manual_cosine, 6), "| Model cosine:", round(model_cosine, 6))
print("Difference:", round(abs(manual_cosine - model_cosine), 9))

# --------------------------------
# 5) Average word vectors per SMS
# --------------------------------
def average_vector(tokens):
    known = [cbow_vectors[token] for token in tokens if token in cbow_vectors]
    if known:
        return np.mean(known, axis=0)
    return np.zeros(cbow.vector_size, dtype=np.float32)


train_vectors = np.vstack([average_vector(tokens) for tokens in train_tokens])
test_vectors = np.vstack([average_vector(tokens) for tokens in test_tokens])
unknown_only = sum(not any(token in cbow_vectors for token in tokens) for tokens in test_tokens)

print("\n=== 5) MESSAGE VECTORS ===")
print("Training matrix shape:", train_vectors.shape)
print("Testing matrix shape: ", test_vectors.shape)
print("Test messages requiring a zero vector:", unknown_only)

# --------------------------------
# 6) Train three classifiers
# --------------------------------
forest = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE)
embedding_lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
tfidf_lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)

forest.fit(train_vectors, train_labels)
embedding_lr.fit(train_vectors, train_labels)

tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_train = tfidf.fit_transform(train_text)
tfidf_test = tfidf.transform(test_text)
tfidf_lr.fit(tfidf_train, train_labels)

forest_predictions = forest.predict(test_vectors)
embedding_lr_predictions = embedding_lr.predict(test_vectors)
tfidf_predictions = tfidf_lr.predict(tfidf_test)

print("\n=== 6) TRAIN THREE MODELS ===")
print("CBOW + Random Forest trees:", len(forest.estimators_))
print("CBOW + Logistic Regression trained")
print("TF-IDF + Logistic Regression trained | features:", len(tfidf.get_feature_names_out()))

# --------------------------------
# 7) Compare models and confusion matrices
# --------------------------------
def model_scores(actual, predicted):
    matrix = confusion_matrix(actual, predicted, labels=["spam", "ham"])
    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Spam precision": precision_score(actual, predicted, pos_label="spam", zero_division=0),
        "Spam recall": recall_score(actual, predicted, pos_label="spam", zero_division=0),
        "Spam F1": f1_score(actual, predicted, pos_label="spam", zero_division=0),
        "False alarms": int(matrix[1, 0]),
    }


comparison = {
    "1. CBOW + Random Forest": model_scores(test_labels, forest_predictions),
    "2. CBOW + Logistic Regression": model_scores(test_labels, embedding_lr_predictions),
    "3. TF-IDF + Logistic Regression": model_scores(test_labels, tfidf_predictions),
}

print("\n=== 7) MODEL COMPARISON ===")
print(pd.DataFrame.from_dict(comparison, orient="index").round(3).to_string())
for name, predicted in [("2. CBOW + Logistic Regression", embedding_lr_predictions),
                        ("3. TF-IDF + Logistic Regression", tfidf_predictions)]:
    matrix = confusion_matrix(test_labels, predicted, labels=["spam", "ham"])
    print("\nConfusion matrix:", name)
    print(pd.DataFrame(matrix, index=["Actual spam", "Actual ham"],
                       columns=["Predicted spam", "Predicted ham"]).to_string())

# --------------------------------
# 8) Inspect classification errors
# --------------------------------
results = pd.DataFrame({"text": test_text.to_numpy(),
                        "actual": test_labels.to_numpy(),
                        "predicted": forest_predictions})
missed = results[(results["actual"] == "spam") & (results["predicted"] == "ham")]
false_alarms = results[(results["actual"] == "ham") & (results["predicted"] == "spam")]

print("\n=== 8) ERROR ANALYSIS: RANDOM FOREST ===")
print("Missed spam:", len(missed), "| False alarms:", len(false_alarms))
print("Up to five missed spam messages:")
for message in missed["text"].head(5):
    print(" -", message)
print("Up to five false alarms:")
for message in false_alarms["text"].head(5):
    print(" -", message)

# --------------------------------
# 9) Compare different word orders
# --------------------------------
message_a = "free prize claim"
message_b = "claim prize free"
vector_a = average_vector(tokenize(message_a))
vector_b = average_vector(tokenize(message_b))

print("\n=== 9) WORD ORDER AND AVERAGING ===")
print("Message A:", message_a)
print("Mean vector A:", vector_a.round(4))
print("Message B:", message_b)
print("Mean vector B:", vector_b.round(4))
print("Vectors equal (np.allclose):", np.allclose(vector_a, vector_b))

# --------------------------------
# 10) Predict five new SMS messages
# --------------------------------
new_messages = [
    ("spam", "URGENT! Claim your free cash prize today. Call now!"),
    ("spam", "Congratulations! You won a reward. Reply WIN to collect it."),
    ("ham", "Can you send me the homework after class?"),
    ("ham", "Are we meeting for lunch tomorrow afternoon?"),
    ("ham", "I will be home late; please save dinner for me."),
]

print("\n=== 10) NEW SMS PREDICTIONS ===")
for intended, message in new_messages:
    message_vector = average_vector(tokenize(message)).reshape(1, -1)
    prediction = forest.predict(message_vector)[0]
    print("Intended:", intended, "| Predicted:", prediction, "|", message)
