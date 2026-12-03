import re

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score,
)
from sklearn.model_selection import train_test_split


DATA_PATH = "dataset/clean_sms_spam.csv"
RANDOM_STATE = 7
VECTOR_SIZE = 50


# --------------------------------
# 1) Load the clean data and make one stratified split
df = pd.read_csv(DATA_PATH).dropna(subset=["text"])
df["label"] = df["label"].str.strip().str.lower().str.rstrip(".")

train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["label"],
)

print("\n=== 1) EXPLORE AND SPLIT ===")
print("Number of cleaned messages:", len(df))
print("\nLabel counts:")
print(df["label"].value_counts())
print("\nTraining messages:", len(train_text))
print("Training spam share:", round((train_labels == "spam").mean() * 100, 2), "%")
print("Test messages:", len(test_text))
print("Test spam share:", round((test_labels == "spam").mean() * 100, 2), "%")


# --------------------------------
# 2) Tokenize the messages
# Lowercase the text and remove punctuation and numbers.
# Then use NLTK word_tokenize() to split each message into words.
def tokenize(message):
    if pd.isna(message):
        return []

    message = str(message).lower()
    message = re.sub(r"[^a-z\s]", " ", message)
    message = re.sub(r"\s+", " ", message).strip()
    return word_tokenize(message)


train_tokens = [tokenize(message) for message in train_text]
test_tokens = [tokenize(message) for message in test_text]


print("\n=== 2) TOKENIZE ===")
example_message = train_text.iloc[0]
print("Before:", example_message)
print("After: ", tokenize(example_message))


# --------------------------------
# 3) Train CBOW and Skip-gram
# Train both models on training tokens only.
# sg=0 means CBOW. sg=1 means Skip-gram.
cbow_model = Word2Vec(
    train_tokens,
    vector_size=VECTOR_SIZE,
    window=3,
    min_count=2,
    sg=0,
    epochs=20,
    workers=1,
    seed=RANDOM_STATE,
)

skipgram_model = Word2Vec(
    train_tokens,
    vector_size=VECTOR_SIZE,
    window=3,
    min_count=2,
    sg=1,
    epochs=20,
    workers=1,
    seed=RANDOM_STATE,
)

cbow_vectors = cbow_model.wv
skipgram_vectors = skipgram_model.wv

print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")
print("CBOW vocabulary size:", len(cbow_vectors))
print("Skip-gram vocabulary size:", len(skipgram_vectors))

# Choose a word that both models know.
chosen_word = None
for word in ["free", "call", "win", "good", "you"]:
    if word in cbow_vectors and word in skipgram_vectors:
        chosen_word = word
        break

if chosen_word is None:
    chosen_word = cbow_vectors.index_to_key[0]

print("Chosen word:", chosen_word)
print("CBOW first five coordinates:", cbow_vectors[chosen_word][:5])
print("Skip-gram first five coordinates:", skipgram_vectors[chosen_word][:5])


# --------------------------------
# 4) Inspect the word embeddings

print("\n=== 4) INSPECT THE EMBEDDINGS ===")

print("CBOW nearest neighbors:")
print(cbow_vectors.most_similar(chosen_word, topn=5))

print("\nSkip-gram nearest neighbors:")
print(skipgram_vectors.most_similar(chosen_word, topn=5))

# Use two pairs that are available in both vocabularies.
word_pairs = [("free", "win"), ("good", "great")]

for first, second in word_pairs:
    if first in cbow_vectors and second in cbow_vectors:
        print(
            "CBOW cosine similarity:", first, "and", second,
            "=", round(float(cbow_vectors.similarity(first, second)), 4),
        )
    if first in skipgram_vectors and second in skipgram_vectors:
        print(
            "Skip-gram cosine similarity:", first, "and", second,
            "=", round(float(skipgram_vectors.similarity(first, second)), 4),
        )

# Manual cosine calculation for the first available pair in CBOW.
manual_pair = None
for first, second in word_pairs:
    if first in cbow_vectors and second in cbow_vectors:
        manual_pair = (first, second)
        break

if manual_pair is None:
    manual_pair = (cbow_vectors.index_to_key[0], cbow_vectors.index_to_key[1])

first, second = manual_pair
vector_a = cbow_vectors[first]
vector_b = cbow_vectors[second]

dot_product = np.dot(vector_a, vector_b)
length_a = np.linalg.norm(vector_a)
length_b = np.linalg.norm(vector_b)
manual_similarity = dot_product / (length_a * length_b)
model_similarity = cbow_vectors.similarity(first, second)

print("\nManual cosine calculation (CBOW):")
print("Words:", first, "and", second)
print("Dot product:", dot_product)
print("Length of first vector:", length_a)
print("Length of second vector:", length_b)
print("Manual cosine similarity:", manual_similarity)
print("Model cosine similarity:", model_similarity)
print("Results match:", np.isclose(manual_similarity, model_similarity))


# --------------------------------
# 5) Average word vectors to make message vectors

def average_vector(tokens, word_vectors):
    known_vectors = [
        word_vectors[word] for word in tokens if word in word_vectors
    ]

    if len(known_vectors) == 0:
        return np.zeros(VECTOR_SIZE)

    return np.mean(known_vectors, axis=0)


train_vectors = np.vstack([
    average_vector(tokens, cbow_vectors) for tokens in train_tokens
])
test_vectors = np.vstack([
    average_vector(tokens, cbow_vectors) for tokens in test_tokens
])

print("\n=== 5) BUILD MESSAGE VECTORS ===")
print("Training matrix shape:", train_vectors.shape)
print("Test matrix shape:", test_vectors.shape)

zero_vectors = sum(
    not any(word in cbow_vectors for word in tokens)
    for tokens in test_tokens
)
print("Test messages with zero vectors:", zero_vectors)

# --------------------------------
# 6) Train three classifiers

# --------------------------------
model1 = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)
model1.fit(train_vectors, train_labels)
predictions1 = model1.predict(test_vectors)

model2 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)
model2.fit(train_vectors, train_labels)
predictions2 = model2.predict(test_vectors)

tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
)
tfidf_train = tfidf.fit_transform(train_text)
tfidf_test = tfidf.transform(test_text)

model3 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)
model3.fit(tfidf_train, train_labels)
predictions3 = model3.predict(tfidf_test)

print("\n=== 6) TRAIN THREE MODELS ===")
print("Model 1: Mean CBOW + Random Forest")
print("Model 2: Mean CBOW + Logistic Regression")
print("Model 3: TF-IDF + Logistic Regression")


# --------------------------------
# 7) Evaluate and compare the models

def get_scores(labels, predictions):
    return {
        "Accuracy": accuracy_score(labels, predictions),
        "Spam precision": precision_score(
            labels, predictions, pos_label="spam", zero_division=0
        ),
        "Spam recall": recall_score(
            labels, predictions, pos_label="spam", zero_division=0
        ),
        "Spam F1": f1_score(
            labels, predictions, pos_label="spam", zero_division=0
        ),
        "False alarms": int(
            ((labels == "ham") & (predictions == "spam")).sum()
        ),
    }


results = {
    "CBOW + Random Forest": get_scores(test_labels, predictions1),
    "CBOW + Logistic Regression": get_scores(test_labels, predictions2),
    "TF-IDF + Logistic Regression": get_scores(test_labels, predictions3),
}

print("\n=== 7) EVALUATE AND COMPARE ===")
print(pd.DataFrame(results).T.round(4).to_string())

print("\nModel 2 confusion matrix (rows = actual, columns = predicted):")
print(pd.DataFrame(
    confusion_matrix(test_labels, predictions2, labels=["ham", "spam"]),
    index=["Actual ham", "Actual spam"],
    columns=["Predicted ham", "Predicted spam"],
))

print("\nModel 3 confusion matrix (rows = actual, columns = predicted):")
print(pd.DataFrame(
    confusion_matrix(test_labels, predictions3, labels=["ham", "spam"]),
    index=["Actual ham", "Actual spam"],
    columns=["Predicted ham", "Predicted spam"],
))


# --------------------------------
# 8) Analyze mistakes made by Model 1
# Missed spam: actual spam predicted as ham.
# False alarms: actual ham predicted as spam.
# --------------------------------
mistakes = pd.DataFrame({
    "message": test_text.to_numpy(),
    "actual": test_labels.to_numpy(),
    "predicted": predictions1,
})

missed_spam = mistakes[
    (mistakes["actual"] == "spam") & (mistakes["predicted"] == "ham")
]
false_alarms = mistakes[
    (mistakes["actual"] == "ham") & (mistakes["predicted"] == "spam")
]

print("\n=== 8) ANALYZE MISTAKES ===")
print("Missed spam messages:")
if len(missed_spam) == 0:
    print("None")
else:
    for message in missed_spam["message"].head(5):
        print("-", message)

print("\nFalse alarm messages:")
if len(false_alarms) == 0:
    print("None")
else:
    for message in false_alarms["message"].head(5):
        print("-", message)


# --------------------------------
# 9) Check what averaging loses
# These messages contain the same words in a different order.
# Their mean vectors should be equal because averaging ignores word order.
message1 = "free cash collect now"
message2 = "collect cash now free"

vector1 = average_vector(tokenize(message1), cbow_vectors)
vector2 = average_vector(tokenize(message2), cbow_vectors)

print("\n=== 9) INSPECT THE EFFECT OF AVERAGING ===")
print("Message 1:", message1)
print("Message 2:", message2)
print("Message 1 vector:", vector1)
print("Message 2 vector:", vector2)
print("Vectors are equal:", np.allclose(vector1, vector2))


# --------------------------------
# 10) Predict five new messages
# Use the same tokenizer and CBOW vectors fitted above.
# Include at least two likely spam and two likely ham messages.
# --------------------------------
new_messages = [
    "Congratulations you have won a free prize call now",
    "URGENT claim your cash reward today",
    "Hello are we still meeting tomorrow",
    "Please send me the class notes",
    "Your account has been selected for a special offer",
    "You win 100 free cash for our brand",
    "Get rich quick with this amazing opportunity",
]

new_vectors = np.vstack([
    average_vector(tokenize(message), cbow_vectors)
    for message in new_messages
])
new_predictions = model1.predict(new_vectors)

print("\n=== 10) PREDICT NEW MESSAGES ===")
for message, prediction in zip(new_messages, new_predictions):
    print(message, "->", prediction)

