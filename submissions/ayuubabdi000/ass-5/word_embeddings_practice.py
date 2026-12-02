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
df = pd.read_csv(DATA_PATH)

train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["label"],
)

print("\n=== 1) EXPLORE AND SPLIT DATA ===")
print("Total messages:", len(df))
print("\nLabel counts:")
print(df["label"].value_counts())

print("\nTraining messages:", len(train_text))
print("Training spam share:", round((train_labels == "spam").mean(), 3))

print("Test messages:", len(test_text))
print("Test spam share:", round((test_labels == "spam").mean(), 3))

def tokenize(message):
    tokens = word_tokenize(str(message).lower())
    return [token for token in tokens if re.match(r"^\w+$", token)]


train_tokens = [tokenize(message) for message in train_text]
test_tokens = [tokenize(message) for message in test_text]

print("\n=== 2) TOKENIZE MESSAGES ===")

example_message = "Claim your FREE prize now!"
print("Before:", example_message)
print("After:", tokenize(example_message))


cbow_model = Word2Vec(
    train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,
    epochs=20,
    workers=1,
    seed=RANDOM_STATE,
)

skipgram_model = Word2Vec(
    train_tokens,
    vector_size=50,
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
print("CBOW vocabulary:", len(cbow_vectors))
print("Skip-gram vocabulary:", len(skipgram_vectors))

for name, vectors in [
    ("CBOW", cbow_vectors),
    ("Skip-gram", skipgram_vectors),
]:
    if "free" in vectors:
        print(name, "| free first five coordinates:", vectors["free"][:5].round(3))



print("\n=== 4) INSPECT WORD EMBEDDINGS ===")

chosen_word = "free"

for name, vectors in [
    ("CBOW", cbow_vectors),
    ("Skip-gram", skipgram_vectors),
]:
    if chosen_word in vectors:
        neighbors = vectors.most_similar(chosen_word, topn=5)
        print(name, "nearest to", chosen_word, ":", neighbors)

word_pairs = [
    ("free", "win"),
    ("good", "great"),
]

for first, second in word_pairs:
    for name, vectors in [
        ("CBOW", cbow_vectors),
        ("Skip-gram", skipgram_vectors),
    ]:
        if first in vectors and second in vectors:
            similarity = vectors.similarity(first, second)
            print(name, first, "vs", second, ":", round(float(similarity), 4))

# Calculate cosine similarity manually using CBOW.

first, second = "free", "win"

if first in cbow_vectors and second in cbow_vectors:
    vector1 = cbow_vectors[first]
    vector2 = cbow_vectors[second]

    dot_product = np.dot(vector1, vector2)
    vector_lengths = np.linalg.norm(vector1) * np.linalg.norm(vector2)

    manual_cosine = dot_product / vector_lengths
    model_cosine = cbow_vectors.similarity(first, second)

    print("\nManual cosine calculation:")
    print("Dot product:", round(float(dot_product), 4))
    print("Vector lengths:", round(float(vector_lengths), 4))
    print("Manual cosine:", round(float(manual_cosine), 4))
    print("Model cosine:", round(float(model_cosine), 4))

def average_vector(tokens, word_vectors):
    known_vectors = [
        word_vectors[token]
        for token in tokens
        if token in word_vectors
    ]

    if known_vectors:
        return np.mean(known_vectors, axis=0)

    return np.zeros(word_vectors.vector_size, dtype=np.float32)


train_vectors = np.vstack([
    average_vector(tokens, cbow_vectors)
    for tokens in train_tokens
])

test_vectors = np.vstack([
    average_vector(tokens, cbow_vectors)
    for tokens in test_tokens
])

no_known_words = sum(
    not any(token in cbow_vectors for token in tokens)
    for tokens in test_tokens
)

print("\n=== 5) BUILD MESSAGE VECTORS ===")
print("Training matrix:", train_vectors.shape)
print("Testing matrix:", test_vectors.shape)
print("Test messages with zero vectors:", no_known_words)


print("\n=== 6) TRAIN THREE CLASSIFIERS ===")


model1 = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)

model1.fit(train_vectors, train_labels)
pred1 = model1.predict(test_vectors)

print("Random Forest trained with:", len(model1.estimators_), "trees")


model2 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)

model2.fit(train_vectors, train_labels)
pred2 = model2.predict(test_vectors)

print("CBOW Logistic Regression trained.")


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
pred3 = model3.predict(tfidf_test)

print("TF-IDF Logistic Regression trained.")


def evaluate_model(labels, predictions):
    matrix = confusion_matrix(
        labels,
        predictions,
        labels=["ham", "spam"],
    )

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
        "False alarms": matrix[0, 1],
    }


print("\n=== 7) EVALUATE AND COMPARE ===")

comparison = {
    "CBOW + Random Forest": evaluate_model(test_labels, pred1),
    "CBOW + Logistic Regression": evaluate_model(test_labels, pred2),
    "TF-IDF + Logistic Regression": evaluate_model(test_labels, pred3),
}

results = pd.DataFrame.from_dict(comparison, orient="index")

print("\nModel comparison:")
print(results.round(4).to_string())

print("\nModel 2 Confusion Matrix:")
print("Rows: Actual ham, Actual spam")
print("Columns: Predicted ham, Predicted spam")
print(pd.DataFrame(
    confusion_matrix(test_labels, pred2, labels=["ham", "spam"]),
    index=["Actual ham", "Actual spam"],
    columns=["Predicted ham", "Predicted spam"],
))

print("\nModel 3 Confusion Matrix:")
print("Rows: Actual ham, Actual spam")
print("Columns: Predicted ham, Predicted spam")
print(pd.DataFrame(
    confusion_matrix(test_labels, pred3, labels=["ham", "spam"]),
    index=["Actual ham", "Actual spam"],
    columns=["Predicted ham", "Predicted spam"],
))


print("\n=== 8) ANALYZE MISTAKES ===")

mistakes = pd.DataFrame({
    "message": test_text,
    "actual": test_labels,
    "predicted": pred1,
})

missed_spam = mistakes[
    (mistakes["actual"] == "spam") &
    (mistakes["predicted"] == "ham")
]

false_alarms = mistakes[
    (mistakes["actual"] == "ham") &
    (mistakes["predicted"] == "spam")
]

print("\nMissed spam messages:")
for message in missed_spam["message"].head(5):
    print("-", message)

print("\nFalse alarm messages:")
for message in false_alarms["message"].head(5):
    print("-", message)

print("\n=== 9) EFFECT OF AVERAGING ===")

message1 = "free win today"
message2 = "today free win"

vector1 = average_vector(tokenize(message1), cbow_vectors)
vector2 = average_vector(tokenize(message2), cbow_vectors)

print("Message 1:", message1)
print("Mean vector 1:", vector1.round(3))

print("\nMessage 2:", message2)
print("Mean vector 2:", vector2.round(3))

print("\nDo both vectors match?", np.allclose(vector1, vector2))

print("\n=== 10) PREDICT NEW MESSAGES ===")

new_messages = [
    "Congratulations you won a free prize claim now",
    "Win cash today click here",
    "Hey are we meeting today",
    "I will call you when I arrive",
    "Your account received a free bonus claim now",
]

new_vectors = np.vstack([
    average_vector(tokenize(message), cbow_vectors)
    for message in new_messages
])

new_predictions = model1.predict(new_vectors)

for message, prediction in zip(new_messages, new_predictions):
    print(message, "->", prediction)
    