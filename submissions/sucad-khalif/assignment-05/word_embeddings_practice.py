
import re
import numpy as np
import pandas as pd

from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 7


# -----------------------------------------
# 1. EXPLORE AND SPLIT
# -----------------------------------------

print("\n=== 1) EXPLORE AND SPLIT ===")

df = pd.read_csv(DATA_PATH)

print("Total cleaned messages:", len(df))
print("\nLabel counts:")
print(df["label"].value_counts())

train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

train_spam_share = (train_labels == "spam").mean()
test_spam_share = (test_labels == "spam").mean()

print("\nTraining messages:", len(train_text))
print("Training spam share:", round(train_spam_share, 3))

print("\nTesting messages:", len(test_text))
print("Testing spam share:", round(test_spam_share, 3))

print(
    "\nStratification preserves approximately the same "
    "spam and ham proportions in both sets."
)


# -----------------------------------------
# 2. TOKENIZE
# -----------------------------------------

print("\n=== 2) TOKENIZE ===")


def tokenize(message):
    tokens = word_tokenize(message.lower())

    return [
        token for token in tokens
        if re.match(r"\w", token)
    ]


example_message = "Claim your FREE prize now!"

print("Original message:", example_message)
print("Lowercase message:", example_message.lower())
print("NLTK tokens:", word_tokenize(example_message.lower()))
print("Processed tokens:", tokenize(example_message))

train_tokens = [
    tokenize(message) for message in train_text
]

test_tokens = [
    tokenize(message) for message in test_text
]

print("\nPreprocessing converts text to lowercase")
print("and removes punctuation-only tokens.")


# -----------------------------------------
# 3. TRAIN CBOW AND SKIP-GRAM
# -----------------------------------------

print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")

cbow_model = Word2Vec(
    train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,
    epochs=20,
    workers=1,
    seed=RANDOM_STATE
)

skipgram_model = Word2Vec(
    train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=1,
    epochs=20,
    workers=1,
    seed=RANDOM_STATE
)

cbow_vectors = cbow_model.wv
skipgram_vectors = skipgram_model.wv

print("CBOW vocabulary size:", len(cbow_vectors))
print("Skip-gram vocabulary size:", len(skipgram_vectors))

# Choose a word known to both models
common_words = set(cbow_vectors.key_to_index).intersection(
    skipgram_vectors.key_to_index
)

chosen_word = (
    "free" if "free" in common_words
    else max(common_words, key=lambda w: cbow_vectors.get_vecattr(w, "count"))
)

print("\nChosen word:", chosen_word)

print(
    "CBOW first five coordinates:",
    cbow_vectors[chosen_word][:5].round(3)
)

print(
    "Skip-gram first five coordinates:",
    skipgram_vectors[chosen_word][:5].round(3)
)


# -----------------------------------------
# 4. INSPECT THE EMBEDDINGS
# -----------------------------------------

print("\n=== 4) INSPECT THE EMBEDDINGS ===")

print("\nCBOW nearest neighbors:")
print(cbow_vectors.most_similar(chosen_word, topn=5))

print("\nSkip-gram nearest neighbors:")
print(skipgram_vectors.most_similar(chosen_word, topn=5))

candidate_pairs = [
    ("good", "great"),
    ("free", "win"),
    ("home", "house"),
    ("claim", "prize"),
    ("call", "text")
]

known_pairs = [
    pair for pair in candidate_pairs
    if pair[0] in common_words and pair[1] in common_words
]

if len(known_pairs) < 2:
    raise ValueError(
        "Not enough known candidate word pairs. "
        "Inspect the vocabulary and choose two known pairs."
    )

for first, second in known_pairs[:2]:
    cbow_score = cbow_vectors.similarity(first, second)
    skipgram_score = skipgram_vectors.similarity(first, second)

    print(
        f"\n{first} vs {second}:"
    )
    print("CBOW cosine similarity:", round(float(cbow_score), 4))
    print("Skip-gram cosine similarity:", round(float(skipgram_score), 4))


# Calculate cosine similarity manually for the first pair
first, second = known_pairs[0]

a = cbow_vectors[first]
b = cbow_vectors[second]

dot_product = np.dot(a, b)
length_a = np.linalg.norm(a)
length_b = np.linalg.norm(b)

manual_cosine = dot_product / (length_a * length_b)
model_cosine = cbow_vectors.similarity(first, second)

print("\nManual cosine similarity calculation:")
print("Dot product:", round(float(dot_product), 4))
print("Length of first vector:", round(float(length_a), 4))
print("Length of second vector:", round(float(length_b), 4))
print("Manual cosine:", round(float(manual_cosine), 4))
print("Word2Vec cosine:", round(float(model_cosine), 4))
print("Values match:", np.isclose(manual_cosine, model_cosine))


# -----------------------------------------
# 5. BUILD MESSAGE VECTORS
# -----------------------------------------

print("\n=== 5) BUILD MESSAGE VECTORS ===")


def average_vector(tokens, word_vectors):
    known_vectors = [
        word_vectors[token]
        for token in tokens
        if token in word_vectors
    ]

    if known_vectors:
        return np.mean(known_vectors, axis=0)

    return np.zeros(
        word_vectors.vector_size,
        dtype=np.float32
    )


train_vectors = np.vstack([
    average_vector(tokens, cbow_vectors)
    for tokens in train_tokens
])

test_vectors = np.vstack([
    average_vector(tokens, cbow_vectors)
    for tokens in test_tokens
])

print("Training matrix shape:", train_vectors.shape)
print("Testing matrix shape:", test_vectors.shape)

zero_vector_count = sum(
    not any(token in cbow_vectors for token in tokens)
    for tokens in test_tokens
)

print(
    "Test messages with zero vectors:",
    zero_vector_count
)


# -----------------------------------------
# 6. TRAIN THREE MODELS
# -----------------------------------------

print("\n=== 6) TRAIN THREE MODELS ===")

# Model 1: Word2Vec + Random Forest

rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

rf_model.fit(train_vectors, train_labels)
rf_predictions = rf_model.predict(test_vectors)

print("Model 1: Word2Vec + Random Forest trained.")
print("Trees:", len(rf_model.estimators_))


# Model 2: Word2Vec + Logistic Regression

word2vec_lr = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

word2vec_lr.fit(train_vectors, train_labels)
word2vec_lr_predictions = word2vec_lr.predict(test_vectors)

print("Model 2: Word2Vec + Logistic Regression trained.")


# Model 3: TF-IDF + Logistic Regression

tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_train = tfidf.fit_transform(train_text)
tfidf_test = tfidf.transform(test_text)

tfidf_lr = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

tfidf_lr.fit(tfidf_train, train_labels)
tfidf_predictions = tfidf_lr.predict(tfidf_test)

print("Model 3: TF-IDF + Logistic Regression trained.")


# -----------------------------------------
# 7. EVALUATE AND COMPARE
# -----------------------------------------

print("\n=== 7) EVALUATE AND COMPARE ===")


def evaluate_model(labels, predictions):
    matrix = confusion_matrix(
        labels,
        predictions,
        labels=["spam", "ham"]
    )

    return {
        "Accuracy": accuracy_score(labels, predictions),
        "Spam Precision": precision_score(
            labels, predictions,
            pos_label="spam",
            zero_division=0
        ),
        "Spam Recall": recall_score(
            labels, predictions,
            pos_label="spam",
            zero_division=0
        ),
        "Spam F1": f1_score(
            labels, predictions,
            pos_label="spam",
            zero_division=0
        ),
        "False Alarms": matrix[1, 0]
    }


results = {
    "Word2Vec + Random Forest": evaluate_model(
        test_labels, rf_predictions
    ),
    "Word2Vec + Logistic Regression": evaluate_model(
        test_labels, word2vec_lr_predictions
    ),
    "TF-IDF + Logistic Regression": evaluate_model(
        test_labels, tfidf_predictions
    )
}

results_df = pd.DataFrame.from_dict(
    results,
    orient="index"
)

print("\nModel comparison:")
print(results_df.round(3).to_string())


# Confusion matrices for models 2 and 3

print("\nModel 2 Confusion Matrix:")
print("Rows: Actual [spam, ham]")
print("Columns: Predicted [spam, ham]")

print(
    confusion_matrix(
        test_labels,
        word2vec_lr_predictions,
        labels=["spam", "ham"]
    )
)


print("\nModel 3 Confusion Matrix:")
print("Rows: Actual [spam, ham]")
print("Columns: Predicted [spam, ham]")

print(
    confusion_matrix(
        test_labels,
        tfidf_predictions,
        labels=["spam", "ham"]
    )
)


# -----------------------------------------
# 8. ANALYZE MISTAKES
# -----------------------------------------

print("\n=== 8) ANALYZE MISTAKES ===")

mistakes = pd.DataFrame({
    "message": test_text.values,
    "actual": test_labels.values,
    "predicted": rf_predictions
})

missed_spam = mistakes[
    (mistakes["actual"] == "spam") &
    (mistakes["predicted"] == "ham")
]

false_alarms = mistakes[
    (mistakes["actual"] == "ham") &
    (mistakes["predicted"] == "spam")
]

print("\nMissed spam messages (up to 5):")

if len(missed_spam) == 0:
    print("No missed spam messages.")
else:
    for message in missed_spam["message"].head(5):
        print("-", message)


print("\nFalse alarms (up to 5):")

if len(false_alarms) == 0:
    print("No false alarms.")
else:
    for message in false_alarms["message"].head(5):
        print("-", message)


# -----------------------------------------
# 9. INSPECT THE EFFECT OF AVERAGING
# -----------------------------------------

print("\n=== 9) INSPECT THE EFFECT OF AVERAGING ===")

known_tokens = [
    word for word in ("free", "prize", "claim")
    if word in cbow_vectors
]

if len(known_tokens) < 2:
    known_tokens = list(cbow_vectors.key_to_index)[:2]

message_one = " ".join(known_tokens)
message_two = " ".join(reversed(known_tokens))

tokens_one = tokenize(message_one)
tokens_two = tokenize(message_two)

vector_one = average_vector(tokens_one, cbow_vectors)
vector_two = average_vector(tokens_two, cbow_vectors)

print("Message 1:", message_one)
print("Message 2:", message_two)

print("\nMean vector 1:", vector_one.round(3))
print("Mean vector 2:", vector_two.round(3))

print(
    "Vectors match:",
    np.allclose(vector_one, vector_two)
)


# -----------------------------------------
# 10. PREDICT NEW MESSAGES
# -----------------------------------------

print("\n=== 10) PREDICT NEW MESSAGES ===")

new_messages = [
    "Congratulations! You have won a free prize. Claim now!",
    "URGENT! Call now to receive your cash reward!",
    "You have been selected for a free gift. Reply WIN!",
    "Hey, are we still meeting for lunch today?",
    "I will call you when I arrive home."
]

new_vectors = np.vstack([
    average_vector(tokenize(message), cbow_vectors)
    for message in new_messages
])

new_predictions = rf_model.predict(new_vectors)

for message, prediction in zip(
    new_messages,
    new_predictions
):
    print("\nMessage:", message)
    print("Prediction:", prediction)

print("\n=== END OF WORD EMBEDDINGS PRACTICE ===")
