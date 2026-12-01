
# ============================================================
# ASSIGNMENT 5 - WORD EMBEDDINGS
# FILE: word_embeddings_practice.py
# ============================================================


# ============================================================
# IMPORTS
# ============================================================

import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

import nltk
from nltk.tokenize import word_tokenize

from gensim.models import Word2Vec

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# NLTK RESOURCES
# ============================================================

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


# ============================================================
# FILE PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "sms_spam_clean.csv"

RANDOM_STATE = 7

VECTOR_SIZE = 50
WINDOW = 3
MIN_COUNT = 2
EPOCHS = 20


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def preprocess_text(text):
    """
    Clean and tokenize an SMS message.
    """

    text = html.unescape(str(text))

    text = text.lower()

    tokens = word_tokenize(text)

    # Keep words and remove punctuation/numbers.
    tokens = [
        token
        for token in tokens
        if re.fullmatch(r"[a-z]+", token)
    ]

    return tokens


def average_word_vectors(tokens, model):
    """
    Average known Word2Vec vectors.
    Return a zero vector if no known words exist.
    """

    known_vectors = [
        model.wv[token]
        for token in tokens
        if token in model.wv
    ]

    if not known_vectors:
        return np.zeros(VECTOR_SIZE, dtype=np.float32)

    return np.mean(known_vectors, axis=0)


def print_section(number, title):
    """
    Print numbered task heading.
    """

    print("\n" + "=" * 65)
    print(f"{number}. {title}")
    print("=" * 65)


def calculate_metrics(y_true, y_pred):
    """
    Calculate classification metrics.
    """

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=["ham", "spam"]
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Spam Precision": precision_score(
            y_true, y_pred,
            pos_label="spam",
            zero_division=0
        ),

        "Spam Recall": recall_score(
            y_true, y_pred,
            pos_label="spam",
            zero_division=0
        ),

        "Spam F1": f1_score(
            y_true, y_pred,
            pos_label="spam",
            zero_division=0
        ),

        "False Alarms": fp
    }


def print_confusion_matrix(y_true, y_pred, model_name):
    """
    Print labeled confusion matrix.
    """

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=["ham", "spam"]
    )

    result = pd.DataFrame(
        cm,
        index=["Actual Ham", "Actual Spam"],
        columns=["Predicted Ham", "Predicted Spam"]
    )

    print(f"\n{model_name} - Confusion Matrix:")
    print(result)


# ============================================================
# TASK 1: EXPLORE AND SPLIT
# ============================================================

print_section(1, "EXPLORE AND SPLIT")


# Load dataset

df = pd.read_csv(DATA_PATH)

print("\nTotal Cleaned Messages:", len(df))

print("\nLabel Counts:")
print(df["label"].value_counts())


# Features and target

X = df["text"].astype(str)

y = df["label"].astype(str).str.lower()


# Stratified train/test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)


# Print split information

print("\nTraining Size:", len(X_train))
print("Testing Size:", len(X_test))

print("\nTraining Label Counts:")
print(y_train.value_counts())

print("\nTesting Label Counts:")
print(y_test.value_counts())

print(
    "\nTraining Spam Share:",
    round((y_train == "spam").mean() * 100, 2),
    "%"
)

print(
    "Testing Spam Share:",
    round((y_test == "spam").mean() * 100, 2),
    "%"
)


# ============================================================
# TASK 2: TOKENIZE
# ============================================================

print_section(2, "TOKENIZE")


# Apply preprocessing

train_tokens = [
    preprocess_text(message)
    for message in X_train
]

test_tokens = [
    preprocess_text(message)
    for message in X_test
]


# Show one message before and after preprocessing

sample_message = X_train.iloc[0]

print("\nOriginal Message:")
print(sample_message)

print("\nPreprocessed Tokens:")
print(preprocess_text(sample_message))

print("\nPreprocessing Rules:")
print("- Convert text to lowercase.")
print("- Decode HTML entities.")
print("- Tokenize using NLTK word_tokenize().")
print("- Remove punctuation and numbers.")
print("- Keep alphabetic words only.")


# ============================================================
# TASK 3: TRAIN CBOW AND SKIP-GRAM
# ============================================================

print_section(3, "TRAIN CBOW AND SKIP-GRAM")


# Train CBOW

cbow_model = Word2Vec(
    sentences=train_tokens,
    vector_size=VECTOR_SIZE,
    window=WINDOW,
    min_count=MIN_COUNT,
    workers=1,
    seed=RANDOM_STATE,
    epochs=EPOCHS,
    sg=0
)


# Train Skip-gram

skipgram_model = Word2Vec(
    sentences=train_tokens,
    vector_size=VECTOR_SIZE,
    window=WINDOW,
    min_count=MIN_COUNT,
    workers=1,
    seed=RANDOM_STATE,
    epochs=EPOCHS,
    sg=1
)


# Print vocabulary sizes

print("\nCBOW Vocabulary Size:")
print(len(cbow_model.wv))

print("\nSkip-gram Vocabulary Size:")
print(len(skipgram_model.wv))


# Choose a known word

preferred_words = ["free", "call", "win", "text", "mobile"]

inspection_word = next(
    (
        word for word in preferred_words
        if word in cbow_model.wv
        and word in skipgram_model.wv
    ),
    None
)

if inspection_word is None:
    inspection_word = next(
        (
            word for word in cbow_model.wv.index_to_key
            if word in skipgram_model.wv
        ),
        None
    )

if inspection_word is None:
    raise ValueError("No common word found in both vocabularies.")


print("\nSelected Word:", inspection_word)

print("\nCBOW - First Five Coordinates:")
print(cbow_model.wv[inspection_word][:5])

print("\nSkip-gram - First Five Coordinates:")
print(skipgram_model.wv[inspection_word][:5])


# ============================================================
# TASK 4: INSPECT THE EMBEDDINGS
# ============================================================

print_section(4, "INSPECT THE EMBEDDINGS")


# Nearest neighbors

print("\nSelected Word:", inspection_word)

print("\nCBOW - Five Nearest Neighbors:")

for word, similarity in cbow_model.wv.most_similar(
    inspection_word,
    topn=5
):
    print(word, round(similarity, 4))


print("\nSkip-gram - Five Nearest Neighbors:")

for word, similarity in skipgram_model.wv.most_similar(
    inspection_word,
    topn=5
):
    print(word, round(similarity, 4))


# Select two word pairs known by both models

candidate_pairs = [
    ("free", "win"),
    ("call", "text"),
    ("free", "call"),
    ("win", "prize"),
    ("mobile", "phone"),
    ("hello", "hi")
]

word_pairs = [
    pair
    for pair in candidate_pairs
    if all(
        word in cbow_model.wv
        and word in skipgram_model.wv
        for word in pair
    )
][:2]


# Ensure two pairs are available

if len(word_pairs) < 2:

    for word in cbow_model.wv.index_to_key:

        for other_word in cbow_model.wv.index_to_key:

            pair = (word, other_word)

            if (
                word != other_word
                and word in skipgram_model.wv
                and other_word in skipgram_model.wv
                and pair not in word_pairs
            ):

                word_pairs.append(pair)

            if len(word_pairs) == 2:
                break

        if len(word_pairs) == 2:
            break


if len(word_pairs) < 2:
    raise ValueError("Not enough common words for two pairs.")


print("\nCosine Similarity Comparison:")

for word1, word2 in word_pairs:

    cbow_similarity = cbow_model.wv.similarity(
        word1, word2
    )

    skipgram_similarity = skipgram_model.wv.similarity(
        word1, word2
    )

    print(f"\nPair: {word1} - {word2}")

    print("CBOW:", round(cbow_similarity, 4))

    print("Skip-gram:", round(skipgram_similarity, 4))


# Manual cosine similarity calculation

word1, word2 = word_pairs[0]

vector_a = cbow_model.wv[word1]

vector_b = cbow_model.wv[word2]

dot_product = np.dot(vector_a, vector_b)

length_a = np.linalg.norm(vector_a)

length_b = np.linalg.norm(vector_b)

manual_cosine = dot_product / (length_a * length_b)

model_cosine = cbow_model.wv.similarity(
    word1, word2
)


print("\nManual Cosine Similarity Calculation:")

print(f"Word A: {word1}")
print(f"Word B: {word2}")

print("Dot Product:", dot_product)

print("Length A:", length_a)

print("Length B:", length_b)

print("Manual Cosine:", manual_cosine)

print("Model Cosine:", model_cosine)

print(
    "Values Match:",
    np.isclose(manual_cosine, model_cosine)
)


# ============================================================
# TASK 5: BUILD MESSAGE VECTORS
# ============================================================

print_section(5, "BUILD MESSAGE VECTORS")


# Average CBOW word vectors

X_train_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in train_tokens
])

X_test_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in test_tokens
])


print("\nTraining Vector Matrix Shape:")
print(X_train_vectors.shape)

print("\nTesting Vector Matrix Shape:")
print(X_test_vectors.shape)


# Count test messages with zero vectors

zero_vector_count = np.sum(
    np.all(X_test_vectors == 0, axis=1)
)

print("\nTest Messages with Zero Vectors:")
print(zero_vector_count)


# ============================================================
# TASK 6: TRAIN THREE CLASSIFIERS
# ============================================================

print_section(6, "TRAIN THREE CLASSIFIERS")


# Model 1: Mean CBOW + Random Forest

model1 = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model1.fit(
    X_train_vectors,
    y_train
)


# Model 2: Mean CBOW + Logistic Regression

model2 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model2.fit(
    X_train_vectors,
    y_train
)


# Model 3: TF-IDF + Logistic Regression

tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)


# Fit TF-IDF on training messages only

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

X_test_tfidf = tfidf_vectorizer.transform(X_test)


model3 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model3.fit(
    X_train_tfidf,
    y_train
)


print("\nModel 1: CBOW + Random Forest - Trained")

print("Model 2: CBOW + Logistic Regression - Trained")

print("Model 3: TF-IDF + Logistic Regression - Trained")


# ============================================================
# TASK 7: EVALUATE AND COMPARE
# ============================================================

print_section(7, "EVALUATE AND COMPARE")


# Generate predictions

pred1 = model1.predict(X_test_vectors)

pred2 = model2.predict(X_test_vectors)

pred3 = model3.predict(X_test_tfidf)


# Calculate metrics

results = {

    "CBOW + Random Forest":
        calculate_metrics(y_test, pred1),

    "CBOW + Logistic Regression":
        calculate_metrics(y_test, pred2),

    "TF-IDF + Logistic Regression":
        calculate_metrics(y_test, pred3)
}


# Print comparison table

results_df = pd.DataFrame(results).T

print("\nModel Comparison:")

print(results_df.round(4))


# Confusion matrices

print_confusion_matrix(
    y_test,
    pred2,
    "Model 2: CBOW + Logistic Regression"
)

print_confusion_matrix(
    y_test,
    pred3,
    "Model 3: TF-IDF + Logistic Regression"
)


# ============================================================
# TASK 8: ANALYZE MISTAKES
# ============================================================

print_section(8, "ANALYZE MISTAKES")


# Missed spam messages (False Negatives)

missed_spam = (
    (y_test.to_numpy() == "spam")
    & (pred1 == "ham")
)

missed_indices = np.where(missed_spam)[0][:5]


print("\nMissed Spam Messages:")

if len(missed_indices) == 0:

    print("No missed spam messages.")

else:

    for index in missed_indices:

        print("\nMessage:")
        print(X_test.iloc[index])

        print("Actual: spam")
        print("Predicted:", pred1[index])


# False alarms (False Positives)

false_alarm = (
    (y_test.to_numpy() == "ham")
    & (pred1 == "spam")
)

false_alarm_indices = np.where(false_alarm)[0][:5]


print("\nFalse Alarm Messages:")

if len(false_alarm_indices) == 0:

    print("No false alarms.")

else:

    for index in false_alarm_indices:

        print("\nMessage:")
        print(X_test.iloc[index])

        print("Actual: ham")
        print("Predicted:", pred1[index])


# ============================================================
# TASK 9: INSPECT THE EFFECT OF AVERAGING
# ============================================================

print_section(9, "INSPECT THE EFFECT OF AVERAGING")


# Two messages with the same known words in different orders

message1 = "free win prize"

message2 = "prize free win"


tokens1 = preprocess_text(message1)

tokens2 = preprocess_text(message2)


vector1 = average_word_vectors(
    tokens1,
    cbow_model
)

vector2 = average_word_vectors(
    tokens2,
    cbow_model
)


print("\nMessage 1:")
print(message1)

print("\nMessage 2:")
print(message2)


print("\nMessage 1 Mean Vector:")
print(vector1)

print("\nMessage 2 Mean Vector:")
print(vector2)


print("\nDo Both Vectors Match?")

print(np.allclose(vector1, vector2))


# ============================================================
# TASK 10: PREDICT NEW MESSAGES
# ============================================================

print_section(10, "PREDICT NEW MESSAGES")


# Five new example SMS messages

new_messages = [

    "Congratulations you have won a free prize",

    "URGENT claim your reward today",

    "Win a free gift now",

    "Hello how are you today",

    "I will see you tomorrow"

]


# Apply the same preprocessing

new_tokens = [
    preprocess_text(message)
    for message in new_messages
]


# Build vectors using the fitted CBOW model

new_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in new_tokens
])


# Predict using Model 1

new_predictions = model1.predict(new_vectors)


# Print predictions

print("\nNew Message Predictions:")

for message, prediction in zip(
    new_messages,
    new_predictions
):

    print("\nMessage:")
    print(message)

    print("Predicted Label:", prediction.upper())


# ============================================================
# END OF ASSIGNMENT 5
# ============================================================

