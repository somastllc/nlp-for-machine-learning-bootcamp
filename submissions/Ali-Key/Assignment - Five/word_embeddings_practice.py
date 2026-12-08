# Assignment 5 — Word Embeddings - Practical
# SMS Spam Classification with Word2Vec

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

DATA_PATH = "./dataset/clean_sms_spam.csv"
RANDOM_STATE = 7


# --------------------------------
# 1) EXPLORE DATA AND CREATE TRAIN/TEST SPLIT
#
# Load the cleaned SMS dataset.
# Use stratification to preserve the spam/ham proportions
# in both training and testing sets.
# --------------------------------

df = pd.read_csv(DATA_PATH)

train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["label"],
)

print("\n=== 1) EXPLORE DATA AND CREATE TRAIN/TEST SPLIT ===")

print("Total cleaned messages:", len(df))
print("Train/test split: 80% training, 20% testing")
print("Random state:", RANDOM_STATE)

print("\nLabel counts:")
print(df["label"].value_counts())

print("\nTraining messages:", len(train_text))
print("Training spam:", (train_labels == "spam").sum())
print("Training ham:", (train_labels == "ham").sum())
print("Training spam share:", round((train_labels == "spam").mean(), 3))

print("\nTesting messages:", len(test_text))
print("Testing spam:", (test_labels == "spam").sum())
print("Testing ham:", (test_labels == "ham").sum())
print("Testing spam share:", round((test_labels == "spam").mean(), 3))


# --------------------------------
# 2) TOKENIZE SMS MESSAGES
#
# Convert messages to lowercase.
# Use NLTK word_tokenize() to separate words and punctuation.
# Remove punctuation and keep word characters.
# Tokenize training and testing messages separately.
# --------------------------------


def tokenize(message):
    tokens = word_tokenize(message.lower())

    return [token for token in tokens if re.match(r"\w", token)]


train_tokens = [tokenize(message) for message in train_text]
test_tokens = [tokenize(message) for message in test_text]

example_message = "Claim your FREE prize now!"

print("\n=== 2) TOKENIZE SMS MESSAGES ===")

print("Original message:", example_message)
print("Lowercase message:", example_message.lower())
print("NLTK tokens:", word_tokenize(example_message.lower()))
print("After preprocessing:", tokenize(example_message))

print("\nTraining messages tokenized:", len(train_tokens))
print("Testing messages tokenized:", len(test_tokens))


# --------------------------------
# 3) TRAIN CBOW AND SKIP-GRAM
#
# Train two Word2Vec models using the same training tokens.
#
# CBOW (sg=0) predicts a target word from surrounding words.
# Skip-gram (sg=1) predicts surrounding words from a target word.
#
# Use identical settings to compare the two approaches.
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

skipgram_model = Word2Vec(
    sentences=train_tokens,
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

# Choose a word available in both vocabularies.
common_words = sorted(
    set(cbow_vectors.index_to_key) & set(skipgram_vectors.index_to_key)
)

if not common_words:
    raise ValueError("No common words found in the two Word2Vec models.")

inspection_word = "free" if "free" in common_words else common_words[0]

print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")

print("CBOW vocabulary size:", len(cbow_vectors))
print("Skip-gram vocabulary size:", len(skipgram_vectors))

print("Vector dimensions:", cbow_model.vector_size)
print("Training epochs:", 20)
print("Window size:", 3)
print("Minimum word count:", 2)

print("\nInspection word:", inspection_word)

print(
    "CBOW first five coordinates:",
    cbow_vectors[inspection_word][:5].round(3),
)

print(
    "Skip-gram first five coordinates:",
    skipgram_vectors[inspection_word][:5].round(3),
)


# --------------------------------
# 4) INSPECT THE WORD EMBEDDINGS
#
# Print five nearest neighbors for the selected word.
# Compare cosine similarities for two pairs of words.
# Calculate one cosine similarity manually using the
# dot product and vector lengths.
# --------------------------------

print("\n=== 4) INSPECT THE WORD EMBEDDINGS ===")

print("\nCBOW nearest neighbors of", inspection_word, ":")

for word, similarity in cbow_vectors.most_similar(inspection_word, topn=5):
    print(word, ":", round(float(similarity), 3))


print("\nSkip-gram nearest neighbors of", inspection_word, ":")

for word, similarity in skipgram_vectors.most_similar(inspection_word, topn=5):
    print(word, ":", round(float(similarity), 3))


# Select two pairs that both models know.
candidate_pairs = [
    ("good", "great"),
    ("free", "win"),
    ("good", "bad"),
    ("home", "house"),
    ("call", "phone"),
    ("claim", "prize"),
]

known_pairs = [
    (first, second)
    for first, second in candidate_pairs
    if first in common_words and second in common_words
]

# If the suggested words are unavailable, use other known words.
if len(known_pairs) < 2:
    for first in common_words:
        for second in common_words:
            if first != second and (first, second) not in known_pairs:
                known_pairs.append((first, second))

            if len(known_pairs) >= 2:
                break

        if len(known_pairs) >= 2:
            break

if len(known_pairs) < 2:
    raise ValueError("Not enough common words to compare similarities.")


print("\nCosine similarity comparisons:")

for first, second in known_pairs[:2]:

    cbow_similarity = cbow_vectors.similarity(first, second)
    skipgram_similarity = skipgram_vectors.similarity(first, second)

    print(
        first,
        "vs",
        second,
        "| CBOW:",
        round(float(cbow_similarity), 3),
        "| Skip-gram:",
        round(float(skipgram_similarity), 3),
    )


# Manual cosine similarity calculation using the first pair.
first, second = known_pairs[0]

vector_a = cbow_vectors[first]
vector_b = cbow_vectors[second]

dot_product = np.dot(vector_a, vector_b)

length_a = np.linalg.norm(vector_a)
length_b = np.linalg.norm(vector_b)

manual_cosine = dot_product / (length_a * length_b)

model_cosine = cbow_vectors.similarity(first, second)

print("\nManual cosine similarity calculation:")
print("Word 1:", first)
print("Word 2:", second)
print("Dot product:", round(float(dot_product), 4))
print("Length of vector A:", round(float(length_a), 4))
print("Length of vector B:", round(float(length_b), 4))
print("Manual cosine similarity:", round(float(manual_cosine), 4))
print("Model cosine similarity:", round(float(model_cosine), 4))
print(
    "Calculation matches:",
    np.isclose(manual_cosine, model_cosine),
)


# --------------------------------
# 5) BUILD MEAN MESSAGE VECTORS
#
# Average the known CBOW word vectors for each SMS.
# Every message receives one 50-dimensional vector.
#
# Unknown words are ignored.
# If all words are unknown, return a zero vector.
# --------------------------------


def average_vector(tokens, word_vectors):

    known_vectors = [word_vectors[token] for token in tokens if token in word_vectors]

    if known_vectors:
        return np.mean(known_vectors, axis=0)

    return np.zeros(
        word_vectors.vector_size,
        dtype=np.float32,
    )


train_vectors = np.vstack(
    [average_vector(tokens, cbow_vectors) for tokens in train_tokens]
)

test_vectors = np.vstack(
    [average_vector(tokens, cbow_vectors) for tokens in test_tokens]
)

no_known_words = sum(
    not any(token in cbow_vectors for token in tokens) for tokens in test_tokens
)

print("\n=== 5) BUILD MEAN MESSAGE VECTORS ===")

print("Training matrix shape:", train_vectors.shape)
print("Testing matrix shape:", test_vectors.shape)

print(
    "First five values of the first training message:",
    train_vectors[0, :5].round(3),
)

print(
    "Test messages with no known words:",
    no_known_words,
)


# --------------------------------
# 6) TRAIN THREE CLASSIFICATION MODELS
#
# Model 1: Mean CBOW vectors + Random Forest.
# Model 2: Mean CBOW vectors + Logistic Regression.
# Model 3: TF-IDF + Logistic Regression.
#
# Use balanced class weights and random_state=7
# for all classifiers.
# --------------------------------

# Model 1: CBOW + Random Forest

model_1 = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)

model_1.fit(train_vectors, train_labels)

model_1_predictions = model_1.predict(test_vectors)


# Model 2: CBOW + Logistic Regression

model_2 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)

model_2.fit(train_vectors, train_labels)

model_2_predictions = model_2.predict(test_vectors)


# Model 3: TF-IDF + Logistic Regression
#
# Fit TF-IDF using training messages only.
# Transform the test messages using the fitted vectorizer.

tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
)

tfidf_train = tfidf.fit_transform(train_text)
tfidf_test = tfidf.transform(test_text)

model_3 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)

model_3.fit(tfidf_train, train_labels)

model_3_predictions = model_3.predict(tfidf_test)


print("\n=== 6) TRAIN THREE CLASSIFICATION MODELS ===")

print("Model 1: CBOW + Random Forest")
print("Trees trained:", len(model_1.estimators_))

print("\nModel 2: CBOW + Logistic Regression")
print("Maximum iterations:", model_2.max_iter)

print("\nModel 3: TF-IDF + Logistic Regression")
print("Maximum iterations:", model_3.max_iter)
print("TF-IDF training matrix:", tfidf_train.shape)
print("TF-IDF testing matrix:", tfidf_test.shape)


# --------------------------------
# 7) EVALUATE AND COMPARE THE MODELS
#
# Calculate accuracy, spam precision, spam recall,
# spam F1-score, and false alarms.
#
# Print confusion matrices for models 2 and 3.
# --------------------------------


def evaluate_model(labels, predictions):

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=["spam", "ham"],
    )

    return {
        "Accuracy": accuracy_score(labels, predictions),
        "Spam precision": precision_score(
            labels,
            predictions,
            pos_label="spam",
            zero_division=0,
        ),
        "Spam recall": recall_score(
            labels,
            predictions,
            pos_label="spam",
            zero_division=0,
        ),
        "Spam F1": f1_score(
            labels,
            predictions,
            pos_label="spam",
            zero_division=0,
        ),
        "False alarms": matrix[1, 0],
    }


results = {
    "CBOW + Random Forest": evaluate_model(
        test_labels,
        model_1_predictions,
    ),
    "CBOW + Logistic Regression": evaluate_model(
        test_labels,
        model_2_predictions,
    ),
    "TF-IDF + Logistic Regression": evaluate_model(
        test_labels,
        model_3_predictions,
    ),
}

comparison = pd.DataFrame.from_dict(
    results,
    orient="index",
)

print("\n=== 7) EVALUATE AND COMPARE THE MODELS ===")

print("\nModel comparison:")
print(comparison.round(3).to_string())


# Confusion matrix for Model 2.

matrix_2 = confusion_matrix(
    test_labels,
    model_2_predictions,
    labels=["spam", "ham"],
)

print("\nModel 2: CBOW + Logistic Regression")
print("Rows = Actual | Columns = Predicted")

print(
    pd.DataFrame(
        matrix_2,
        index=["Actual: spam", "Actual: ham"],
        columns=["Pred: spam", "Pred: ham"],
    )
)


# Confusion matrix for Model 3.

matrix_3 = confusion_matrix(
    test_labels,
    model_3_predictions,
    labels=["spam", "ham"],
)

print("\nModel 3: TF-IDF + Logistic Regression")
print("Rows = Actual | Columns = Predicted")

print(
    pd.DataFrame(
        matrix_3,
        index=["Actual: spam", "Actual: ham"],
        columns=["Pred: spam", "Pred: ham"],
    )
)


print("\nRepresentation comparison:")
print(
    "CBOW + Logistic Regression spam F1:",
    round(results["CBOW + Logistic Regression"]["Spam F1"], 3),
)

print(
    "TF-IDF + Logistic Regression spam F1:",
    round(results["TF-IDF + Logistic Regression"]["Spam F1"], 3),
)


# --------------------------------
# 8) ANALYZE CLASSIFICATION MISTAKES
#
# Use Model 1 to identify:
# - Missed spam: actual spam predicted as ham.
# - False alarms: actual ham predicted as spam.
#
# Print up to five examples from each group.
# --------------------------------

print("\n=== 8) ANALYZE CLASSIFICATION MISTAKES ===")

missed_spam = [
    message
    for message, actual, predicted in zip(
        test_text,
        test_labels,
        model_1_predictions,
    )
    if actual == "spam" and predicted == "ham"
]

false_alarms = [
    message
    for message, actual, predicted in zip(
        test_text,
        test_labels,
        model_1_predictions,
    )
    if actual == "ham" and predicted == "spam"
]


print("\nMissed spam messages:")
if missed_spam:
    for index, message in enumerate(missed_spam[:5], start=1):
        print(f"{index}. {message}")
else:
    print("No missed spam messages.")


print("\nFalse alarm messages:")
if false_alarms:
    for index, message in enumerate(false_alarms[:5], start=1):
        print(f"{index}. {message}")
else:
    print("No false alarms.")

print("\nTotal missed spam:", len(missed_spam))
print("Total false alarms:", len(false_alarms))


# --------------------------------
# 9) INSPECT THE EFFECT OF AVERAGING
#
# Create two messages containing the same known words
# in different orders.
#
# Their mean vectors should be equal because averaging
# does not preserve word order.
# --------------------------------

print("\n=== 9) INSPECT THE EFFECT OF AVERAGING ===")

# Use three known words so the experiment works even if
# some of the suggested words are absent from the vocabulary.

preferred_words = ["free", "win", "now"]

experiment_words = [word for word in preferred_words if word in cbow_vectors]

if len(experiment_words) < 3:
    experiment_words = cbow_vectors.index_to_key[:3]

if len(experiment_words) < 3:
    raise ValueError("Not enough words for the averaging experiment.")

message_1 = " ".join(experiment_words)
message_2 = " ".join(reversed(experiment_words))

vector_1 = average_vector(
    tokenize(message_1),
    cbow_vectors,
)

vector_2 = average_vector(
    tokenize(message_2),
    cbow_vectors,
)

print("Message 1:", message_1)
print("Message 2:", message_2)

print("\nMessage 1 mean vector:")
print(vector_1.round(3))

print("\nMessage 2 mean vector:")
print(vector_2.round(3))

print(
    "\nDo the two mean vectors match?",
    np.allclose(vector_1, vector_2),
)


# --------------------------------
# 10) PREDICT FIVE NEW MESSAGES
#
# Write five new SMS messages:
# At least two spam and two ham examples.
#
# Use the same tokenizer and fitted CBOW word vectors.
# Predict their labels using Model 1.
# --------------------------------

print("\n=== 10) PREDICT FIVE NEW MESSAGES ===")

new_messages = [
    "Hey, are we still meeting tonight?",
    "Congratulations! You have won a free prize. Claim now!",
    "Please call me when you arrive home.",
    "URGENT! You have won a cash reward. Text WIN now!",
    "I will send you the meeting details tomorrow.",
]

new_message_vectors = np.vstack(
    [
        average_vector(
            tokenize(message),
            cbow_vectors,
        )
        for message in new_messages
    ]
)

new_predictions = model_1.predict(new_message_vectors)

for index, (message, prediction) in enumerate(
    zip(new_messages, new_predictions),
    start=1,
):
    print(f"{index}. {message}")
    print("   Predicted label:", prediction)


print("\n=== PRACTICAL COMPLETED ===")
