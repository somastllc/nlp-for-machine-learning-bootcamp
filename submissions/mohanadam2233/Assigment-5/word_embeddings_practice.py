
# ============================================================
# PART B - WORD EMBEDDINGS PRACTICE
# SMS SPAM CLASSIFICATION
# ============================================================

import re
import numpy as np
import pandas as pd
import nltk

from collections import Counter
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

DATA_PATH = "dataset/clean_sms_spam.csv"
RANDOM_STATE = 7

np.random.seed(RANDOM_STATE)

# Download NLTK tokenizer resources if they are missing.
for resource in ["punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


# ------------------------------------------------------------
# HELPER 1: TOKENIZATION
# ------------------------------------------------------------

def tokenize(message):
    """
    Convert a message to lowercase words.
    Keep words and numbers, but remove punctuation-only tokens.
    """

    tokens = word_tokenize(str(message).lower())

    return [
        token for token in tokens
        if re.search(r"\w", token)
    ]


# ------------------------------------------------------------
# HELPER 2: AVERAGE WORD VECTORS
# ------------------------------------------------------------

def average_vector(tokens, word_vectors):
    """
    Average the vectors of words known by Word2Vec.

    If no words are known, return a zero vector.
    """

    known_vectors = [
        word_vectors[word]
        for word in tokens
        if word in word_vectors
    ]

    if len(known_vectors) == 0:
        return np.zeros(word_vectors.vector_size, dtype=np.float32)

    return np.mean(known_vectors, axis=0)


# ------------------------------------------------------------
# HELPER 3: EVALUATION METRICS
# ------------------------------------------------------------

def evaluate_model(y_true, predictions):

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=["spam", "ham"]
    )

    return {
        "Accuracy": accuracy_score(y_true, predictions),

        "Spam Precision": precision_score(
            y_true, predictions,
            pos_label="spam",
            zero_division=0
        ),

        "Spam Recall": recall_score(
            y_true, predictions,
            pos_label="spam",
            zero_division=0
        ),

        "Spam F1": f1_score(
            y_true, predictions,
            pos_label="spam",
            zero_division=0
        ),

        "False Alarms": matrix[1, 0]
    }


# ============================================================
# 1. EXPLORE DATA AND SPLIT
# ============================================================

print("\n" + "=" * 60)
print("1. EXPLORE DATA AND SPLIT")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

# Check the required columns.
required_columns = {"text", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        "The CSV must contain 'text' and 'label' columns."
    )

# Remove missing records and normalize labels.
df = df.dropna(subset=["text", "label"]).copy()

df["text"] = df["text"].astype(str)
df["label"] = df["label"].astype(str).str.strip().str.lower()

# Keep only the two expected classes.
df = df[df["label"].isin(["ham", "spam"])].copy()

if df.empty:
    raise ValueError("No valid SMS records were found.")

print("Total cleaned messages:", len(df))

print("\nLabel counts:")
print(df["label"].value_counts())

# One stratified split, reused for every model.
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

print("\nTraining messages:", len(X_train))
print("Training spam share:", round((y_train == "spam").mean() * 100, 2), "%")

print("\nTesting messages:", len(X_test))
print("Testing spam share:", round((y_test == "spam").mean() * 100, 2), "%")

print("\nExplanation:")
print("Stratification keeps the spam and ham proportions")
print("approximately the same in training and testing data.")


# ============================================================
# 2. TOKENIZE MESSAGES
# ============================================================

print("\n" + "=" * 60)
print("2. TOKENIZE MESSAGES")
print("=" * 60)

train_tokens = [tokenize(message) for message in X_train]
test_tokens = [tokenize(message) for message in X_test]

example_message = X_train.iloc[0]

print("Original message:")
print(example_message)

print("\nAfter preprocessing:")
print(tokenize(example_message))

print("\nExplanation:")
print("Lowercase makes words such as FREE and free identical.")
print("NLTK separates words and punctuation.")
print("The filter removes punctuation-only tokens.")
print("Numbers and words containing numbers are retained.")


# ============================================================
# 3. TRAIN CBOW AND SKIP-GRAM
# ============================================================

print("\n" + "=" * 60)
print("3. TRAIN CBOW AND SKIP-GRAM")
print("=" * 60)

# CBOW: sg=0
cbow_model = Word2Vec(
    sentences=train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,
    epochs=20,
    workers=1,
    seed=RANDOM_STATE
)

# Skip-gram: sg=1
skipgram_model = Word2Vec(
    sentences=train_tokens,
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

# Choose a word available in both models.
inspection_word = next(
    (
        word for word in ["free", "win", "call", "good", "love"]
        if word in cbow_vectors and word in skipgram_vectors
    ),
    cbow_vectors.index_to_key[0]
)

print("\nSelected word:", inspection_word)

print("CBOW first five coordinates:")
print(cbow_vectors[inspection_word][:5].round(4))

print("\nSkip-gram first five coordinates:")
print(skipgram_vectors[inspection_word][:5].round(4))

print("\nExplanation:")
print("CBOW predicts a word from its surrounding context.")
print("Skip-gram predicts surrounding words from the target word.")


# ============================================================
# 4. INSPECT THE EMBEDDINGS
# ============================================================

print("\n" + "=" * 60)
print("4. INSPECT THE EMBEDDINGS")
print("=" * 60)

print("CBOW nearest neighbors:")
print(cbow_vectors.most_similar(inspection_word, topn=5))

print("\nSkip-gram nearest neighbors:")
print(skipgram_vectors.most_similar(inspection_word, topn=5))

# Find two pairs that exist in both vocabularies.
candidate_pairs = [
    ("free", "win"),
    ("good", "great"),
    ("call", "now"),
    ("prize", "claim"),
    ("free", "phone"),
    ("love", "good"),
    ("home", "house")
]

selected_pairs = []

for first, second in candidate_pairs:
    if first in cbow_vectors and second in cbow_vectors:
        if (first, second) not in selected_pairs:
            selected_pairs.append((first, second))

    if len(selected_pairs) == 2:
        break

# Fallback if the expected candidate pairs are unavailable.
if len(selected_pairs) < 2:
    available = cbow_vectors.index_to_key

    for i in range(len(available) - 1):
        pair = (available[i], available[i + 1])
        if pair not in selected_pairs:
            selected_pairs.append(pair)

        if len(selected_pairs) == 2:
            break

print("\nCosine similarities:")

for first, second in selected_pairs:

    cbow_similarity = cbow_vectors.similarity(first, second)
    skip_similarity = skipgram_vectors.similarity(first, second)

    print(f"\nWords: {first} and {second}")
    print("CBOW similarity:", round(float(cbow_similarity), 4))
    print("Skip-gram similarity:", round(float(skip_similarity), 4))


# Manual cosine calculation for the first pair.
first, second = selected_pairs[0]

vector_a = cbow_vectors[first]
vector_b = cbow_vectors[second]

dot_product = np.dot(vector_a, vector_b)

length_a = np.linalg.norm(vector_a)
length_b = np.linalg.norm(vector_b)

manual_cosine = dot_product / (length_a * length_b)

model_cosine = cbow_vectors.similarity(first, second)

print("\nManual cosine calculation using CBOW:")
print("Word A:", first)
print("Word B:", second)
print("Dot product:", round(float(dot_product), 6))
print("Length A:", round(float(length_a), 6))
print("Length B:", round(float(length_b), 6))
print("Manual cosine:", round(float(manual_cosine), 6))
print("Model cosine:", round(float(model_cosine), 6))
print("Values match:", np.isclose(manual_cosine, model_cosine))

print("\nExplanation:")
print("Words with similar contexts may have high cosine similarity.")
print("This does not always mean they are synonyms.")


# ============================================================
# 5. BUILD MESSAGE VECTORS
# ============================================================

print("\n" + "=" * 60)
print("5. BUILD MESSAGE VECTORS")
print("=" * 60)

# Use CBOW vectors for the message representation.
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

# Count test messages that have no known words.
zero_vector_count = sum(
    not any(word in cbow_vectors for word in tokens)
    for tokens in test_tokens
)

print("Test messages with zero vectors:", zero_vector_count)

print("\nExplanation:")
print("Each SMS is represented by the average of its known word vectors.")
print("If all words are unknown, the message receives a zero vector.")


# ============================================================
# 6. TRAIN THREE CLASSIFICATION MODELS
# ============================================================

print("\n" + "=" * 60)
print("6. TRAIN THREE CLASSIFICATION MODELS")
print("=" * 60)

# MODEL 1: CBOW + RANDOM FOREST
model_1 = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model_1.fit(train_vectors, y_train)
pred_1 = model_1.predict(test_vectors)

print("Model 1 trained: CBOW + Random Forest")
print("Number of trees:", len(model_1.estimators_))


# MODEL 2: CBOW + LOGISTIC REGRESSION
model_2 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model_2.fit(train_vectors, y_train)
pred_2 = model_2.predict(test_vectors)

print("\nModel 2 trained: CBOW + Logistic Regression")


# MODEL 3: TF-IDF + LOGISTIC REGRESSION
tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_train = tfidf.fit_transform(X_train)
tfidf_test = tfidf.transform(X_test)

model_3 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model_3.fit(tfidf_train, y_train)
pred_3 = model_3.predict(tfidf_test)

print("Model 3 trained: TF-IDF + Logistic Regression")

print("\nExplanation:")
print("All three models use the same training and testing messages.")
print("The TF-IDF vocabulary and weights are fitted on training text only.")


# ============================================================
# 7. EVALUATE AND COMPARE
# ============================================================

print("\n" + "=" * 60)
print("7. EVALUATE AND COMPARE MODELS")
print("=" * 60)

results = {
    "CBOW + Random Forest": evaluate_model(y_test, pred_1),
    "CBOW + Logistic Regression": evaluate_model(y_test, pred_2),
    "TF-IDF + Logistic Regression": evaluate_model(y_test, pred_3)
}

comparison_table = pd.DataFrame(results).T

print("\nMODEL COMPARISON TABLE")
print(comparison_table.round(4).to_string())

# Confusion matrix for Model 2.
matrix_2 = confusion_matrix(
    y_test,
    pred_2,
    labels=["spam", "ham"]
)

print("\nMODEL 2 CONFUSION MATRIX")
print("Rows = actual labels | Columns = predicted labels")
print(pd.DataFrame(
    matrix_2,
    index=["Actual spam", "Actual ham"],
    columns=["Predicted spam", "Predicted ham"]
))

# Confusion matrix for Model 3.
matrix_3 = confusion_matrix(
    y_test,
    pred_3,
    labels=["spam", "ham"]
)

print("\nMODEL 3 CONFUSION MATRIX")
print("Rows = actual labels | Columns = predicted labels")
print(pd.DataFrame(
    matrix_3,
    index=["Actual spam", "Actual ham"],
    columns=["Predicted spam", "Predicted ham"]
))

print("\nExplanation:")
print("Models 2 and 3 use the same Logistic Regression classifier.")
print("Their main difference is the text representation:")
print("CBOW uses averaged dense word vectors.")
print("TF-IDF uses sparse word and two-word phrase features.")


# ============================================================
# 8. ANALYZE MODEL 1 MISTAKES
# ============================================================

print("\n" + "=" * 60)
print("8. ANALYZE MODEL 1 MISTAKES")
print("=" * 60)

mistakes = pd.DataFrame({
    "message": X_test.values,
    "actual": y_test.values,
    "predicted": pred_1
})

# Missed spam: actual spam predicted as ham.
missed_spam = mistakes[
    (mistakes["actual"] == "spam") &
    (mistakes["predicted"] == "ham")
]

# False alarms: actual ham predicted as spam.
false_alarms = mistakes[
    (mistakes["actual"] == "ham") &
    (mistakes["predicted"] == "spam")
]

print("\nMISSED SPAM MESSAGES")
if len(missed_spam) == 0:
    print("No missed spam messages.")
else:
    for i, message in enumerate(missed_spam["message"].head(5), start=1):
        print(f"{i}. {message}")

print("\nFALSE ALARMS")
if len(false_alarms) == 0:
    print("No false alarms.")
else:
    for i, message in enumerate(false_alarms["message"].head(5), start=1):
        print(f"{i}. {message}")

print("\nTotal missed spam:", len(missed_spam))
print("Total false alarms:", len(false_alarms))

print("\nExplanation:")
print("A missed spam message is spam predicted as ham.")
print("A false alarm is a legitimate ham message predicted as spam.")
print("Read the examples to identify patterns in the mistakes.")


# ============================================================
# 9. INSPECT THE EFFECT OF AVERAGING
# ============================================================

print("\n" + "=" * 60)
print("9. INSPECT THE EFFECT OF AVERAGING")
print("=" * 60)

# Select three known words from the CBOW vocabulary.
example_words = cbow_vectors.index_to_key[:3]

message_a = example_words
message_b = list(reversed(example_words))

vector_a = average_vector(message_a, cbow_vectors)
vector_b = average_vector(message_b, cbow_vectors)

print("Message A:", " ".join(message_a))
print("Message B:", " ".join(message_b))

print("\nMean vector A:")
print(vector_a.round(4))

print("\nMean vector B:")
print(vector_b.round(4))

same_vectors = np.allclose(vector_a, vector_b)

print("\nAre the vectors equal?", same_vectors)

print("\nExplanation:")
print("Averaging gives the same result when the words are the same")
print("but their order changes. Therefore, the classifier does not")
print("receive word-order information from these mean vectors.")


# ============================================================
# 10. PREDICT NEW MESSAGES
# ============================================================

print("\n" + "=" * 60)
print("10. PREDICT NEW MESSAGES")
print("=" * 60)

new_messages = [
    "Congratulations! You have won a free prize. Call now!",
    "URGENT! Claim your cash reward today. Reply WIN.",
    "You have been selected for a free mobile phone.",
    "Hi, are we still meeting for lunch tomorrow?",
    "Please send me the lecture notes when you have time."
]

# Apply the same tokenizer and fitted CBOW vectors.
new_tokens = [
    tokenize(message)
    for message in new_messages
]

new_vectors = np.vstack([
    average_vector(tokens, cbow_vectors)
    for tokens in new_tokens
])

new_predictions = model_1.predict(new_vectors)

print("Predictions using Model 1: CBOW + Random Forest\n")

for message, prediction in zip(new_messages, new_predictions):
    print("Message:", message)
    print("Prediction:", prediction.upper())
    print("-" * 50)

print("\nExplanation:")
print("These are predictions for new messages not used in training.")
print("The model uses the same tokenizer and fitted CBOW vectors.")

print("\n" + "=" * 60)
print("PRACTICAL COMPLETED")
print("=" * 60)
