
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


# ==========================================
# SETTINGS
# ==========================================

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 7

VECTOR_SIZE = 50
WINDOW = 3
MIN_COUNT = 2
EPOCHS = 20


# ==========================================
# 1) EXPLORE AND SPLIT
# ==========================================

df = pd.read_csv(DATA_PATH)

print("\n=== 1) EXPLORE AND SPLIT ===")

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

print("\nTraining messages:", len(train_text))
print("Training spam:", (train_labels == "spam").sum())
print(
    "Training spam share:",
    round((train_labels == "spam").mean() * 100, 2), "%"
)

print("\nTest messages:", len(test_text))
print("Test spam:", (test_labels == "spam").sum())
print(
    "Test spam share:",
    round((test_labels == "spam").mean() * 100, 2), "%"
)


# ==========================================
# 2) TOKENIZE
# ==========================================

def tokenize(message):
    tokens = word_tokenize(str(message).lower())

    return [
        token for token in tokens
        if re.match(r"\w", token)
    ]


train_tokens = [tokenize(message) for message in train_text]
test_tokens = [tokenize(message) for message in test_text]

print("\n=== 2) TOKENIZE ===")

example_message = str(train_text.iloc[0])

print("Original message:", example_message)
print("Lowercase:", example_message.lower())
print("After tokenization:", tokenize(example_message))

print("\nPreprocessing rules:")
print("- Convert text to lowercase.")
print("- Use NLTK word_tokenize().")
print("- Remove punctuation tokens.")


# ==========================================
# 3) TRAIN CBOW AND SKIP-GRAM
# ==========================================

cbow_model = Word2Vec(
    sentences=train_tokens,
    vector_size=VECTOR_SIZE,
    window=WINDOW,
    min_count=MIN_COUNT,
    sg=0,
    epochs=EPOCHS,
    workers=1,
    seed=RANDOM_STATE
)

skipgram_model = Word2Vec(
    sentences=train_tokens,
    vector_size=VECTOR_SIZE,
    window=WINDOW,
    min_count=MIN_COUNT,
    sg=1,
    epochs=EPOCHS,
    workers=1,
    seed=RANDOM_STATE
)

cbow_vectors = cbow_model.wv
skipgram_vectors = skipgram_model.wv

print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")

print("CBOW vocabulary size:", len(cbow_vectors))
print("Skip-gram vocabulary size:", len(skipgram_vectors))

# Select a word known by both models.
preferred_words = ["free", "good", "win", "money", "call"]

chosen_word = next(
    (
        word for word in preferred_words
        if word in cbow_vectors and word in skipgram_vectors
    ),
    None
)

if chosen_word is None:
    chosen_word = next(
        word for word in cbow_vectors.index_to_key
        if word in skipgram_vectors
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


# ==========================================
# 4) INSPECT THE EMBEDDINGS
# ==========================================

print("\n=== 4) INSPECT THE EMBEDDINGS ===")

topn = min(5, len(cbow_vectors) - 1)

print("\nCBOW nearest neighbors:")

print([
    (word, round(float(score), 3))
    for word, score in cbow_vectors.most_similar(
        chosen_word, topn=topn
    )
])

print("\nSkip-gram nearest neighbors:")

print([
    (word, round(float(score), 3))
    for word, score in skipgram_vectors.most_similar(
        chosen_word, topn=topn
    )
])

# Find two word pairs known by both models.
common_words = [
    word for word in cbow_vectors.index_to_key
    if word in skipgram_vectors
]

preferred_pairs = [
    ("good", "great"),
    ("free", "win"),
    ("home", "house"),
    ("good", "bad"),
    ("free", "money")
]

selected_pairs = []

for first, second in preferred_pairs:
    if first in common_words and second in common_words:
        selected_pairs.append((first, second))

    if len(selected_pairs) == 2:
        break

# If preferred pairs are unavailable, find alternatives.
if len(selected_pairs) < 2:
    for i in range(len(common_words)):
        for j in range(i + 1, len(common_words)):
            pair = (common_words[i], common_words[j])

            if pair not in selected_pairs:
                selected_pairs.append(pair)

            if len(selected_pairs) == 2:
                break

        if len(selected_pairs) == 2:
            break

if len(selected_pairs) < 2:
    raise ValueError("Not enough common words to create two pairs.")

print("\nCosine similarities:")

for first, second in selected_pairs:

    print(f"\n{first} vs {second}")

    print(
        "CBOW:",
        round(float(cbow_vectors.similarity(first, second)), 4)
    )

    print(
        "Skip-gram:",
        round(float(skipgram_vectors.similarity(first, second)), 4)
    )


# Manual cosine calculation using CBOW.
first, second = selected_pairs[0]

a = cbow_vectors[first]
b = cbow_vectors[second]

dot_product = np.dot(a, b)
length_a = np.linalg.norm(a)
length_b = np.linalg.norm(b)

manual_cosine = dot_product / (length_a * length_b)
model_cosine = cbow_vectors.similarity(first, second)

print("\nManual Cosine Similarity Calculation")

print("Word pair:", first, "and", second)
print("Dot product:", round(float(dot_product), 4))
print("Length A:", round(float(length_a), 4))
print("Length B:", round(float(length_b), 4))
print("Manual cosine:", round(float(manual_cosine), 4))
print("Model cosine:", round(float(model_cosine), 4))
print("Values match:", np.isclose(manual_cosine, model_cosine))


# ==========================================
# 5) BUILD MESSAGE VECTORS
# ==========================================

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

no_known_words = sum(
    not any(token in cbow_vectors for token in tokens)
    for tokens in test_tokens
)

print("\n=== 5) BUILD MESSAGE VECTORS ===")

print("Training matrix shape:", train_vectors.shape)
print("Test matrix shape:", test_vectors.shape)

print(
    "First five values:",
    train_vectors[0, :5].round(3)
)

print("Test messages with zero vectors:", no_known_words)


# ==========================================
# 6) TRAIN THREE MODELS
# ==========================================

print("\n=== 6) TRAIN THREE MODELS ===")

# Model 1: CBOW + Random Forest
model1 = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model1.fit(train_vectors, train_labels)
pred1 = model1.predict(test_vectors)

print("Model 1: CBOW + Random Forest trained.")
print("Number of trees:", len(model1.estimators_))


# Model 2: CBOW + Logistic Regression
model2 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model2.fit(train_vectors, train_labels)
pred2 = model2.predict(test_vectors)

print("Model 2: CBOW + Logistic Regression trained.")


# Model 3: TF-IDF + Logistic Regression
tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_train = tfidf.fit_transform(train_text)
tfidf_test = tfidf.transform(test_text)

model3 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model3.fit(tfidf_train, train_labels)
pred3 = model3.predict(tfidf_test)

print("Model 3: TF-IDF + Logistic Regression trained.")
print("TF-IDF vocabulary size:", len(tfidf.vocabulary_))


# ==========================================
# 7) EVALUATE AND COMPARE
# ==========================================

def evaluate_model(labels, predictions):

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=["spam", "ham"]
    )

    return {
        "Accuracy": accuracy_score(labels, predictions),

        "Spam precision": precision_score(
            labels,
            predictions,
            pos_label="spam",
            zero_division=0
        ),

        "Spam recall": recall_score(
            labels,
            predictions,
            pos_label="spam",
            zero_division=0
        ),

        "Spam F1": f1_score(
            labels,
            predictions,
            pos_label="spam",
            zero_division=0
        ),

        "False alarms": matrix[1, 0]
    }


results = {
    "Mean CBOW + Random Forest": evaluate_model(
        test_labels, pred1
    ),

    "Mean CBOW + Logistic Regression": evaluate_model(
        test_labels, pred2
    ),

    "TF-IDF + Logistic Regression": evaluate_model(
        test_labels, pred3
    )
}

comparison = pd.DataFrame.from_dict(
    results,
    orient="index"
)

print("\n=== 7) EVALUATE AND COMPARE ===")

print("\nModel comparison:")
print(comparison.round(4).to_string())


# Model 2 confusion matrix
matrix2 = confusion_matrix(
    test_labels,
    pred2,
    labels=["spam", "ham"]
)

print("\nModel 2 Confusion Matrix:")

print(pd.DataFrame(
    matrix2,
    index=["Actual: spam", "Actual: ham"],
    columns=["Pred: spam", "Pred: ham"]
))


# Model 3 confusion matrix
matrix3 = confusion_matrix(
    test_labels,
    pred3,
    labels=["spam", "ham"]
)

print("\nModel 3 Confusion Matrix:")

print(pd.DataFrame(
    matrix3,
    index=["Actual: spam", "Actual: ham"],
    columns=["Pred: spam", "Pred: ham"]
))


print("\nRepresentation comparison using Logistic Regression:")

print(
    "CBOW accuracy:",
    round(accuracy_score(test_labels, pred2), 4)
)

print(
    "TF-IDF accuracy:",
    round(accuracy_score(test_labels, pred3), 4)
)


# ==========================================
# 8) ANALYZE MISTAKES
# ==========================================

print("\n=== 8) ANALYZE MISTAKES ===")

mistakes = pd.DataFrame({
    "message": test_text.values,
    "actual": test_labels.values,
    "predicted": pred1
})

# Actual spam predicted as ham.
missed_spam = mistakes[
    (mistakes["actual"] == "spam")
    & (mistakes["predicted"] == "ham")
]

# Actual ham predicted as spam.
false_alarms = mistakes[
    (mistakes["actual"] == "ham")
    & (mistakes["predicted"] == "spam")
]

print("\nMissed spam messages:")

if missed_spam.empty:
    print("No missed spam messages.")
else:
    for message in missed_spam["message"].head(5):
        print("-", message)


print("\nFalse alarm messages:")

if false_alarms.empty:
    print("No false alarms.")
else:
    for message in false_alarms["message"].head(5):
        print("-", message)

print("\nTotal missed spam:", len(missed_spam))
print("Total false alarms:", len(false_alarms))


# ==========================================
# 9) INSPECT THE EFFECT OF AVERAGING
# ==========================================

print("\n=== 9) INSPECT THE EFFECT OF AVERAGING ===")

# Select three words known by CBOW.
preferred_words = ["free", "prize", "claim", "now", "win", "good"]

selected_words = [
    word for word in preferred_words
    if word in cbow_vectors
][:3]

# Find additional words if needed.
if len(selected_words) < 3:

    for word in cbow_vectors.index_to_key:

        if word not in selected_words:
            selected_words.append(word)

        if len(selected_words) == 3:
            break

if len(selected_words) < 3:
    raise ValueError("Not enough known words for averaging test.")

message1 = " ".join(selected_words)
message2 = " ".join(reversed(selected_words))

vector1 = average_vector(tokenize(message1), cbow_vectors)
vector2 = average_vector(tokenize(message2), cbow_vectors)

print("Message 1:", message1)
print("Message 2:", message2)

print("\nMean vector 1:")
print(vector1.round(4))

print("\nMean vector 2:")
print(vector2.round(4))

print("\nDo the vectors match?", np.allclose(vector1, vector2))


# ==========================================
# 10) PREDICT NEW MESSAGES
# ==========================================

print("\n=== 10) PREDICT NEW MESSAGES ===")

new_messages = [
    "Congratulations! You have won a free cash prize. Claim now!",
    "URGENT! You are selected for a special cash reward. Call now!",
    "Win a free gift today. Click here to claim your prize!",
    "Are we still meeting tonight?",
    "I will call you when I arrive home."
]

new_vectors = np.vstack([
    average_vector(tokenize(message), cbow_vectors)
    for message in new_messages
])

new_predictions = model1.predict(new_vectors)

for message, prediction in zip(new_messages, new_predictions):

    print("\nMessage:", message)
    print("Prediction:", prediction)


print("\n=== PROJECT COMPLETED ===")
