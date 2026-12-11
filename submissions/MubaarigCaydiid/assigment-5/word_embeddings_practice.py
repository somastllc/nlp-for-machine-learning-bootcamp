
import pandas as pd
import numpy as np
import re
import nltk

from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================
# DOWNLOAD NLTK RESOURCES
# ==========================================

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("dataset/clean_sms_spam_practice.csv")

print("\n========== DATASET INFORMATION ==========")

print(df.head())
print("\nDataset columns:", df.columns.tolist())
print("\nDataset shape:", df.shape)

# Check required columns
required_columns = ["label", "text"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing column: {column}. "
            f"Available columns: {df.columns.tolist()}"
        )

# Clean dataset
df = df[["label", "text"]].copy()

df["label"] = df["label"].astype(str).str.strip().str.lower()
df["text"] = df["text"].fillna("").astype(str)

# Remove empty messages
df = df[df["text"].str.strip() != ""].reset_index(drop=True)

print("\nClean dataset shape:", df.shape)
print("\nLabel counts:")
print(df["label"].value_counts())


# ==========================================
# 1. DATA EXPLORATION AND SPLIT
# ==========================================

print("\n========== 1. DATA EXPLORATION ==========")

print("Total messages:", len(df))

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

print("\nTraining messages:", len(X_train))
print("Testing messages:", len(X_test))

print(
    "Training spam share:",
    round((y_train == "spam").mean() * 100, 2),
    "%"
)

print(
    "Testing spam share:",
    round((y_test == "spam").mean() * 100, 2),
    "%"
)


# ==========================================
# 2. TOKENIZATION
# ==========================================

print("\n========== 2. TOKENIZATION ==========")


def preprocess_text(text):
    """Clean text and convert it into tokens."""

    text = str(text).lower()

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

    # Tokenize text
    tokens = word_tokenize(text)

    return tokens


sample_message = X_train.iloc[0]

print("\nBefore preprocessing:")
print(sample_message)

print("\nAfter preprocessing:")
print(preprocess_text(sample_message))

train_tokens = X_train.apply(preprocess_text)
test_tokens = X_test.apply(preprocess_text)

print("\nTraining messages tokenized:", len(train_tokens))
print("Testing messages tokenized:", len(test_tokens))


# ==========================================
# 3. TRAIN CBOW AND SKIP-GRAM
# ==========================================

print("\n========== 3. TRAIN WORD2VEC MODELS ==========")

# Use training data only to train Word2Vec
sentences = train_tokens.tolist()

# CBOW Model
cbow_model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=2,
    workers=1,
    seed=7,
    sg=0,
    epochs=20
)

# Skip-gram Model
skipgram_model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=2,
    workers=1,
    seed=7,
    sg=1,
    epochs=20
)

print("CBOW vocabulary size:", len(cbow_model.wv))
print("Skip-gram vocabulary size:", len(skipgram_model.wv))

common_words = (
    set(cbow_model.wv.key_to_index)
    & set(skipgram_model.wv.key_to_index)
)

if not common_words:
    raise ValueError("No common words found in the Word2Vec vocabularies.")

chosen_word = (
    "free"
    if "free" in common_words
    else sorted(common_words)[0]
)

print("\nChosen word:", chosen_word)

print("\nCBOW first five coordinates:")
print(cbow_model.wv[chosen_word][:5])

print("\nSkip-gram first five coordinates:")
print(skipgram_model.wv[chosen_word][:5])


# ==========================================
# 4. INSPECT THE EMBEDDINGS
# ==========================================

print("\n========== 4. INSPECT THE EMBEDDINGS ==========")

print("\nCBOW nearest neighbors of", chosen_word)
print(cbow_model.wv.most_similar(chosen_word, topn=5))

print("\nSkip-gram nearest neighbors of", chosen_word)
print(skipgram_model.wv.most_similar(chosen_word, topn=5))

candidate_pairs = [
    ("free", "win"),
    ("call", "now"),
    ("money", "claim"),
    ("text", "stop")
]

known_pairs = [
    pair
    for pair in candidate_pairs
    if pair[0] in common_words and pair[1] in common_words
][:2]

print("\nCosine similarities:")

for word1, word2 in known_pairs:
    print("\nPair:", word1, "-", word2)
    print("CBOW:", cbow_model.wv.similarity(word1, word2))
    print("Skip-gram:", skipgram_model.wv.similarity(word1, word2))


# Manual Cosine Similarity Calculation

if known_pairs:

    word1, word2 = known_pairs[0]

    vector1 = cbow_model.wv[word1]
    vector2 = cbow_model.wv[word2]

    dot_product = np.dot(vector1, vector2)

    length1 = np.linalg.norm(vector1)
    length2 = np.linalg.norm(vector2)

    manual_cosine = dot_product / (length1 * length2)

    model_cosine = cbow_model.wv.similarity(word1, word2)

    print("\nManual cosine calculation:")
    print("Dot product:", dot_product)
    print("Length 1:", length1)
    print("Length 2:", length2)
    print("Manual cosine:", manual_cosine)
    print("Model cosine:", model_cosine)

    print(
        "Values match:",
        np.isclose(manual_cosine, model_cosine)
    )

else:
    print("Not enough known word pairs for cosine calculation.")


# ==========================================
# 5. BUILD MESSAGE VECTORS
# ==========================================

print("\n========== 5. BUILD MESSAGE VECTORS ==========")


def get_mean_vector(tokens, model):
    """Calculate the average Word2Vec vector for a message."""

    known_vectors = [
        model.wv[word]
        for word in tokens
        if word in model.wv
    ]

    # Return a zero vector if no words are in vocabulary
    if len(known_vectors) == 0:
        return np.zeros(model.vector_size)

    return np.mean(known_vectors, axis=0)


X_train_vectors = np.array([
    get_mean_vector(tokens, cbow_model)
    for tokens in train_tokens
])

X_test_vectors = np.array([
    get_mean_vector(tokens, cbow_model)
    for tokens in test_tokens
])

print("Training vectors shape:", X_train_vectors.shape)
print("Testing vectors shape:", X_test_vectors.shape)

zero_vector_count = sum(
    np.all(vector == 0)
    for vector in X_test_vectors
)

print("Test messages with zero vectors:", zero_vector_count)


# ==========================================
# 6. TRAIN THREE MODELS
# ==========================================

print("\n========== 6. TRAIN THREE MODELS ==========")


# Model 1: CBOW + Random Forest

rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=7
)

rf_model.fit(X_train_vectors, y_train)

rf_predictions = rf_model.predict(X_test_vectors)

print("\nModel 1: CBOW + Random Forest")
print("Training completed.")


# Model 2: CBOW + Logistic Regression

cbow_lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=7
)

cbow_lr_model.fit(X_train_vectors, y_train)

cbow_lr_predictions = cbow_lr_model.predict(X_test_vectors)

print("\nModel 2: CBOW + Logistic Regression")
print("Training completed.")


# Model 3: TF-IDF + Logistic Regression

tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

# Fit only on training data to prevent data leakage
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

# Transform test data using the fitted vectorizer
X_test_tfidf = tfidf_vectorizer.transform(X_test)

tfidf_lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=7
)

tfidf_lr_model.fit(X_train_tfidf, y_train)

tfidf_lr_predictions = tfidf_lr_model.predict(X_test_tfidf)

print("\nModel 3: TF-IDF + Logistic Regression")
print("Training completed.")


# ==========================================
# 7. EVALUATE AND COMPARE MODELS
# ==========================================

print("\n========== 7. EVALUATE AND COMPARE MODELS ==========")

models = {
    "CBOW + Random Forest": rf_predictions,
    "CBOW + Logistic Regression": cbow_lr_predictions,
    "TF-IDF + Logistic Regression": tfidf_lr_predictions
}

results = []

for model_name, predictions in models.items():

    accuracy = accuracy_score(y_test, predictions)

    spam_precision = precision_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    spam_recall = recall_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    spam_f1 = f1_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["ham", "spam"]
    )

    false_alarms = cm[0, 1]

    results.append({
        "Model": model_name,
        "Accuracy": round(accuracy, 4),
        "Spam Precision": round(spam_precision, 4),
        "Spam Recall": round(spam_recall, 4),
        "Spam F1": round(spam_f1, 4),
        "False Alarms": false_alarms
    })


results_df = pd.DataFrame(results)

print("\nModel comparison table:")
print(results_df.to_string(index=False))


# Confusion Matrix for Model 2

print("\nModel 2: CBOW + Logistic Regression")
print("Rows = Actual, Columns = Predicted")
print("Labels: ham, spam")

cm_model2 = confusion_matrix(
    y_test,
    cbow_lr_predictions,
    labels=["ham", "spam"]
)

print(cm_model2)


# Confusion Matrix for Model 3

print("\nModel 3: TF-IDF + Logistic Regression")
print("Rows = Actual, Columns = Predicted")
print("Labels: ham, spam")

cm_model3 = confusion_matrix(
    y_test,
    tfidf_lr_predictions,
    labels=["ham", "spam"]
)

print(cm_model3)


# ==========================================
# 8. ANALYZE MISTAKES
# ==========================================

print("\n========== 8. ANALYZE MISTAKES ==========")

missed_spam = []
false_alarm_messages = []

for message, actual, predicted in zip(
    X_test.tolist(),
    y_test.tolist(),
    rf_predictions
):

    if actual == "spam" and predicted == "ham":
        missed_spam.append(message)

    elif actual == "ham" and predicted == "spam":
        false_alarm_messages.append(message)


print("\nMissed spam messages (up to 5):")

if missed_spam:
    for i, message in enumerate(missed_spam[:5], start=1):
        print(f"{i}. {message}")
else:
    print("No missed spam messages.")


print("\nFalse alarm messages (up to 5):")

if false_alarm_messages:
    for i, message in enumerate(false_alarm_messages[:5], start=1):
        print(f"{i}. {message}")
else:
    print("No false alarm messages.")


# ==========================================
# 9. INSPECT THE EFFECT OF AVERAGING
# ==========================================

print("\n========== 9. INSPECT THE EFFECT OF AVERAGING ==========")

candidate_words = ["free", "win", "call", "now"]

averaging_words = [
    word
    for word in candidate_words
    if word in cbow_model.wv
][:3]

# Ensure at least two known words are available
if len(averaging_words) < 2:
    averaging_words = sorted(cbow_model.wv.key_to_index)[:3]

message_one = " ".join(averaging_words)
message_two = " ".join(reversed(averaging_words))

tokens_one = preprocess_text(message_one)
tokens_two = preprocess_text(message_two)

vector_one = get_mean_vector(tokens_one, cbow_model)
vector_two = get_mean_vector(tokens_two, cbow_model)

print("Message one:", message_one)
print("Message two:", message_two)

print("\nFirst mean vector:")
print(vector_one)

print("\nSecond mean vector:")
print(vector_two)

vectors_match = np.allclose(vector_one, vector_two)

print("\nDo the mean vectors match?", vectors_match)


# ==========================================
# 10. PREDICT NEW MESSAGES
# ==========================================

print("\n========== 10. PREDICT NEW MESSAGES ==========")

new_messages = [
    "Hey are we still meeting for lunch today",
    "Please call me when you reach home",
    "Congratulations you have won a free prize claim now",
    "URGENT claim your cash reward by texting WIN",
    "Can you send me the meeting notes"
]

for message in new_messages:

    tokens = preprocess_text(message)

    message_vector = get_mean_vector(
        tokens,
        cbow_model
    )

    message_vector = message_vector.reshape(1, -1)

    prediction = rf_model.predict(message_vector)[0]

    print("\nMessage:", message)
    print("Predicted label:", prediction)


print("\n========== ASSIGNMENT 5 PRACTICAL COMPLETED ==========")
