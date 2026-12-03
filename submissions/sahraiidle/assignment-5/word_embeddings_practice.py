import re

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split


DATA_PATH = "dataset/clean_sms_spam.csv"
RANDOM_STATE = 7


# Tokenize and clean each message
def tokenize(message):
    tokens = word_tokenize(message.lower())
    return [token for token in tokens if re.match(r"\w", token)]


# Average the known word vectors in a message
def average_vector(tokens, model, vector_size=50):
    known_vectors = [model.wv[token] for token in tokens if token in model.wv]
    if not known_vectors:
        return np.zeros(vector_size)
    return np.mean(known_vectors, axis=0)


# Calculate the spam percentage
def spam_share(labels):
    return (labels == "spam").mean() * 100


# Print the main evaluation results
def print_metrics(name, y_true, y_pred):
    precision = precision_score(y_true, y_pred, pos_label="spam", zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label="spam", zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label="spam", zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=["spam", "ham"])
    false_alarms = cm[1, 0]

    print(f"\n{name}\n{'-' * len(name)}")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Spam precision: {precision:.3f}")
    print(f"Spam recall: {recall:.3f}")
    print(f"Spam F1: {f1:.3f}")
    print(f"False alarms: {false_alarms}")

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=["spam", "ham"], zero_division=0))

    print("Confusion matrix [spam, ham]:")
    print(cm)

    return accuracy, precision, recall, f1, false_alarms, cm


print("=" * 70)
print("ASSIGNMENT 5: WORD EMBEDDINGS")
print("=" * 70)


# 1. Load the cleaned data and create one train/test split
print("\n1. DATA EXPLORATION AND SPLIT")
print("-" * 40)

df = pd.read_csv(DATA_PATH)

print(f"Cleaned messages: {len(df)}")
print("Label counts:")
print(df["label"].value_counts())

X = df["text"].astype(str)
y = df["label"].astype(str).str.lower().str.strip()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"\nTrain size: {len(X_train)}")
print(f"Test size: {len(X_test)}")
print(f"Train spam share: {spam_share(y_train):.2f}%")
print(f"Test spam share: {spam_share(y_test):.2f}%")
print("Stratification keeps the spam/ham class proportions similar in train and test.")


# 2. Tokenize the SMS messages
print("\n2. TOKENIZATION")
print("-" * 40)

example_message = X_train.iloc[0]

print("Message before preprocessing:")
print(example_message)

print("\nTokens after preprocessing:")
print(tokenize(example_message))

print(
    "\nPreprocessing converts text to lowercase, uses NLTK word_tokenize(), "
    "and keeps tokens beginning with a word character. Punctuation-only tokens are removed."
)

train_tokens = [tokenize(message) for message in X_train]
test_tokens = [tokenize(message) for message in X_test]


# 3. Train CBOW and Skip-gram
print("\n3. TRAIN CBOW AND SKIP-GRAM")
print("-" * 40)

settings = dict(
    vector_size=50,
    window=3,
    min_count=2,
    epochs=20,
    workers=1,
    seed=RANDOM_STATE
)

cbow_model = Word2Vec(train_tokens, sg=0, **settings)
skipgram_model = Word2Vec(train_tokens, sg=1, **settings)

print(f"CBOW vocabulary size: {len(cbow_model.wv)}")
print(f"Skip-gram vocabulary size: {len(skipgram_model.wv)}")

preferred_words = ["free", "call", "mobile", "text", "phone", "good", "win"]

inspection_word = next(
    (
        word for word in preferred_words
        if word in cbow_model.wv and word in skipgram_model.wv
    ),
    None
)

if inspection_word is None:
    inspection_word = sorted(
        set(cbow_model.wv.index_to_key).intersection(
            skipgram_model.wv.index_to_key
        )
    )[0]

print(f"\nChosen word for inspection: {inspection_word}")

print("CBOW first five coordinates:")
print(cbow_model.wv[inspection_word][:5])

print("Skip-gram first five coordinates:")
print(skipgram_model.wv[inspection_word][:5])


# 4. Compare the learned word embeddings
print("\n4. INSPECT EMBEDDINGS")
print("-" * 40)

print(f"\nFive nearest neighbors of '{inspection_word}' using CBOW:")

for word, similarity in cbow_model.wv.most_similar(inspection_word, topn=5):
    print(f"{word}: {similarity:.4f}")

print(f"\nFive nearest neighbors of '{inspection_word}' using Skip-gram:")

for word, similarity in skipgram_model.wv.most_similar(inspection_word, topn=5):
    print(f"{word}: {similarity:.4f}")


# Check two word pairs that are known by both models
candidate_pairs = [
    ("good", "great"),
    ("free", "win"),
    ("call", "phone"),
    ("mobile", "phone"),
    ("text", "call")
]

known_pairs = [
    (a, b)
    for a, b in candidate_pairs
    if (
        a in cbow_model.wv
        and b in cbow_model.wv
        and a in skipgram_model.wv
        and b in skipgram_model.wv
    )
]

common_words = sorted(
    set(cbow_model.wv.index_to_key).intersection(
        skipgram_model.wv.index_to_key
    )
)

for i in range(len(common_words) - 1):
    if len(known_pairs) >= 2:
        break

    pair = (common_words[i], common_words[i + 1])

    if pair not in known_pairs:
        known_pairs.append(pair)

known_pairs = known_pairs[:2]

print("\nTwo word-pair cosine similarities:")

for first, second in known_pairs:
    print(f"\nPair: ({first}, {second})")
    print(f"CBOW cosine similarity: {cbow_model.wv.similarity(first, second):.6f}")
    print(f"Skip-gram cosine similarity: {skipgram_model.wv.similarity(first, second):.6f}")


# Calculate cosine similarity manually for one pair
first_word, second_word = known_pairs[0]

a = cbow_model.wv[first_word]
b = cbow_model.wv[second_word]

dot_product = np.dot(a, b)
length_a = np.linalg.norm(a)
length_b = np.linalg.norm(b)

manual_cosine = dot_product / (length_a * length_b)
model_cosine = cbow_model.wv.similarity(first_word, second_word)

print("\nManual cosine calculation using CBOW:")
print(f"Pair: ({first_word}, {second_word})")
print(f"Dot product: {dot_product:.6f}")
print(f"Length of {first_word}: {length_a:.6f}")
print(f"Length of {second_word}: {length_b:.6f}")
print(f"Manual cosine: {manual_cosine:.6f}")
print(f"Model cosine: {model_cosine:.6f}")
print(f"Absolute difference: {abs(manual_cosine - model_cosine):.10f}")


# 5. Turn each SMS into one average word vector
print("\n5. BUILD MESSAGE VECTORS")
print("-" * 40)

X_train_vectors = np.array(
    [average_vector(tokens, cbow_model) for tokens in train_tokens]
)

X_test_vectors = np.array(
    [average_vector(tokens, cbow_model) for tokens in test_tokens]
)

print(f"Training message matrix shape: {X_train_vectors.shape}")
print(f"Test message matrix shape: {X_test_vectors.shape}")

print(
    f"Training messages with zero vectors: "
    f"{np.sum(np.all(X_train_vectors == 0, axis=1))}"
)

print(
    f"Test messages with zero vectors: "
    f"{np.sum(np.all(X_test_vectors == 0, axis=1))}"
)


# 6. Train the three models
print("\n6. TRAIN THREE CLASSIFIERS")
print("-" * 40)

rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

logistic_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_train = tfidf_vectorizer.fit_transform(X_train)
tfidf_test = tfidf_vectorizer.transform(X_test)

tfidf_logistic_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

rf_model.fit(X_train_vectors, y_train)
logistic_model.fit(X_train_vectors, y_train)
tfidf_logistic_model.fit(tfidf_train, y_train)

rf_predictions = rf_model.predict(X_test_vectors)
logistic_predictions = logistic_model.predict(X_test_vectors)
tfidf_logistic_predictions = tfidf_logistic_model.predict(tfidf_test)


# 7. Evaluate and compare the models
print("\n7. MODEL EVALUATION")
print("-" * 40)

rf_metrics = print_metrics(
    "Model 1: Mean CBOW + Random Forest",
    y_test,
    rf_predictions
)

logistic_metrics = print_metrics(
    "Model 2: Mean CBOW + Logistic Regression",
    y_test,
    logistic_predictions
)

tfidf_metrics = print_metrics(
    "Model 3: TF-IDF + Logistic Regression",
    y_test,
    tfidf_logistic_predictions
)

print("\nComparison table")
print("-" * 90)

print(
    f"{'Model':45}"
    f"{'Accuracy':>10}"
    f"{'Precision':>11}"
    f"{'Recall':>10}"
    f"{'F1':>10}"
    f"{'False alarms':>14}"
)

for name, metrics in [
    ("Mean CBOW + Random Forest", rf_metrics),
    ("Mean CBOW + Logistic Regression", logistic_metrics),
    ("TF-IDF + Logistic Regression", tfidf_metrics)
]:
    accuracy, precision, recall, f1, false_alarms, _ = metrics

    print(
        f"{name:45}"
        f"{accuracy:>10.3f}"
        f"{precision:>11.3f}"
        f"{recall:>10.3f}"
        f"{f1:>10.3f}"
        f"{false_alarms:>14}"
    )


# Compare the confusion matrices for the two Logistic Regression models
print("\nConfusion matrix for Model 2: Mean CBOW + Logistic Regression")
print("Rows = actual, columns = predicted, order = [spam, ham]")
print(confusion_matrix(
    y_test,
    logistic_predictions,
    labels=["spam", "ham"]
))

print("\nConfusion matrix for Model 3: TF-IDF + Logistic Regression")
print("Rows = actual, columns = predicted, order = [spam, ham]")
print(confusion_matrix(
    y_test,
    tfidf_logistic_predictions,
    labels=["spam", "ham"]
))


# 8. Look at the mistakes made by the Random Forest model
print("\n8. ERROR ANALYSIS: MODEL 1")
print("-" * 40)

error_table = pd.DataFrame({
    "text": X_test.values,
    "actual": y_test.values,
    "predicted": rf_predictions
})

missed_spam = error_table[
    (error_table.actual == "spam")
    & (error_table.predicted == "ham")
]

false_alarms = error_table[
    (error_table.actual == "ham")
    & (error_table.predicted == "spam")
]

print(f"Missed spam count: {len(missed_spam)}")

for i, row in missed_spam.head(5).iterrows():
    print(f"\nMissed spam {i}:")
    print(row.text)

print(f"\nFalse alarm count: {len(false_alarms)}")

for i, row in false_alarms.head(5).iterrows():
    print(f"\nFalse alarm {i}:")
    print(row.text)


# 9. Check what averaging loses about word order
print("\n9. INSPECT AVERAGING AND WORD ORDER")
print("-" * 40)

order_words = [
    word
    for word in ["free", "prize", "claim", "call", "text"]
    if word in cbow_model.wv
]

if len(order_words) < 3:
    order_words = common_words[:3]

first_order = order_words[:3]
second_order = list(reversed(first_order))

message_one = " ".join(first_order)
message_two = " ".join(second_order)

vector_one = average_vector(tokenize(message_one), cbow_model)
vector_two = average_vector(tokenize(message_two), cbow_model)

print(f"Message 1: {message_one}")
print(f"Message 2: {message_two}")

print("\nMean vector for message 1:")
print(vector_one)

print("\nMean vector for message 2:")
print(vector_two)

print(
    f"\nnp.allclose(message_1, message_2): "
    f"{np.allclose(vector_one, vector_two)}"
)


# 10. Test the model on new SMS messages
print("\n10. NEW MESSAGE PREDICTIONS")
print("-" * 40)

new_messages = [
    "Congratulations! You won a free cash prize. Claim it now.",
    "URGENT! Your mobile number has won a reward. Call now to claim.",
    "Hi, I will call you after class.",
    "Can you send me the assignment notes tonight?",
    "I am on my way home, see you soon."
]

new_vectors = np.array([
    average_vector(tokenize(message), cbow_model)
    for message in new_messages
])

new_predictions = rf_model.predict(new_vectors)

for message, prediction in zip(new_messages, new_predictions):
    print(f"\nMessage: {message}")
    print(f"Prediction: {prediction}")

print("\nMost surprising prediction should be discussed after reviewing these outputs.")

print("=" * 70)
print("END OF ASSIGNMENT 5 PRACTICAL OUTPUT")
print("=" * 70)