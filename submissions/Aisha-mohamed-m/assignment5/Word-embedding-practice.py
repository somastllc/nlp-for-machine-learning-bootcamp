#  SMS Spam Classification with Word Embeddings


import re

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


RANDOM_STATE = 7


df = pd.read_csv("CLEAN_PATH")

print("\n=== 1) EXPLORE AND SPLIT ===")
print("Cleaned messages:", len(df))
print("Columns:", df.columns.tolist())
print("Missing text:", int(df["text"].isna().sum()))
print("Duplicate text:", int(df["text"].duplicated().sum()))
print("Label counts:")
print(df["label"].value_counts().to_string())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=7,
    stratify=df["label"],
)

print("\n=== 1B) STRATIFIED TRAIN/TEST SPLIT ===")
print("Training messages:", len(X_train))
print("Training spam:", int((y_train == "spam").sum()))
print("Training ham:", int((y_train == "ham").sum()))
print("Training spam share:", round((y_train == "spam").mean() * 100, 2), "%")

print("Test messages:", len(X_test))
print("Test spam:", int((y_test == "spam").sum()))
print("Test ham:", int((y_test == "ham").sum()))
print("Test spam share:", round((y_test == "spam").mean() * 100, 2), "%")


# --------------------------------
# 2) TOKENIZE
# --------------------------------

def tokenize(message):
    tokens = word_tokenize(message.lower())
    return [token for token in tokens if re.match(r"\w", token)]


train_tokens = [tokenize(message) for message in X_train]
test_tokens = [tokenize(message) for message in X_test]

print("\n=== 2) TOKENIZE ===")

example_message = X_train.iloc[0]

print("Original message:")
print(example_message)

print("\nAfter preprocessing:")
print(tokenize(example_message))

print("\nToken count:", len(tokenize(example_message)))
print("Rules: lowercase text and remove punctuation/non-word tokens.")



# --------------------------------
# 3) TRAIN CBOW AND SKIP-GRAM
# --------------------------------

cbow_model = Word2Vec(
    sentences=train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,                 # CBOW
    epochs=20,
    workers=1,
    seed=RANDOM_STATE,
)

skipgram_model = Word2Vec(
    sentences=train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=1,                 # Skip-gram
    epochs=20,
    workers=1,
    seed=RANDOM_STATE,
)

cbow_vectors = cbow_model.wv
skipgram_vectors = skipgram_model.wv

print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")

print("CBOW vocabulary size:", len(cbow_vectors))
print("Skip-gram vocabulary size:", len(skipgram_vectors))

# Choose a word known by both models
chosen_word = None

for word in cbow_vectors.index_to_key:
    if word in skipgram_vectors:
        chosen_word = word
        break

if chosen_word is not None:
    print("\nChosen word:", chosen_word)

    print("CBOW first five coordinates:")
    print(cbow_vectors[chosen_word][:5].round(4))

    print("Skip-gram first five coordinates:")
    print(skipgram_vectors[chosen_word][:5].round(4))
else:
    print("No common word was found between the two vocabularies.")





# --------------------------------
# 4) INSPECT THE EMBEDDINGS
# --------------------------------

print("\n=== 4) INSPECT THE EMBEDDINGS ===")

# 4.1 Nearest neighbors
print("\nCBOW nearest neighbors for:", chosen_word)

cbow_neighbors = cbow_vectors.most_similar(
    chosen_word,
    topn=5
)

for word, similarity in cbow_neighbors:
    print(word, "->", round(float(similarity), 4))


print("\nSkip-gram nearest neighbors for:", chosen_word)

skipgram_neighbors = skipgram_vectors.most_similar(
    chosen_word,
    topn=5
)

for word, similarity in skipgram_neighbors:
    print(word, "->", round(float(similarity), 4))


# --------------------------------
# 4.2 Cosine similarities
# --------------------------------

# Choose two pairs of words known by both models
candidate_pairs = [
    ("good", "great"),
    ("good", "free"),
    ("free", "win"),
    ("home", "house"),
    ("call", "phone"),
    ("claim", "prize"),
]

known_pairs = []

for first, second in candidate_pairs:
    if (
        first in cbow_vectors
        and second in cbow_vectors
        and first in skipgram_vectors
        and second in skipgram_vectors
    ):
        known_pairs.append((first, second))

    if len(known_pairs) == 2:
        break


print("\nCosine similarities:")

for first, second in known_pairs:

    cbow_similarity = cbow_vectors.similarity(
        first,
        second
    )

    skipgram_similarity = skipgram_vectors.similarity(
        first,
        second
    )

    print(
        f"{first} vs {second} | "
        f"CBOW: {cbow_similarity:.4f} | "
        f"Skip-gram: {skipgram_similarity:.4f}"
    )


# --------------------------------
# 4.3 Manual cosine calculation
# --------------------------------

if known_pairs:

    first, second = known_pairs[0]

    vector1 = cbow_vectors[first]
    vector2 = cbow_vectors[second]

    dot_product = np.dot(vector1, vector2)

    length1 = np.linalg.norm(vector1)
    length2 = np.linalg.norm(vector2)

    manual_cosine = dot_product / (length1 * length2)

    model_cosine = cbow_vectors.similarity(
        first,
        second
    )

    print("\n=== MANUAL COSINE CALCULATION ===")

    print("First word:", first)
    print("Second word:", second)

    print("Dot product:", round(float(dot_product), 6))

    print(
        f"Length of {first}:",
        round(float(length1), 6)
    )

    print(
        f"Length of {second}:",
        round(float(length2), 6)
    )

    print(
        "Manual cosine:",
        round(float(manual_cosine), 6)
    )

    print(
        "Word2Vec cosine:",
        round(float(model_cosine), 6)
    )

    print(
        "Values match:",
        np.isclose(manual_cosine, model_cosine)
    )


# --------------------------------
# 4.4 Interpretation
# --------------------------------

print("\nInterpretation:")
print(
    "Words can become nearest neighbors when they appear "
    "in similar contexts. This does not necessarily mean "
    "that the words have exactly the same meaning."
)


# --------------------------------
# 5) AVERAGE CBOW WORD VECTORS
# --------------------------------

def average_vector(tokens, model):
    vectors = []

    for token in tokens:
        if token in model.wv:
            vectors.append(model.wv[token])

    if len(vectors) == 0:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)


X_train_embeddings = np.vstack(
    [average_vector(tokens, cbow_model) for tokens in train_tokens]
)

X_test_embeddings = np.vstack(
    [average_vector(tokens, cbow_model) for tokens in test_tokens]
)

# Count test messages whose vector is all zeros
zero_test_vectors = np.sum(
    np.all(X_test_embeddings == 0, axis=1)
)

print("\n=== 5) AVERAGE CBOW WORD VECTORS ===")

print("Training embedding shape:", X_train_embeddings.shape)
print("Test embedding shape:", X_test_embeddings.shape)
print("Test messages with all-zero vector:", zero_test_vectors)

# --------------------------------
# 6) TRAIN THREE CLASSIFIERS
# --------------------------------

print("\n=== 6) TRAIN THREE CLASSIFIERS ===")

# Model 1: Mean CBOW vectors + Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)

rf_model.fit(X_train_embeddings, y_train)
rf_predictions = rf_model.predict(X_test_embeddings)


# Model 2: Mean CBOW vectors + Logistic Regression
lr_embedding_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=RANDOM_STATE,
)

lr_embedding_model.fit(X_train_embeddings, y_train)
lr_embedding_predictions = lr_embedding_model.predict(X_test_embeddings)


# Model 3: TF-IDF + Logistic Regression
tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

lr_tfidf_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=RANDOM_STATE,
)

lr_tfidf_model.fit(X_train_tfidf, y_train)
lr_tfidf_predictions = lr_tfidf_model.predict(X_test_tfidf)


print("\nModel 1 - Random Forest")
print("Prediction count:", len(rf_predictions))

print("\nModel 2 - Logistic Regression with CBOW")
print("Prediction count:", len(lr_embedding_predictions))

print("\nModel 3 - Logistic Regression with TF-IDF")
print("TF-IDF shape:", X_train_tfidf.shape)
print("Prediction count:", len(lr_tfidf_predictions))

# --------------------------------
# 7) EVALUATE AND COMPARE MODELS
# --------------------------------

def evaluate_model(name, y_true, predictions):
    accuracy = accuracy_score(y_true, predictions)

    spam_precision = precision_score(
        y_true,
        predictions,
        pos_label="spam",
        zero_division=0,
    )

    spam_recall = recall_score(
        y_true,
        predictions,
        pos_label="spam",
        zero_division=0,
    )

    spam_f1 = f1_score(
        y_true,
        predictions,
        pos_label="spam",
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=["ham", "spam"],
    )

    # False alarms = ham messages incorrectly predicted as spam
    false_alarms = cm[0, 1]

    print(f"\n{name}")
    print("Accuracy:", round(accuracy, 4))
    print("Spam precision:", round(spam_precision, 4))
    print("Spam recall:", round(spam_recall, 4))
    print("Spam F1:", round(spam_f1, 4))
    print("False alarms:", false_alarms)

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Spam Precision": spam_precision,
        "Spam Recall": spam_recall,
        "Spam F1": spam_f1,
        "False Alarms": false_alarms,
    }


print("\n=== 7) MODEL EVALUATION ===")

results = []

results.append(
    evaluate_model(
        "Model 1 - Random Forest + CBOW",
        y_test,
        rf_predictions,
    )
)

results.append(
    evaluate_model(
        "Model 2 - Logistic Regression + CBOW",
        y_test,
        lr_embedding_predictions,
    )
)

results.append(
    evaluate_model(
        "Model 3 - Logistic Regression + TF-IDF",
        y_test,
        lr_tfidf_predictions,
    )
)


# Comparison table
results_df = pd.DataFrame(results)

print("\n=== MODEL COMPARISON ===")
print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Spam Precision": "{:.4f}".format,
            "Spam Recall": "{:.4f}".format,
            "Spam F1": "{:.4f}".format,
        },
    )
)


# Confusion matrix for Model 2
cm_model_2 = confusion_matrix(
    y_test,
    lr_embedding_predictions,
    labels=["ham", "spam"],
)

print("\n=== CONFUSION MATRIX - MODEL 2 ===")
print("Rows = Actual | Columns = Predicted")
print("              Predicted")
print("              ham    spam")
print(f"Actual ham    {cm_model_2[0, 0]:4d}   {cm_model_2[0, 1]:4d}")
print(f"Actual spam   {cm_model_2[1, 0]:4d}   {cm_model_2[1, 1]:4d}")


# Confusion matrix for Model 3
cm_model_3 = confusion_matrix(
    y_test,
    lr_tfidf_predictions,
    labels=["ham", "spam"],
)

print("\n=== CONFUSION MATRIX - MODEL 3 ===")
print("Rows = Actual | Columns = Predicted")
print("              Predicted")
print("              ham    spam")
print(f"Actual ham    {cm_model_3[0, 0]:4d}   {cm_model_3[0, 1]:4d}")
print(f"Actual spam   {cm_model_3[1, 0]:4d}   {cm_model_3[1, 1]:4d}")


print("\nInterpretation:")
print(
    "Model 2 and Model 3 use the same Logistic Regression classifier "
    "but different text representations. Model 2 uses averaged CBOW "
    "word embeddings, while Model 3 uses TF-IDF unigram and bigram "
    "features. Therefore, differences in performance show how the "
    "choice of text representation affects classification."
)

# --------------------------------
# 8) MISSED SPAM AND FALSE ALARMS
# --------------------------------

print("\n=== 8) MISSED SPAM AND FALSE ALARMS ===")

# Missed spam:
# Actual = spam, but predicted = ham
missed_spam_mask = (y_test == "spam") & (rf_predictions == "ham")

missed_spam = X_test[missed_spam_mask]

print("\n--- MISSED SPAM (up to 5) ---")

if len(missed_spam) == 0:
    print("No missed spam messages.")
else:
    for i, message in enumerate(missed_spam.head(5), start=1):
        print(f"\n{i}. {message}")


# False alarms:
# Actual = ham, but predicted = spam
false_alarm_mask = (y_test == "ham") & (rf_predictions == "spam")

false_alarms = X_test[false_alarm_mask]

print("\n--- FALSE ALARMS (up to 5) ---")

if len(false_alarms) == 0:
    print("No false alarms.")
else:
    for i, message in enumerate(false_alarms.head(5), start=1):
        print(f"\n{i}. {message}")


print("\n--- PATTERN ANALYSIS ---")

print(
    "Missed spam messages may be difficult to detect when they use "
    "ordinary language, contain few obvious spam keywords, or resemble "
    "normal conversations."
)

print(
    "False alarms may occur when legitimate messages contain words or "
    "phrases that are common in spam, such as promotional language, "
    "offers, money-related terms, or urgent wording."
)

# --------------------------------
# 9) WORD ORDER TEST
# --------------------------------

print("\n=== 9) WORD ORDER TEST ===")

# Same words, different order
message_1 = "free prize claim now"
message_2 = "now claim prize free"

print("\nMessage 1:")
print(message_1)

print("\nMessage 2:")
print(message_2)


# Convert each message into an average CBOW vector
vector_1 = average_vector(message_1, cbow_model)
vector_2 = average_vector(message_2, cbow_model)

print("\nVector for Message 1:")
print(np.round(vector_1, 4))

print("\nVector for Message 2:")
print(np.round(vector_2, 4))


# Check whether the two vectors are equal
same_vectors = np.allclose(vector_1, vector_2)

print("\nAre the two vectors equal?")
print(same_vectors)


print("\n--- EXPLANATION ---")

if same_vectors:
    print(
        "The two messages have the same words but different word order. "
        "Their averaged Word2Vec vectors are equal because averaging does not "
        "preserve word order."
    )
else:
    print(
        "The two messages have different averaged vectors. "
        "This may happen if some words are out of vocabulary."
    )

print(
    "This shows a limitation of averaged word embeddings: "
    "they capture word information but lose the sequence/order of words."
)



# --------------------------------
# 10) USER-WRITTEN MESSAGES
# --------------------------------

print("\n=== 10) USER-WRITTEN MESSAGES ===")

# Five new messages written by the user
# At least two spam and two ham messages
user_messages = [
    "Congratulations! You won a free prize. Claim now.",
    "URGENT! You have won 1000 pounds. Call now.",
    "Can you send me the notes from today's class?",
    "I will call you when I reach home.",
    "Free entry in our competition. Text WIN now.",
]


# Convert user messages into CBOW average vectors
user_vectors = np.vstack([
    average_vector(message, cbow_model)
    for message in user_messages
])


# Predict using Model 1: Random Forest + CBOW
user_predictions = rf_model.predict(user_vectors)


# Display predictions
print("\n--- PREDICTIONS ---")

for i, (message, prediction) in enumerate(
    zip(user_messages, user_predictions),
    start=1
):
    print(f"\n{i}. Message: {message}")
    print(f"   Prediction: {prediction}")


# Count predictions
spam_count = np.sum(user_predictions == "spam")
ham_count = np.sum(user_predictions == "ham")

print("\n--- SUMMARY ---")
print(f"Predicted spam messages: {spam_count}")
print(f"Predicted ham messages: {ham_count}")


# Identify potentially surprising predictions
print("\n--- SURPRISING / BORDERLINE CASES ---")
print(
    "Review the predictions above and identify any message whose "
    "prediction is unexpected based on its content."
)