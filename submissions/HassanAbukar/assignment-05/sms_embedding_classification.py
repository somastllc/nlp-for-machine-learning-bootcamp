
import pandas as pd
from sklearn.model_selection import train_test_split

import re
from nltk.tokenize import word_tokenize

from gensim.models import Word2Vec

import numpy as np

from gensim.models import Word2Vec

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
# Load dataset
df = pd.read_csv("dataset/clean_sms_spam_practice.csv")

print("\n=== 1) EXPLORE AND SPLIT ===")

# Explore dataset
print("Total messages:", len(df))
print("\nLabel counts:")
print(df["label"].value_counts())

# Split dataset
train_text, test_text, train_labels, test_labels = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=7,
    stratify=df["label"]
)

# Spam percentage
train_spam = (train_labels == "spam").mean() * 100
test_spam = (test_labels == "spam").mean() * 100

print("\nTraining messages:", len(train_text))
print("Training spam share:", round(train_spam, 2), "%")

print("\nTesting messages:", len(test_text))
print("Testing spam share:", round(test_spam, 2), "%")


# Task2 Tokenization function
def tokenize(message):
    tokens = word_tokenize(message.lower())
    return [word for word in tokens if re.match(r"\w", word)]

# Example message
message = "Claim your FREE prize now!"

print("\n=== 2) TOKENIZE ===")
print("Before preprocessing:", message)
print("After preprocessing:", tokenize(message))

# Tokenize training and testing messages
train_tokens = [tokenize(message) for message in train_text]
test_tokens = [tokenize(message) for message in test_text]



# Train CBOW
cbow_model = Word2Vec(
    train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,
    epochs=20,
    workers=1,
    seed=7
)

# Train Skip-gram
skipgram_model = Word2Vec(
    train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=1,
    epochs=20,
    workers=1,
    seed=7
)

print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")

print("CBOW vocabulary size:", len(cbow_model.wv))
print("Skip-gram vocabulary size:", len(skipgram_model.wv))

# Choose a word
word = "free"

if word in cbow_model.wv and word in skipgram_model.wv:
    print("\nWord:", word)
    print("CBOW first five coordinates:",
          cbow_model.wv[word][:5].round(3))

    print("Skip-gram first five coordinates:",
          skipgram_model.wv[word][:5].round(3))



# Train CBOW
cbow_model = Word2Vec(
    train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,
    epochs=20,
    workers=1,
    seed=7
)

# Train Skip-gram
skipgram_model = Word2Vec(
    train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=1,
    epochs=20,
    workers=1,
    seed=7
)

print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")

print("CBOW vocabulary size:", len(cbow_model.wv))
print("Skip-gram vocabulary size:", len(skipgram_model.wv))

# Choose a word
word = "free"

if word in cbow_model.wv and word in skipgram_model.wv:
    print("\nWord:", word)
    print("CBOW first five coordinates:",
          cbow_model.wv[word][:5].round(3))

    print("Skip-gram first five coordinates:",
          skipgram_model.wv[word][:5].round(3))




print("\n=== 4) INSPECT THE EMBEDDINGS ===")

# Choose a word
word = "free"

# Find nearest words
if word in cbow_model.wv and word in skipgram_model.wv:

    print("\nCBOW nearest words:")
    print(cbow_model.wv.most_similar(word, topn=5))

    print("\nSkip-gram nearest words:")
    print(skipgram_model.wv.most_similar(word, topn=5))


# Compare cosine similarity
pairs = [("good", "great"), ("free", "win")]

for word1, word2 in pairs:

    if word1 in cbow_model.wv and word2 in cbow_model.wv:

        cbow_score = cbow_model.wv.similarity(word1, word2)

        skipgram_score = skipgram_model.wv.similarity(word1, word2)

        print("\nWords:", word1, "and", word2)
        print("CBOW similarity:", round(cbow_score, 3))
        print("Skip-gram similarity:", round(skipgram_score, 3))


# Manual cosine similarity using CBOW
word1 = "good"
word2 = "great"

if word1 in cbow_model.wv and word2 in cbow_model.wv:

    vector1 = cbow_model.wv[word1]
    vector2 = cbow_model.wv[word2]

    dot_product = np.dot(vector1, vector2)

    length1 = np.linalg.norm(vector1)
    length2 = np.linalg.norm(vector2)

    manual_score = dot_product / (length1 * length2)

    model_score = cbow_model.wv.similarity(word1, word2)

    print("\nManual cosine calculation:")
    print("Dot product:", round(dot_product, 3))
    print("Vector length 1:", round(length1, 3))
    print("Vector length 2:", round(length2, 3))
    print("Manual similarity:", round(manual_score, 3))
    print("Model similarity:", round(model_score, 3))



# Function to average word vectors
def average_vector(tokens, model):

    vectors = [model.wv[word] for word in tokens if word in model.wv]

    if len(vectors) > 0:
        return np.mean(vectors, axis=0)

    return np.zeros(50)


# Create message vectors using CBOW
train_vectors = np.array([
    average_vector(tokens, cbow_model) for tokens in train_tokens
])

test_vectors = np.array([
    average_vector(tokens, cbow_model) for tokens in test_tokens
])


print("\n=== 5) BUILD MESSAGE VECTORS ===")

print("Training matrix shape:", train_vectors.shape)
print("Testing matrix shape:", test_vectors.shape)

# Count test messages with no known words
zero_count = sum(
    len([word for word in tokens if word in cbow_model.wv]) == 0
    for tokens in test_tokens
)

print("Test messages with zero vectors:", zero_count)


# 1. Random Forest with CBOW vectors
rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=7
)

rf_model.fit(train_vectors, train_labels)


# 2. Logistic Regression with CBOW vectors
lr_cbow = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=7
)

lr_cbow.fit(train_vectors, train_labels)


# 3. TF-IDF with Logistic Regression
tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_train = tfidf.fit_transform(train_text)
tfidf_test = tfidf.transform(test_text)

lr_tfidf = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=7
)

lr_tfidf.fit(tfidf_train, train_labels)


print("\n=== 6) TRAIN THREE MODELS ===")

print("Model 1: Random Forest + CBOW - Trained")
print("Model 2: Logistic Regression + CBOW - Trained")
print("Model 3: Logistic Regression + TF-IDF - Trained")



# Make predictions
pred1 = rf_model.predict(test_vectors)
pred2 = lr_cbow.predict(test_vectors)
pred3 = lr_tfidf.predict(tfidf_test)


# Function to calculate scores
def evaluate_model(y_true, y_pred):

    matrix = confusion_matrix(
        y_true, y_pred, labels=["spam", "ham"]
    )

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Spam Precision": precision_score(
            y_true, y_pred, pos_label="spam", zero_division=0
        ),
        "Spam Recall": recall_score(
            y_true, y_pred, pos_label="spam", zero_division=0
        ),
        "Spam F1": f1_score(
            y_true, y_pred, pos_label="spam", zero_division=0
        ),
        "False Alarms": matrix[1, 0]
    }


# Compare three models
results = {
    "Random Forest + CBOW": evaluate_model(test_labels, pred1),
    "Logistic Regression + CBOW": evaluate_model(test_labels, pred2),
    "Logistic Regression + TF-IDF": evaluate_model(test_labels, pred3)
}

print("\n=== 7) EVALUATE AND COMPARE ===")

results_df = pd.DataFrame.from_dict(results, orient="index")
print(results_df.round(3))


# Confusion Matrix for Model 2
print("\nModel 2 - Logistic Regression + CBOW")

matrix2 = confusion_matrix(
    test_labels, pred2, labels=["spam", "ham"]
)

print(pd.DataFrame(
    matrix2,
    index=["Actual Spam", "Actual Ham"],
    columns=["Predicted Spam", "Predicted Ham"]
))


# Confusion Matrix for Model 3
print("\nModel 3 - Logistic Regression + TF-IDF")

matrix3 = confusion_matrix(
    test_labels, pred3, labels=["spam", "ham"]
)

print(pd.DataFrame(
    matrix3,
    index=["Actual Spam", "Actual Ham"],
    columns=["Predicted Spam", "Predicted Ham"]
))



print("\n=== 8) ANALYZE MISTAKES ===")

# Find missed spam messages
missed_spam = test_text[
    (test_labels == "spam") & (pred1 == "ham")
]

# Find false alarms
false_alarms = test_text[
    (test_labels == "ham") & (pred1 == "spam")
]

print("\nMissed Spam Messages:")
for message in missed_spam.head(5):
    print("-", message)

print("\nFalse Alarm Messages:")
for message in false_alarms.head(5):
    print("-", message)



print("\n=== 9) INSPECT THE EFFECT OF AVERAGING ===")

message1 = tokenize("good movie very nice")
message2 = tokenize("very nice movie good")

vector1 = average_vector(message1, cbow_model)
vector2 = average_vector(message2, cbow_model)

print("\nMessage 1:", message1)
print("Mean Vector 1:", vector1)

print("\nMessage 2:", message2)
print("Mean Vector 2:", vector2)

print("\nDo the vectors match?")
print(np.allclose(vector1, vector2))

print("\n=== 9) INSPECT THE EFFECT OF AVERAGING ===")

message1 = tokenize("good movie very nice")
message2 = tokenize("very nice movie good")

vector1 = average_vector(message1, cbow_model)
vector2 = average_vector(message2, cbow_model)

print("\nMessage 1:", message1)
print("Mean Vector 1:", vector1)

print("\nMessage 2:", message2)
print("Mean Vector 2:", vector2)

print("\nDo the vectors match?")
print(np.allclose(vector1, vector2))

print("\n=== 10) PREDICT NEW MESSAGES ===")

new_messages = [
    "Congratulations! You won a free prize. Claim now!",
    "URGENT! You have won cash. Call this number now!",
    "Get a free entry into our weekly lottery!",
    "Hi, are we meeting for lunch today?",
    "I will call you when I arrive home."
]

new_tokens = [tokenize(message) for message in new_messages]

new_vectors = np.array([
    average_vector(tokens, cbow_model)
    for tokens in new_tokens
])

new_predictions = rf_model.predict(new_vectors)

for message, prediction in zip(new_messages, new_predictions):
    print(f"Message: {message}")
    print(f"Prediction: {prediction}")
    print()


