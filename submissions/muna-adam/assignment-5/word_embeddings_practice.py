# Assignment 5: Word Embeddings

# Step 1: Import required libraries
import re
import nltk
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

# Download NLTK tokenizer data if not already installed
nltk.download("punkt_tab", quiet=True)

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 42

# TASK 1: Explore and Split Dataset


df = pd.read_csv(DATA_PATH)


X = df["text"]
y = df["label"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)


print("\nTraining size:", len(X_train))
print("Testing size:", len(X_test))


print("\nTraining label distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting label distribution:")
print(y_test.value_counts(normalize=True) * 100)


# TASK 2: Tokenize Messages


def tokenize_text(text):
    tokens = word_tokenize(text.lower())

    tokens = [
        word for word in tokens
        if any(char.isalnum() for char in word)
    ]

    return tokens


train_tokens = X_train.apply(tokenize_text)
test_tokens = X_test.apply(tokenize_text)

print("\n=== 2) TOKENIZATION ===")

sample_message = X_train.iloc[0]

print("\nBefore preprocessing:")
print(sample_message)

print("\nAfter preprocessing:")
print(tokenize_text(sample_message))

print("\nTraining messages tokenized:", len(train_tokens))
print("Testing messages tokenized:", len(test_tokens))


# TASK 3: Train CBOW and Skip-gram


sentences = train_tokens.tolist()


cbow_model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=2,
    workers=1,
    seed=7,
    epochs=20,
    sg=0
)


skipgram_model = Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=2,
    workers=1,
    seed=7,
    epochs=20,
    sg=1
)


print("\n=== 3) TRAIN CBOW AND SKIP-GRAM ===")

print("CBOW vocabulary size:", len(cbow_model.wv))
print("Skip-gram vocabulary size:", len(skipgram_model.wv))


word = "you"

print("\nSelected word:", word)


print("\nCBOW first five coordinates:")
print(cbow_model.wv[word][:5])

print("\nSkip-gram first five coordinates:")
print(skipgram_model.wv[word][:5])

# TASK 4: Inspect the Embeddings

print("\n=== 4) INSPECT THE EMBEDDINGS ===")

word = "you"


if word in cbow_model.wv and word in skipgram_model.wv:

    
    print("\nCBOW nearest neighbors of", word)
    print(cbow_model.wv.most_similar(word, topn=5))

    print("\nSkip-gram nearest neighbors of", word)
    print(skipgram_model.wv.most_similar(word, topn=5))

else:
    print("Selected word is not available in both models.")



word_pairs = [
    ("you", "your"),
    ("call", "now")
]


for word1, word2 in word_pairs:

    print(f"\nSimilarity between '{word1}' and '{word2}':")

    if (word1 in cbow_model.wv and word2 in cbow_model.wv
            and word1 in skipgram_model.wv
            and word2 in skipgram_model.wv):

        cbow_similarity = cbow_model.wv.similarity(word1, word2)
        skipgram_similarity = skipgram_model.wv.similarity(word1, word2)

        print("CBOW similarity:", cbow_similarity)
        print("Skip-gram similarity:", skipgram_similarity)

    else:
        print("One or both words are not in the vocabulary.")


word1 = "you"
word2 = "your"

if (word1 in cbow_model.wv and word2 in cbow_model.wv):

    vector1 = cbow_model.wv[word1]
    vector2 = cbow_model.wv[word2]

    dot_product = np.dot(vector1, vector2)

    length1 = np.linalg.norm(vector1)
    length2 = np.linalg.norm(vector2)

    manual_similarity = dot_product / (length1 * length2)

    model_similarity = cbow_model.wv.similarity(word1, word2)

    print("\n=== MANUAL COSINE SIMILARITY ===")
    print("Dot product:", dot_product)
    print("Vector 1 length:", length1)
    print("Vector 2 length:", length2)
    print("Manual similarity:", manual_similarity)
    print("Model similarity:", model_similarity)

    print(
        "Results match:",
        np.isclose(manual_similarity, model_similarity)
    )

# TASK 5: Build Message Vectors

print("\n=== 5) BUILD MESSAGE VECTORS ===")


def message_to_vector(tokens, model):

  
    known_vectors = [
        model.wv[word]
        for word in tokens
        if word in model.wv
    ]


    if len(known_vectors) == 0:
        return np.zeros(model.vector_size)

    return np.mean(known_vectors, axis=0)



X_train_vectors = np.array([
    message_to_vector(tokens, cbow_model)
    for tokens in train_tokens
])


X_test_vectors = np.array([
    message_to_vector(tokens, cbow_model)
    for tokens in test_tokens
])



print("\nTraining vectors shape:", X_train_vectors.shape)
print("Testing vectors shape:", X_test_vectors.shape)



zero_vector_count = np.sum(
    np.all(X_test_vectors == 0, axis=1)
)

print(
    "\nTest messages with zero vectors:",
    zero_vector_count
)

# TASK 6: Train Three Models

print("\n=== 6) TRAIN THREE MODELS ===")


# MODEL 1: CBOW + Random Forest

model1 = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=7
)

model1.fit(X_train_vectors, y_train)

# MODEL 2: CBOW + Logistic Regression

model2 = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=7
)

model2.fit(X_train_vectors, y_train)

# MODEL 3: TF-IDF + Logistic Regression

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
    random_state=7
)

model3.fit(X_train_tfidf, y_train)

# TASK 7: Evaluate and Compare

print("\n=== 7) EVALUATE AND COMPARE ===")


pred1 = model1.predict(X_test_vectors)
pred2 = model2.predict(X_test_vectors)
pred3 = model3.predict(X_test_tfidf)



def evaluate_model(name, y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, pos_label="spam", zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, pos_label="spam", zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, pos_label="spam", zero_division=0
    )

    cm = confusion_matrix(
        y_true, y_pred, labels=["ham", "spam"]
    )

    false_alarms = cm[0][1]

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Spam Precision": precision,
        "Spam Recall": recall,
        "Spam F1": f1,
        "False Alarms": false_alarms
    }


# Evaluate all three models
results = [
    evaluate_model("CBOW + Random Forest", y_test, pred1),
    evaluate_model("CBOW + Logistic Regression", y_test, pred2),
    evaluate_model("TF-IDF + Logistic Regression", y_test, pred3)
]


results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(results_df.to_string(index=False))


# Confusion matrix for Model 2
print("\nConfusion Matrix - Model 2")

cm2 = confusion_matrix(
    y_test, pred2, labels=["ham", "spam"]
)

print("                 Predicted")
print("                 Ham    Spam")
print("Actual Ham      ", cm2[0])
print("Actual Spam     ", cm2[1])


# Confusion matrix for Model 3
print("\nConfusion Matrix - Model 3")

cm3 = confusion_matrix(
    y_test, pred3, labels=["ham", "spam"]
)

print("                 Predicted")
print("                 Ham    Spam")
print("Actual Ham      ", cm3[0])
print("Actual Spam     ", cm3[1])

# TASK 8: ANALYZE MISTAKES

print("\n=== 8) ANALYZE MISTAKES ===")


mistakes_df = pd.DataFrame({
    "message": X_test.values,
    "actual": y_test.values,
    "predicted": pred1
})

# Missed spam messages
missed_spam = mistakes_df[
    (mistakes_df["actual"] == "spam") &
    (mistakes_df["predicted"] == "ham")
]

# False alarms
false_alarms = mistakes_df[
    (mistakes_df["actual"] == "ham") &
    (mistakes_df["predicted"] == "spam")
]

print("\nMissed spam messages:")
print(missed_spam["message"].head(5).to_string(index=False))

print("\nFalse alarm messages:")
print(false_alarms["message"].head(5).to_string(index=False))

# TASK 9: INSPECT THE EFFECT OF AVERAGING

print("\n=== 9) INSPECT THE EFFECT OF AVERAGING ===")

message1 = ["you", "call", "me", "now"]
message2 = ["now", "me", "call", "you"]

# Convert both messages into mean vectors
vector1 = message_to_vector(message1, cbow_model)
vector2 = message_to_vector(message2, cbow_model)

print("\nMessage 1:", message1)
print("Message 2:", message2)

print("\nMessage 1 mean vector:")
print(vector1)

print("\nMessage 2 mean vector:")
print(vector2)


print("\nDo vectors match?")
print(np.allclose(vector1, vector2))

# TASK 10: PREDICT NEW MESSAGES

print("\n=== 10) PREDICT NEW MESSAGES ===")

new_messages = [
    "Congratulations! You have won a free prize. Call now",
    "Claim your cash reward today. Click this link",
    "Hey, how are you doing today?",
    "I will meet you tomorrow at the office",
    "Are you coming home for dinner tonight?"
]


for message in new_messages:

    tokens = tokenize_text(message)


    message_vector = message_to_vector(tokens, cbow_model)


    message_vector = message_vector.reshape(1, -1)

    prediction = model1.predict(message_vector)[0]

    print("\nMessage:", message)
    print("Tokens:", tokens)
    print("Prediction:", prediction)