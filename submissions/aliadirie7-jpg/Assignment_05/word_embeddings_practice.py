
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the dataset
df = pd.read_csv("D:/aliadirie7-jpg/Assignment_04/dataset/clean_sms_spam_practice.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Separate features and target
X = df["text"]
y = df["label"]

# 3. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

# 4. Display split information
print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

# 5. Tokenize SMS messages using NLTK
import nltk
from nltk.tokenize import word_tokenize

# nltk.download("punkt_tab")

X_train_tokens = [
    word_tokenize(message.lower())
    for message in X_train
]

X_test_tokens = [
    word_tokenize(message.lower())
    for message in X_test
]

print("\nTokenization completed!")

print("\nOriginal message:")
print(X_train.iloc[0])

print("\nTokenized message:")
print(X_train_tokens[0])

# 6. Train Word2Vec models
from gensim.models import Word2Vec

# CBOW model
cbow_model = Word2Vec(
    sentences=X_train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,
    workers=1,
    seed=7,
    epochs=20
)

# Skip-gram model
skipgram_model = Word2Vec(
    sentences=X_train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=1,
    workers=1,
    seed=7,
    epochs=20
)

print("\nWord2Vec training completed!")

print("CBOW vocabulary size:", len(cbow_model.wv))
print("Skip-gram vocabulary size:", len(skipgram_model.wv))

print("CBOW vector shape:", cbow_model.wv["hello"].shape)

# 7. Explore word similarities
print("\nMost similar words to 'free':")

similar_words = cbow_model.wv.most_similar("free", topn=5)

for word, score in similar_words:
    print(word, score)

print("\nCosine similarity between 'free' and 'call':")
print(cbow_model.wv.similarity("free", "call"))

# 8. Average word vectors to represent messages

import numpy as np

def average_word_vectors(tokens, model):
    vectors = [
        model.wv[word]
        for word in tokens
        if word in model.wv
    ]

    if len(vectors) == 0:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)


# Convert training and testing messages into vectors
X_train_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in X_train_tokens
])

X_test_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in X_test_tokens
])

print("\nMessage vectorization completed!")
print("Training vectors shape:", X_train_vectors.shape)
print("Testing vectors shape:", X_test_vectors.shape)

# 9. Train classifiers using CBOW vectors

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Logistic Regression
cbow_lr = LogisticRegression(max_iter=1000, random_state=7)
cbow_lr.fit(X_train_vectors, y_train)

# Random Forest
cbow_rf = RandomForestClassifier(
    n_estimators=100,
    random_state=7
)
cbow_rf.fit(X_train_vectors, y_train)

print("\nCBOW classification models trained successfully!")
# 10. Evaluate CBOW classification models

from sklearn.metrics import accuracy_score, classification_report

# Predictions
cbow_lr_predictions = cbow_lr.predict(X_test_vectors)
cbow_rf_predictions = cbow_rf.predict(X_test_vectors)

# Logistic Regression results
print("\n===== CBOW + Logistic Regression =====")
print("Accuracy:", accuracy_score(y_test, cbow_lr_predictions))
print(classification_report(y_test, cbow_lr_predictions))

# Random Forest results
print("\n===== CBOW + Random Forest =====")
print("Accuracy:", accuracy_score(y_test, cbow_rf_predictions))
print(classification_report(y_test, cbow_rf_predictions))


# 11. TF-IDF + Logistic Regression baseline
from sklearn.feature_extraction.text import TfidfVectorizer

# Convert text into TF-IDF vectors
tfidf_vectorizer = TfidfVectorizer()

# Fit only on training data
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

# Transform testing data using the same vocabulary
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# Train Logistic Regression
tfidf_lr = LogisticRegression(
    max_iter=1000,
    random_state=7
)

tfidf_lr.fit(X_train_tfidf, y_train)

# Make predictions
tfidf_predictions = tfidf_lr.predict(X_test_tfidf)

# Evaluate the model
print("\n===== TF-IDF + Logistic Regression =====")
print("Accuracy:", accuracy_score(y_test, tfidf_predictions))
print(classification_report(y_test, tfidf_predictions))


# 12. Error Analysis - CBOW + Random Forest

from sklearn.metrics import confusion_matrix

# Create confusion matrix
cm = confusion_matrix(
    y_test,
    cbow_rf_predictions,
    labels=["ham", "spam"]
)

print("\n===== CONFUSION MATRIX =====")
print(cm)

# Find incorrect predictions
errors = X_test[cbow_rf_predictions != y_test]

error_results = pd.DataFrame({
    "Message": errors.values,
    "Actual": y_test[cbow_rf_predictions != y_test].values,
    "Predicted": cbow_rf_predictions[cbow_rf_predictions != y_test]
})

print("\n===== INCORRECT PREDICTIONS =====")
print(error_results.head(10).to_string(index=False))

print("\nTotal incorrect predictions:", len(error_results))



# 13. Test Averaging Order Invariance

words_1 = ["free", "call", "now"]
words_2 = ["now", "free", "call"]

vector_1 = average_word_vectors(words_1, cbow_model)
vector_2 = average_word_vectors(words_2, cbow_model)

print("\n===== AVERAGING ORDER TEST =====")
print("Are the vectors equal?",
      np.allclose(vector_1, vector_2))


# 14. Predict Five New SMS Messages

new_messages = [
    "Hey, are we meeting for lunch today?",
    "Congratulations! You won a free prize. Call now!",
    "Can you send me the class notes?",
    "URGENT! You have won cash. Claim your reward now!",
    "I will call you when I arrive."
]

# Convert messages into CBOW vectors
new_tokens = [
    word_tokenize(message.lower())
    for message in new_messages
]

new_vectors = np.array([
    average_word_vectors(tokens, cbow_model)
    for tokens in new_tokens
])

# Predict using CBOW + Random Forest
new_predictions = cbow_rf.predict(new_vectors)

print("\n===== FIVE NEW SMS PREDICTIONS =====")

for message, prediction in zip(new_messages, new_predictions):
    print(f"Message: {message}")
    print(f"Prediction: {prediction}")
    print("-" * 50)
