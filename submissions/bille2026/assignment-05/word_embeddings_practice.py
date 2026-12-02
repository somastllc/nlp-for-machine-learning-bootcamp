# ==========================================
# ASSIGNMENT 5 - WORD EMBEDDINGS
# TASK 1 - EXPLORE AND SPLIT
# ==========================================

import pandas as pd
import numpy as np
import nltk
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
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

# Load cleaned dataset
df = pd.read_csv("dataset/clean_sms_spam_practice.csv")

print("\n" + "=" * 60)
print("TASK 1 - EXPLORE AND SPLIT")
print("=" * 60)

# Print dataset information
print("\nNumber of cleaned messages:")
print(len(df))

print("\nLabel counts:")
print(df["label"].value_counts())

# Separate features and target
X = df["text"]
y = df["label"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

# Calculate spam percentages
train_spam_share = (y_train == "spam").mean() * 100
test_spam_share = (y_test == "spam").mean() * 100

# Print split information
print("\nTraining set size:")
print(len(X_train))

print("\nTesting set size:")
print(len(X_test))

print("\nTraining label counts:")
print(y_train.value_counts())

print("\nTesting label counts:")
print(y_test.value_counts())

print(f"\nTraining spam share: {train_spam_share:.2f}%")
print(f"Testing spam share: {test_spam_share:.2f}%")


# ==========================================
# TASK 2 - TOKENIZE
# ==========================================

print("\n" + "=" * 60)
print("TASK 2 - TOKENIZE")
print("=" * 60)

# Download tokenizer data
nltk.download("punkt")
nltk.download("punkt_tab")

# Select one SMS message
sample_message = X_train.iloc[0]

# Tokenize the original message
tokens = word_tokenize(sample_message)

# Preprocessing: lowercase and remove punctuation
clean_tokens = [
    token.lower()
    for token in tokens
    if token.isalnum()
]

print("\nOriginal message:")
print(sample_message)

print("\nTokens after preprocessing:")
print(clean_tokens)



# ==========================================
# TASK 3 - TRAIN CBOW AND SKIP-GRAM
# ==========================================

print("\n" + "=" * 60)
print("TASK 3 - TRAIN CBOW AND SKIP-GRAM")
print("=" * 60)

# Preprocessing function
def preprocess_message(message):
    tokens = word_tokenize(str(message))
    return [
        token.lower()
        for token in tokens
        if token.isalnum()
    ]

# Prepare training sentences only
train_sentences = [
    preprocess_message(message)
    for message in X_train
]

# Train CBOW model
cbow_model = Word2Vec(
    sentences=train_sentences,
    vector_size=50,
    window=3,
    min_count=2,
    workers=1,
    sg=0,
    seed=7,
    epochs=20
)

# Train Skip-gram model
skipgram_model = Word2Vec(
    sentences=train_sentences,
    vector_size=50,
    window=3,
    min_count=2,
    workers=1,
    sg=1,
    seed=7,
    epochs=20
)

# Print vocabulary sizes
print("\nCBOW vocabulary size:")
print(len(cbow_model.wv))

print("\nSkip-gram vocabulary size:")
print(len(skipgram_model.wv))

# Display first five coordinates of a selected word
selected_word = "call"

if selected_word in cbow_model.wv:
    print(f"\nFirst five CBOW coordinates for '{selected_word}':")
    print(cbow_model.wv[selected_word][:5])

if selected_word in skipgram_model.wv:
    print(f"\nFirst five Skip-gram coordinates for '{selected_word}':")
    print(skipgram_model.wv[selected_word][:5])



# ==========================================
# TASK 4 - EXPLORE WORD SIMILARITY
# ==========================================

import numpy as np

print("\n" + "=" * 60)
print("TASK 4 - EXPLORE WORD SIMILARITY")
print("=" * 60)

# 1. Find nearest neighbors for a common word
selected_word = "call"

print(f"\nCBOW nearest neighbors for '{selected_word}':")
print(cbow_model.wv.most_similar(selected_word, topn=5))

print(f"\nSkip-gram nearest neighbors for '{selected_word}':")
print(skipgram_model.wv.most_similar(selected_word, topn=5))


# 2. Calculate cosine similarities for two word pairs
word_pairs = [
    ("call", "free"),
    ("call", "now")
]

for word1, word2 in word_pairs:

    print(f"\nWord pair: {word1} - {word2}")

    print("CBOW similarity:")
    print(cbow_model.wv.similarity(word1, word2))

    print("Skip-gram similarity:")
    print(skipgram_model.wv.similarity(word1, word2))


# 3. Manually calculate cosine similarity using CBOW
word1 = "call"
word2 = "free"

v1 = cbow_model.wv[word1]
v2 = cbow_model.wv[word2]

dot_product = np.dot(v1, v2)

norm_v1 = np.linalg.norm(v1)
norm_v2 = np.linalg.norm(v2)

manual_cosine = dot_product / (norm_v1 * norm_v2)

model_cosine = cbow_model.wv.similarity(word1, word2)

print("\nManual cosine similarity calculation:")
print("Dot product:", dot_product)
print("Length of first vector:", norm_v1)
print("Length of second vector:", norm_v2)
print("Manual cosine similarity:", manual_cosine)
print("Word2Vec cosine similarity:", model_cosine)



# ==========================================
# TASK 5 - CREATE MEAN WORD VECTORS
# ==========================================

print("\n" + "=" * 60)
print("TASK 5 - CREATE MEAN WORD VECTORS")
print("=" * 60)

# Function to create a mean word vector
def mean_vector(message, model, vector_size=50):

    tokens = preprocess_message(message)

    known_vectors = [
        model.wv[word]
        for word in tokens
        if word in model.wv
    ]

    # Return zero vector if no known words
    if len(known_vectors) == 0:
        return np.zeros(vector_size)

    return np.mean(known_vectors, axis=0)


# Create vectors for training messages
X_train_vectors = np.array([
    mean_vector(message, cbow_model)
    for message in X_train
])

# Create vectors for testing messages
X_test_vectors = np.array([
    mean_vector(message, cbow_model)
    for message in X_test
])

# Print matrix shapes
print("\nTraining vectors shape:")
print(X_train_vectors.shape)

print("\nTesting vectors shape:")
print(X_test_vectors.shape)

# Count test messages with no known tokens
zero_vectors_count = np.sum(
    np.all(X_test_vectors == 0, axis=1)
)

print("\nTest messages with no known tokens:")
print(zero_vectors_count)



# ==========================================
# TASK 6 - TRAIN CLASSIFICATION MODELS
# ==========================================

print("\n" + "=" * 60)
print("TASK 6 - TRAIN CLASSIFICATION MODELS")
print("=" * 60)

# Model 1: Random Forest + Mean CBOW vectors
rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=7
)

rf_model.fit(X_train_vectors, y_train)

print("\nModel 1: Random Forest + Mean CBOW")
print("Training completed.")


# Model 2: Logistic Regression + Mean CBOW vectors
lr_cbow_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=7
)

lr_cbow_model.fit(X_train_vectors, y_train)

print("\nModel 2: Logistic Regression + Mean CBOW")
print("Training completed.")


# Model 3: TF-IDF + Logistic Regression
tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

lr_tfidf_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=7
)

lr_tfidf_model.fit(X_train_tfidf, y_train)

print("\nModel 3: TF-IDF + Logistic Regression")
print("Training completed.")


# Print feature matrix shapes
print("\nTF-IDF training shape:")
print(X_train_tfidf.shape)

print("\nTF-IDF testing shape:")
print(X_test_tfidf.shape)



# ==========================================
# TASK 7 - EVALUATE MODELS
# ==========================================

print("\n" + "=" * 60)
print("TASK 7 - EVALUATE MODELS")
print("=" * 60)

# Make predictions
y_pred_rf = rf_model.predict(X_test_vectors)

y_pred_lr_cbow = lr_cbow_model.predict(X_test_vectors)

y_pred_lr_tfidf = lr_tfidf_model.predict(X_test_tfidf)


# Evaluation function
def evaluate_model(model_name, y_true, y_pred):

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

    print(f"\n{model_name}")
    print("-" * 40)
    print(f"Accuracy:       {accuracy:.4f}")
    print(f"Spam Precision: {precision:.4f}")
    print(f"Spam Recall:    {recall:.4f}")
    print(f"Spam F1:        {f1:.4f}")
    print(f"False Alarms:   {false_alarms}")

    return cm


# Evaluate all three models
cm_rf = evaluate_model(
    "Model 1: Random Forest + Mean CBOW",
    y_test,
    y_pred_rf
)

cm_lr_cbow = evaluate_model(
    "Model 2: Logistic Regression + Mean CBOW",
    y_test,
    y_pred_lr_cbow
)

cm_lr_tfidf = evaluate_model(
    "Model 3: Logistic Regression + TF-IDF",
    y_test,
    y_pred_lr_tfidf
)


# Print confusion matrices for models 2 and 3
print("\nModel 2 Confusion Matrix")
print("Rows = Actual [ham, spam]")
print("Columns = Predicted [ham, spam]")
print(cm_lr_cbow)

print("\nModel 3 Confusion Matrix")
print("Rows = Actual [ham, spam]")
print("Columns = Predicted [ham, spam]")
print(cm_lr_tfidf)



# ==========================================
# TASK 8 - ERROR ANALYSIS
# ==========================================

print("\n" + "=" * 60)
print("TASK 8 - ERROR ANALYSIS")
print("=" * 60)

# Create a dataframe for error analysis
error_analysis = pd.DataFrame({
    "message": X_test.values,
    "actual": y_test.values,
    "predicted": y_pred_rf
})

# Find missed spam messages
missed_spam = error_analysis[
    (error_analysis["actual"] == "spam") &
    (error_analysis["predicted"] == "ham")
]

# Find false alarms
false_alarms = error_analysis[
    (error_analysis["actual"] == "ham") &
    (error_analysis["predicted"] == "spam")
]

# Print up to five missed spam messages
print("\n5 MISSED SPAM MESSAGES:")
if len(missed_spam) == 0:
    print("No missed spam messages.")
else:
    for message in missed_spam["message"].head(5):
        print(message)

# Print up to five false alarms
print("\n5 FALSE ALARMS:")
if len(false_alarms) == 0:
    print("No false alarms.")
else:
    for message in false_alarms["message"].head(5):
        print(message)

# Print total error counts
print("\nTotal missed spam messages:")
print(len(missed_spam))

print("\nTotal false alarms:")
print(len(false_alarms))




# ==========================================
# TASK 9 - COMPARE WORD ORDER
# ==========================================

print("\n" + "=" * 60)
print("TASK 9 - COMPARE WORD ORDER")
print("=" * 60)

message1 = "free call now"
message2 = "now free call"

# Convert messages into mean vectors
vector1 = mean_vector(message1, cbow_model)
vector2 = mean_vector(message2, cbow_model)

print("\nMessage 1:")
print(message1)

print("\nMessage 2:")
print(message2)

print("\nMean vector 1:")
print(vector1)

print("\nMean vector 2:")
print(vector2)

# Compare the two vectors
print("\nAre the vectors approximately equal?")
print(np.allclose(vector1, vector2))




# ==========================================
# TASK 10 - TEST YOUR OWN MESSAGES
# ==========================================

print("\n" + "=" * 60)
print("TASK 10 - TEST YOUR OWN MESSAGES")
print("=" * 60)

# Create five new messages
my_messages = [
    "Congratulations! You have won a free prize. Call now!",
    "URGENT! Claim your cash reward today. Reply YES.",
    "Hey, how are you doing today?",
    "I will meet you at university tomorrow.",
    "Your account has been selected for a special offer."
]

# Convert messages into mean CBOW vectors
my_message_vectors = np.array([
    mean_vector(message, cbow_model)
    for message in my_messages
])

# Predict using Model 1: Random Forest + Mean CBOW
my_predictions = rf_model.predict(my_message_vectors)

# Display predictions
for message, prediction in zip(my_messages, my_predictions):

    print("\nMessage:")
    print(message)

    print("Predicted label:")
    print(prediction)
