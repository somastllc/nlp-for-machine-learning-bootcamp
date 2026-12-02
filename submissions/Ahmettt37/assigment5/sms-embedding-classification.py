
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.tokenize import word_tokenize
import re
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix)

# Load the cleaned dataset

DATA_PATH = "submissions/Ahmettt37/assigment4/clean_sms_spam.csv"
df = pd.read_csv(DATA_PATH)

# Print total number of messages
print("Total messages:", len(df))

# Print label counts
print("\nLabel counts:")
print(df["label"].value_counts())

# Split features and labels
X = df["text"]
y = df["label"]

# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

# Print split sizes
print("\nTraining messages:", len(X_train))
print("Testing messages:", len(X_test))

# Print spam percentage
print("\nSpam share in full dataset:")
print((y.value_counts(normalize=True) * 100).round(2))

print("\nSpam share in training data:")
print((y_train.value_counts(normalize=True) * 100).round(2))

print("\nSpam share in testing data:")
print((y_test.value_counts(normalize=True) * 100).round(2))




# Task 2 - Tokenization and Preprocessing



# Function to tokenize SMS messages
def tokenize(message):
    # Convert text to lowercase
    message = message.lower()

    # Split message into tokens
    tokens = word_tokenize(message)

    # Keep only words and numbers
    tokens = [
        word for word in tokens
        if re.search(r"[a-z0-9]", word)
    ]

    return tokens


# Show one message before and after preprocessing
sample_message = X_train.iloc[0]

print("\n===== TASK 2: TOKENIZATION =====")
print("Before preprocessing:")
print(sample_message)

print("\nAfter preprocessing:")
print(tokenize(sample_message))





# Task 3 - Train CBOW and Skip-gram

# Convert training messages into tokens
train_tokens = [tokenize(message) for message in X_train]

# Train CBOW model
cbow_model = Word2Vec(
    sentences=train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,
    workers=1,
    seed=7,
    epochs=20
)

# Train Skip-gram model
skipgram_model = Word2Vec(
    sentences=train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=1,
    workers=1,
    seed=7,
    epochs=20
)

# Print vocabulary sizes
print("\n===== TASK 3: CBOW AND SKIP-GRAM =====")

print("CBOW vocabulary size:", len(cbow_model.wv))
print("Skip-gram vocabulary size:", len(skipgram_model.wv))

# Select a word known by both models
chosen_word = cbow_model.wv.index_to_key[0]

# Print first five coordinates
print("\nChosen word:", chosen_word)

print("CBOW first five coordinates:")
print(cbow_model.wv[chosen_word][:5])

print("Skip-gram first five coordinates:")
print(skipgram_model.wv[chosen_word][:5])




# Task 4 - Inspect Word Embeddings

print("\n===== TASK 4: INSPECT EMBEDDINGS =====")

# Choose a word known by both models
chosen_word = "free"

# Check whether the word exists in both vocabularies
if chosen_word in cbow_model.wv and chosen_word in skipgram_model.wv:

    # Find nearest neighbors using CBOW
    print("\nCBOW nearest neighbors:")
    print(cbow_model.wv.most_similar(chosen_word, topn=5))

    # Find nearest neighbors using Skip-gram
    print("\nSkip-gram nearest neighbors:")
    print(skipgram_model.wv.most_similar(chosen_word, topn=5))

else:
    print("The chosen word is not in both vocabularies.")






# Task 5 - Build Message Vectors



# Function to convert one message into an average vector
def average_vector(tokens, model):

    # Keep only words known by the Word2Vec model
    vectors = [
        model.wv[word]
        for word in tokens
        if word in model.wv
    ]

    # If no known words exist, return a zero vector
    if len(vectors) == 0:
        return np.zeros(model.vector_size)

    # Calculate the average of word vectors
    return np.mean(vectors, axis=0)


# Convert training messages into vectors
X_train_vectors = np.vstack([
    average_vector(tokenize(message), cbow_model)
    for message in X_train
])

# Convert testing messages into vectors
X_test_vectors = np.vstack([
    average_vector(tokenize(message), cbow_model)
    for message in X_test
])


# Count test messages that received zero vectors
zero_test_count = sum(
    np.all(vector == 0)
    for vector in X_test_vectors
)


# Print matrix shapes
print("\n===== TASK 5: MESSAGE VECTORS =====")

print("Training vectors shape:", X_train_vectors.shape)
print("Testing vectors shape:", X_test_vectors.shape)

print("Test messages with zero vectors:", zero_test_count)




# Task 6 - Train Three Classifiers

print("\n===== TASK 6: TRAIN THREE MODELS =====")

# Model 1: Mean CBOW vectors + Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=7
)

rf_model.fit(X_train_vectors, y_train)

# Model 2: Mean CBOW vectors + Logistic Regression
cbow_lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=7
)

cbow_lr_model.fit(X_train_vectors, y_train)

# Model 3: TF-IDF + Logistic Regression
tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

tfidf_lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=7
)

tfidf_lr_model.fit(X_train_tfidf, y_train)

print("All three models trained successfully!")





print("\n===== TASK 7: EVALUATE THREE MODELS =====")

# Model 1: Random Forest with CBOW
rf_predictions = rf_model.predict(X_test_vectors)

# Model 2: Logistic Regression with CBOW
cbow_lr_predictions = cbow_lr_model.predict(X_test_vectors)

# Model 3: Logistic Regression with TF-IDF
tfidf_lr_predictions = tfidf_lr_model.predict(X_test_tfidf)


# Evaluation function
def evaluate_model(model_name, y_true, y_pred):

    print("\nModel:", model_name)

    print("Accuracy:", accuracy_score(y_true, y_pred))

    print("Precision:", precision_score(
        y_true, y_pred, pos_label="spam"
    ))

    print("Recall:", recall_score(
        y_true, y_pred, pos_label="spam"
    ))

    print("F1 Score:", f1_score(
        y_true, y_pred, pos_label="spam"
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_true, y_pred, labels=["ham", "spam"]
    ))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))


# Evaluate all three models
evaluate_model(
    "Random Forest + CBOW",
    y_test,
    rf_predictions
)

evaluate_model(
    "Logistic Regression + CBOW",
    y_test,
    cbow_lr_predictions
)

evaluate_model(
    "Logistic Regression + TF-IDF",
    y_test,
    tfidf_lr_predictions
)


print("\n===== TASK 8: ANALYZE MISTAKES =====")

# Create a DataFrame containing actual and predicted labels
results = pd.DataFrame({
    "message": X_test,
    "actual": y_test,
    "predicted": rf_predictions
})

# Find missed spam messages
missed_spam = results[
    (results["actual"] == "spam") &
    (results["predicted"] == "ham")
]

# Find false alarms
false_alarms = results[
    (results["actual"] == "ham") &
    (results["predicted"] == "spam")
]

# Print up to five missed spam messages
print("\nMissed Spam Messages:")
print("Total missed spam:", len(missed_spam))

if len(missed_spam) > 0:
    print(missed_spam["message"].head(5).to_string(index=False))
else:
    print("No missed spam messages.")

# Print up to five false alarms
print("\nFalse Alarm Messages:")
print("Total false alarms:", len(false_alarms))

if len(false_alarms) > 0:
    print(false_alarms["message"].head(5).to_string(index=False))
else:
    print("No false alarm messages.")


print("\n===== TASK 9: INSPECT THE EFFECT OF AVERAGING =====")

# Two messages with the same words in different orders
message_1 = "i love python"
message_2 = "python love i"

# Tokenize both messages
tokens_1 = tokenize(message_1)
tokens_2 = tokenize(message_2)

# Convert both messages into mean CBOW vectors
vector_1 = average_vector(tokens_1, cbow_model)
vector_2 = average_vector(tokens_2, cbow_model)

# Print messages and their vectors
print("\nMessage 1:", message_1)
print("Mean vector 1:")
print(vector_1)

print("\nMessage 2:", message_2)
print("Mean vector 2:")
print(vector_2)

# Check whether both vectors are approximately equal
same_vectors = np.allclose(vector_1, vector_2)

print("\nAre the two mean vectors equal?")
print(same_vectors)



print("\n===== TASK 10: PREDICT NEW MESSAGES =====")

# Write five new SMS messages
new_messages = [
    "Congratulations! You have won a free cash prize. Call now",
    "URGENT! Claim your free mobile phone today",
    "Hey, are we meeting for lunch tomorrow?",
    "I am on my way home. See you soon",
    "Your account has been selected for a special cash reward"
]

# Tokenize and convert messages into CBOW mean vectors
new_message_vectors = np.vstack([
    average_vector(tokenize(message), cbow_model)
    for message in new_messages
])

# Predict using Model 1: Random Forest + CBOW
new_predictions = rf_model.predict(new_message_vectors)

# Print each message and its prediction
for message, prediction in zip(new_messages, new_predictions):
    print("\nMessage:", message)
    print("Predicted label:", prediction)