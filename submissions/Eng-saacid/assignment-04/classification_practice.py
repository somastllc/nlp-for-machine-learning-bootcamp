
# ============================================================
# ASSIGNMENT 4 - CLASSICAL CLASSIFICATION
# SMS Spam Detection using Machine Learning
# ============================================================

from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# 1) LOAD CLEANED DATASET
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "clean_sms_spam_practice.csv"

df = pd.read_csv(DATA_PATH)

# Remove rows without usable text or labels
df = df.dropna(subset=["label", "text"])

df["label"] = df["label"].astype(str).str.strip().str.lower()
df["text"] = df["text"].astype(str).str.strip()

df = df[
    (df["text"] != "") &
    (df["label"].isin(["ham", "spam"]))
].copy()

X = df["text"]
y = df["label"]

print("\n=== 1) LOAD DATASET ===")
print("Dataset shape:", df.shape)
print("\nLabel distribution:")
print(y.value_counts())


# ============================================================
# 2) TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

train_spam_share = (y_train == "spam").mean() * 100
test_spam_share = (y_test == "spam").mean() * 100

print("\n=== 2) TRAIN / TEST SPLIT ===")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

print(f"Training spam share: {train_spam_share:.2f}%")
print(f"Testing spam share: {test_spam_share:.2f}%")


# ============================================================
# 3) CREATE FIVE CLASSIFICATION PIPELINES
# ============================================================

pipelines = {
    "Model 1 - CountVectorizer + MultinomialNB": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB())
    ]),

    "Model 2 - TF-IDF + MultinomialNB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", MultinomialNB())
    ]),

    "Model 3 - TF-IDF + Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "Model 4 - TF-IDF + Balanced Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Model 5 - TF-IDF + Stop Words + Balanced Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])
}


# ============================================================
# 4) TRAIN AND EVALUATE ALL FIVE MODELS
# ============================================================

results = []
trained_models = {}

print("\n=== 3) MODEL TRAINING AND EVALUATION ===")

for name, model in pipelines.items():

    print(f"\nTraining: {name}")

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        pos_label="spam",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Spam Precision": precision,
        "Spam Recall": recall,
        "Spam F1": f1
    })

    trained_models[name] = model

    print("Accuracy:", round(accuracy, 4))
    print("Spam Precision:", round(precision, 4))
    print("Spam Recall:", round(recall, 4))
    print("Spam F1:", round(f1, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=["ham", "spam"],
            zero_division=0
        )
    )


# ============================================================
# 5) COMPARE FIVE MODELS
# ============================================================

results_df = pd.DataFrame(results)

print("\n=== 4) MODEL COMPARISON ===")
print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Spam Precision": "{:.4f}".format,
            "Spam Recall": "{:.4f}".format,
            "Spam F1": "{:.4f}".format
        }
    )
)


# ============================================================
# 6) CONFUSION MATRICES - MODEL 3 AND MODEL 4
# ============================================================

model3_name = "Model 3 - TF-IDF + Logistic Regression"
model4_name = "Model 4 - TF-IDF + Balanced Logistic Regression"

model3 = trained_models[model3_name]
model4 = trained_models[model4_name]

pred3 = model3.predict(X_test)
pred4 = model4.predict(X_test)

# Label order: ham first, spam second
# Matrix format:
# [[TN, FP],
#  [FN, TP]]

print("\n=== 5) CONFUSION MATRIX - MODEL 3 ===")

cm3 = confusion_matrix(
    y_test,
    pred3,
    labels=["ham", "spam"]
)

print(cm3)

tn3, fp3, fn3, tp3 = cm3.ravel()

print("True Negative (TN):", tn3)
print("False Positive (FP):", fp3)
print("False Negative (FN):", fn3)
print("True Positive (TP):", tp3)


print("\n=== 6) CONFUSION MATRIX - MODEL 4 ===")

cm4 = confusion_matrix(
    y_test,
    pred4,
    labels=["ham", "spam"]
)

print(cm4)

tn4, fp4, fn4, tp4 = cm4.ravel()

print("True Negative (TN):", tn4)
print("False Positive (FP):", fp4)
print("False Negative (FN):", fn4)
print("True Positive (TP):", tp4)


# ============================================================
# 7) HAND CALCULATIONS - MODEL 4
# ============================================================

print("\n=== 7) HAND CALCULATIONS - MODEL 4 ===")

# Accuracy = (TP + TN) / Total
hand_accuracy = (tp4 + tn4) / (tp4 + tn4 + fp4 + fn4)

# Precision = TP / (TP + FP)
hand_precision = tp4 / (tp4 + fp4) if (tp4 + fp4) else 0

# Recall = TP / (TP + FN)
hand_recall = tp4 / (tp4 + fn4) if (tp4 + fn4) else 0

# F1 = 2 * (Precision * Recall) / (Precision + Recall)
hand_f1 = (
    2 * hand_precision * hand_recall /
    (hand_precision + hand_recall)
    if (hand_precision + hand_recall) else 0
)

print("Hand-calculated Accuracy:", round(hand_accuracy, 4))
print("Hand-calculated Precision:", round(hand_precision, 4))
print("Hand-calculated Recall:", round(hand_recall, 4))
print("Hand-calculated F1:", round(hand_f1, 4))




# ============================================================
# 8) CLASS WEIGHT COMPARISON
# ============================================================

print("\n=== 8) CLASS WEIGHT COMPARISON ===")

# Additional spam caught by Model 4
additional_spam_caught = fn3 - fn4

# Additional false alarms by Model 4
additional_false_alarms = fp4 - fp3

print("Model 3 missed spam (FN):", fn3)
print("Model 4 missed spam (FN):", fn4)

print("Additional spam caught by Model 4:",
      additional_spam_caught)

print("\nModel 3 false alarms (FP):", fp3)
print("Model 4 false alarms (FP):", fp4)

print("Additional false alarms by Model 4:",
      additional_false_alarms)


# ============================================================
# 9) TOP 10 POSITIVE AND NEGATIVE FEATURES - MODEL 4
# ============================================================

print("\n=== 9) TOP 10 FEATURES - MODEL 4 ===")

# Get words from TF-IDF vectorizer
vectorizer = model4.named_steps["tfidf"]
classifier = model4.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()

# Get Logistic Regression coefficients
coefficients = classifier.coef_[0]

# Positive coefficients indicate spam-related words
positive_indices = coefficients.argsort()[-10:][::-1]

# Negative coefficients indicate ham-related words
negative_indices = coefficients.argsort()[:10]

print("\nTop 10 Positive Features (Spam-related):")

for index in positive_indices:
    print(
        feature_names[index],
        "->",
        round(coefficients[index], 4)
    )

print("\nTop 10 Negative Features (Ham-related):")

for index in negative_indices:
    print(
        feature_names[index],
        "->",
        round(coefficients[index], 4)
    )


# ============================================================
# 10) INSPECT MISSED SPAM AND FALSE ALARMS
# ============================================================

print("\n=== 10) MISSED SPAM AND FALSE ALARMS ===")

# Prepare test results
test_results = pd.DataFrame({
    "text": X_test.to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": pred4
})

# Missed spam: actual spam, predicted ham
missed_spam = test_results[
    (test_results["actual"] == "spam") &
    (test_results["predicted"] == "ham")
]

# False alarms: actual ham, predicted spam
false_alarms = test_results[
    (test_results["actual"] == "ham") &
    (test_results["predicted"] == "spam")
]

print("\n5 MISSED SPAM MESSAGES:")

if len(missed_spam) > 0:
    print(
        missed_spam.head(5).to_string(index=False)
    )
else:
    print("No missed spam messages.")

print("\n5 FALSE ALARM MESSAGES:")

if len(false_alarms) > 0:
    print(
        false_alarms.head(5).to_string(index=False)
    )
else:
    print("No false alarm messages.")


# ============================================================
# 11) TEST FIVE NEW MESSAGES
# ============================================================

print("\n=== 11) TEST FIVE NEW MESSAGES ===")

new_messages = [
    "Congratulations! You have won a free prize. Claim now.",
    "URGENT! You have been selected to receive a cash reward.",
    "Win a free ticket now. Call this number to claim your prize.",
    "Hi, are we still meeting tomorrow?",
    "I will call you when I arrive home."
]

# Predict new messages using Model 4
new_predictions = model4.predict(new_messages)

# Get the correct spam probability column
spam_class_index = list(classifier.classes_).index("spam")

spam_probabilities = model4.predict_proba(new_messages)[
    :, spam_class_index
]

for i, message in enumerate(new_messages):

    print(f"\nMessage {i + 1}: {message}")
    print("Prediction:", new_predictions[i])
    print(
        "Spam probability:",
        round(spam_probabilities[i] * 100, 2),
        "%"
    )


# ============================================================
# 12) FINAL SUMMARY
# ============================================================

print("\n=== 12) FINAL SUMMARY ===")

best_model_row = results_df.loc[
    results_df["Spam F1"].idxmax()
]

print("Best model based on Spam F1:")
print(best_model_row["Model"])

print("Spam F1:", round(best_model_row["Spam F1"], 4))

print("\nClassification practice completed successfully.")
