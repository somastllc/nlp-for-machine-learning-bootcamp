from pathlib import Path

import numpy as np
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

models = {
    "Model 1 - CountVectorizer + MultinomialNB": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB())
    ]),

    "Model 2 - TF-IDF + MultinomialNB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", MultinomialNB())
    ]),

    "Model 3 - TF-IDF + Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "Model 4 - TF-IDF + Balanced Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Model 5 - TF-IDF + Stop Words + Balanced Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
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
predictions = {}

print("\n=== 3) MODEL TRAINING AND EVALUATION ===")

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    predictions[name] = y_pred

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

    print(f"\nTraining: {name}")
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

pred3 = predictions[model3_name]
pred4 = predictions[model4_name]

print("\n=== 5) CONFUSION MATRICES ===")

cm3 = confusion_matrix(
    y_test,
    pred3,
    labels=["ham", "spam"]
)

print("\nModel 3 confusion matrix:")
print(cm3)

tn3, fp3, fn3, tp3 = cm3.ravel()

print("TN:", tn3)
print("FP:", fp3)
print("FN:", fn3)
print("TP:", tp3)


cm4 = confusion_matrix(
    y_test,
    pred4,
    labels=["ham", "spam"]
)

print("\nModel 4 confusion matrix:")
print(cm4)

tn4, fp4, fn4, tp4 = cm4.ravel()

print("TN:", tn4)
print("FP:", fp4)
print("FN:", fn4)
print("TP:", tp4)


# ============================================================
# 7) METRICS BY HAND - MODEL 4
# ============================================================

print("\n=== 6) METRICS BY HAND - MODEL 4 ===")

precision4 = tp4 / (tp4 + fp4) if (tp4 + fp4) else 0
recall4 = tp4 / (tp4 + fn4) if (tp4 + fn4) else 0

f1_4 = (
    2 * precision4 * recall4 /
    (precision4 + recall4)
    if (precision4 + recall4) else 0
)

accuracy4 = (
    (tp4 + tn4) /
    (tp4 + tn4 + fp4 + fn4)
)

print("TN:", tn4, "| FP:", fp4, "| FN:", fn4, "| TP:", tp4)
print("Hand-calculated Precision:", round(precision4, 4))
print("Hand-calculated Recall:", round(recall4, 4))
print("Hand-calculated F1:", round(f1_4, 4))
print("Hand-calculated Accuracy:", round(accuracy4, 4))


# ============================================================
# 8) CLASS IMBALANCE
# ============================================================

print("\n=== 7) CLASS IMBALANCE ===")

print("Total label counts:")
print(df["label"].value_counts())

print("\nTotal label percentage:")
print(round(df["label"].value_counts(normalize=True) * 100, 2))

print("\nTraining label percentage:")
print(round(y_train.value_counts(normalize=True) * 100, 2))

print("\nTesting label percentage:")
print(round(y_test.value_counts(normalize=True) * 100, 2))

additional_spam_caught = fn3 - fn4
additional_false_alarms = fp4 - fp3

print("\nModel 3 -> TP:", tp3, "FP:", fp3, "FN:", fn3, "TN:", tn3)
print("Model 4 -> TP:", tp4, "FP:", fp4, "FN:", fn4, "TN:", tn4)

print("Additional spam caught by Model 4:", additional_spam_caught)
print("Additional false alarms by Model 4:", additional_false_alarms)


# ============================================================
# 9) TOP 10 POSITIVE AND NEGATIVE FEATURES - MODEL 4
# ============================================================

print("\n=== 8) WHAT THE MODEL LEARNED - MODEL 4 ===")

model4 = models[model4_name]

vectorizer = model4.named_steps["vectorizer"]
classifier = model4.named_steps["classifier"]

feature_names = np.array(vectorizer.get_feature_names_out())
weights = classifier.coef_[0]

top_positive_indices = np.argsort(weights)[-10:][::-1]
top_negative_indices = np.argsort(weights)[:10]

print("\nTop 10 Positive Features (Spam-related):")

for word, weight in zip(
    feature_names[top_positive_indices],
    weights[top_positive_indices]
):
    print(f"{word}: {weight:.4f}")

print("\nTop 10 Negative Features (Ham-related):")

for word, weight in zip(
    feature_names[top_negative_indices],
    weights[top_negative_indices]
):
    print(f"{word}: {weight:.4f}")


# ============================================================
# 10) ERROR ANALYSIS - MODEL 4
# ============================================================

print("\n=== 9) ERROR ANALYSIS - MODEL 4 ===")

test_results = pd.DataFrame({
    "text": X_test.to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": pred4
})

missed_spam = test_results[
    (test_results["actual"] == "spam") &
    (test_results["predicted"] == "ham")
]

false_alarms = test_results[
    (test_results["actual"] == "ham") &
    (test_results["predicted"] == "spam")
]

print("\n5 MISSED SPAM MESSAGES:")

if not missed_spam.empty:
    for i, message in enumerate(missed_spam["text"].head(5), 1):
        print(f"{i}. {message}")
else:
    print("No missed spam messages.")

print("\n5 FALSE ALARM MESSAGES:")

if not false_alarms.empty:
    for i, message in enumerate(false_alarms["text"].head(5), 1):
        print(f"{i}. {message}")
else:
    print("No false alarm messages.")


# ============================================================
# 11) TEST FIVE NEW MESSAGES
# ============================================================

print("\n=== 10) NEW MESSAGES - MODEL 4 ===")

new_messages = [
    "Congratulations! You won a free iPhone. Call 0800123456 now to claim your prize!",
    "URGENT: Your bank account is suspended. Click here to verify your PIN immediately.",
    "Hey, are we still meeting at the library at 3pm today?",
    "Can you send me the notes from today's lecture when you get home?",
    "Don't forget to buy milk and bread on your way back."
]

new_predictions = model4.predict(new_messages)
new_probabilities = model4.predict_proba(new_messages)

spam_index = list(classifier.classes_).index("spam")

for i, (message, prediction, probability) in enumerate(
    zip(new_messages, new_predictions, new_probabilities),
    1
):
    print(f"\n{i}. [{prediction.upper()}]")
    print("Message:", message)
    print("Spam probability:", f"{probability[spam_index] * 100:.2f}%")


# ============================================================
# 12) FINAL SUMMARY
# ============================================================

print("\n=== 11) FINAL SUMMARY ===")

best_model = results_df.loc[
    results_df["Spam F1"].idxmax()
]

print("Best model based on Spam F1:")
print(best_model["Model"])

print("Spam F1:", round(best_model["Spam F1"], 4))

print("\nClassification practice completed successfully.")