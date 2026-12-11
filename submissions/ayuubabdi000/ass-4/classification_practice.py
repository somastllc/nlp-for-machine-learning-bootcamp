# classification_practice.py

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

DATA_PATH = "dataset/clean_sms_spam_practice.csv"

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

print("\n=== 1) LOAD CLEANED DATASET ===")
print("Rows:", len(df))
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")

# 2. Split dataset
X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

print("\n=== 2) TRAIN/TEST SPLIT ===")
print("Training messages:", len(X_train))
print("Training spam share:", round((y_train == "spam").mean() * 100, 2), "%")
print("Test messages:", len(X_test))
print("Test spam share:", round((y_test == "spam").mean() * 100, 2), "%")
print("Explanation: Stratification keeps approximately the same spam share in both sets.")

# 3. five models
models = {
    "1. CountVectorizer + MultinomialNB": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("model", MultinomialNB())
    ]),

    "2. TF-IDF + MultinomialNB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", MultinomialNB())
    ]),

    "3. TF-IDF + LogisticRegression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "4. TF-IDF + Balanced LogisticRegression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "5. TF-IDF + Stop Words + Balanced LogisticRegression": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])
}

# 4. Train and evaluate models
results = {}
predictions = {}

print("\n=== 3) TRAIN AND EVALUATE FIVE MODELS ===")

for name, model in models.items():
    print("\n---", name, "---")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    print(classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        zero_division=0
    ))

    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Spam Precision": precision_score(
            y_test, y_pred, pos_label="spam", zero_division=0
        ),
        "Spam Recall": recall_score(
            y_test, y_pred, pos_label="spam", zero_division=0
        ),
        "Spam F1": f1_score(
            y_test, y_pred, pos_label="spam", zero_division=0
        )
    }

# 5. Comparison table
comparison = pd.DataFrame(results).T

print("\n=== 4) MODEL COMPARISON ===")
print(comparison.round(4))

best_model = comparison["Spam Recall"].idxmax()
print("\nBest spam recall:", best_model)

if comparison.iloc[0]["Spam Recall"] > comparison.iloc[1]["Spam Recall"]:
    print("CountVectorizer performed better with Naive Bayes.")
elif comparison.iloc[0]["Spam Recall"] < comparison.iloc[1]["Spam Recall"]:
    print("TF-IDF performed better with Naive Bayes.")
else:
    print("Both methods achieved the same spam recall.")

# 6. Confusion matrices
model3_name = "3. TF-IDF + LogisticRegression"
model4_name = "4. TF-IDF + Balanced LogisticRegression"

print("\n=== 5) CONFUSION MATRICES ===")

for name in [model3_name, model4_name]:
    cm = confusion_matrix(
        y_test,
        predictions[name],
        labels=["spam", "ham"]
    )

    tp, fn, fp, tn = cm.ravel()

    print("\n", name)
    print(pd.DataFrame(
        cm,
        index=["Actual Spam", "Actual Ham"],
        columns=["Predicted Spam", "Predicted Ham"]
    ))

    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)
    print("TN:", tn)

# 7. Calculate metrics by hand
cm = confusion_matrix(
    y_test,
    predictions[model4_name],
    labels=["spam", "ham"]
)

tp, fn, fp, tn = cm.ravel()

print("\n=== 6) METRICS BY HAND ===")

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

print("Precision = TP / (TP + FP)")
print(f"Precision = {tp} / ({tp} + {fp}) = {precision:.4f}")

print("Recall = TP / (TP + FN)")
print(f"Recall = {tp} / ({tp} + {fn}) = {recall:.4f}")

print("F1 = 2 * (Precision * Recall) / (Precision + Recall)")
print(f"F1 = {f1:.4f}")

print("Report precision:", results[model4_name]["Spam Precision"])
print("Report recall:", results[model4_name]["Spam Recall"])
print("Report F1:", results[model4_name]["Spam F1"])

# 8. Class imbalance comparison
cm3 = confusion_matrix(
    y_test, predictions[model3_name], labels=["spam", "ham"]
)

tp3, fn3, fp3, tn3 = cm3.ravel()

print("\n=== 7) CLASS IMBALANCE ===")
print("Additional spam caught:", tp - tp3)
print("Additional false alarms:", fp - fp3)

# 9. Model weights
balanced_model = models[model4_name]

features = balanced_model.named_steps["vectorizer"].get_feature_names_out()
weights = balanced_model.named_steps["model"].coef_[0]

order = weights.argsort()

print("\n=== 8) WHAT THE MODEL LEARNED ===")
print("\nTop 10 spam words:")

for i in order[-10:][::-1]:
    print(features[i], ":", round(weights[i], 4))

print("\nTop 10 ham words:")

for i in order[:10]:
    print(features[i], ":", round(weights[i], 4))

# 10. Error analysis
error_results = pd.DataFrame({
    "text": X_test,
    "actual": y_test,
    "predicted": predictions[model4_name]
})

missed_spam = error_results[
    (error_results["actual"] == "spam") &
    (error_results["predicted"] == "ham")
]

false_alarms = error_results[
    (error_results["actual"] == "ham") &
    (error_results["predicted"] == "spam")
]

print("\n=== 9) ERROR ANALYSIS ===")

print("\nFive missed spam messages:")

for message in missed_spam["text"].head(5):
    print("-", message)

print("\nPattern: Some spam messages use ordinary language or lack common spam keywords.")

print("\nFive false alarms:")

for message in false_alarms["text"].head(5):
    print("-", message)

print("\nPattern: Some normal messages contain words commonly associated with spam.")

# 11. New messages
new_messages = [
    "URGENT! You have won a free prize. Claim your reward now!",
    "Congratulations! Call now to claim your cash bonus.",
    "You have been selected for a free vacation. Reply WIN.",
    "Hey, are we still meeting for lunch tomorrow?",
    "I will be home at 6. See you later."
]

print("\n=== 10) NEW MESSAGE PREDICTIONS ===")

spam_index = list(
    balanced_model.named_steps["model"].classes_
).index("spam")

for message in new_messages:
    prediction = balanced_model.predict([message])[0]
    probability = balanced_model.predict_proba([message])[0][spam_index]

    print("\nMessage:", message)
    print("Prediction:", prediction)
    print("Spam probability:", round(probability * 100, 2), "%")

    if 0.4 <= probability <= 0.6:
        print("Result: Uncertain prediction.")
    else:
        print("Result: More confident prediction.")

print("\n=== ASSIGNMENT COMPLETED ===")