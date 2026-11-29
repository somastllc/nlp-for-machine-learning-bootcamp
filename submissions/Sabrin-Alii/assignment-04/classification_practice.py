"""
Assignment 4 - Part B
Train and evaluate the five required classical text-classification pipelines.
Run from the assignment-04 folder:
    python classification_practice.py
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 7
TEST_SIZE = 0.2
LABELS = ["ham", "spam"]

df = pd.read_csv(DATA_PATH)
X = df["text"].astype(str)
y = df["label"].astype(str)

print("\n=== TASK 1: LOAD CLEANED DATA ===")
print("Rows:", len(df))
print("Labels:", y.value_counts().to_dict())
print("Overall spam share:", round((y == "spam").mean() * 100, 2), "%")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

print("\n=== TASK 2: STRATIFIED TRAIN/TEST SPLIT ===")
print("Training size:", len(X_train))
print("Training spam share:", round((y_train == "spam").mean() * 100, 2), "%")
print("Test size:", len(X_test))
print("Test spam share:", round((y_test == "spam").mean() * 100, 2), "%")
print("Settings: test_size=0.2, random_state=7, stratify=y")

models = {
    "1. CountVectorizer + MultinomialNB": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB())
    ]),
    "2. TfidfVectorizer + MultinomialNB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", MultinomialNB())
    ]),
    "3. TF-IDF + LogisticRegression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),
    "4. TF-IDF + LogisticRegression (balanced)": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ]),
    "5. TF-IDF English stop words + LogisticRegression (balanced)": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
}

all_results = {}
summary_rows = []

print("\n=== TASK 3: FIVE PIPELINES AND CLASSIFICATION REPORTS ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    all_results[name] = predictions
    print(f"\n--- {name} ---")
    print(classification_report(y_test, predictions, labels=LABELS, zero_division=0))
    summary_rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Spam precision": precision_score(y_test, predictions, pos_label="spam", zero_division=0),
        "Spam recall": recall_score(y_test, predictions, pos_label="spam", zero_division=0),
        "Spam F1": f1_score(y_test, predictions, pos_label="spam", zero_division=0)
    })

summary = pd.DataFrame(summary_rows)
print("\n=== TASK 4: MODEL COMPARISON TABLE ===")
print(summary.to_string(index=False, formatters={
    "Accuracy": "{:.4f}".format,
    "Spam precision": "{:.4f}".format,
    "Spam recall": "{:.4f}".format,
    "Spam F1": "{:.4f}".format
}))
best_recall_row = summary.loc[summary["Spam recall"].idxmax()]
print("Best spam recall:", best_recall_row["Model"], "=", round(best_recall_row["Spam recall"], 4))
print("Naive Bayes comparison: compare model 1 (counts) with model 2 (TF-IDF) above.")

# Models 3 and 4 are the two required Logistic Regression comparisons.
model3_name = "3. TF-IDF + LogisticRegression"
model4_name = "4. TF-IDF + LogisticRegression (balanced)"
pred3 = all_results[model3_name]
pred4 = all_results[model4_name]

print("\n=== TASK 5: CONFUSION MATRICES FOR MODELS 3 AND 4 ===")
cm3 = confusion_matrix(y_test, pred3, labels=LABELS)
cm4 = confusion_matrix(y_test, pred4, labels=LABELS)

def print_confusion(name, cm):
    # With labels=["ham", "spam"]: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = cm.ravel()
    print(f"\n{name}")
    print(pd.DataFrame(cm, index=["Actual ham", "Actual spam"],
                       columns=["Predicted ham", "Predicted spam"]))
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

print_confusion("Model 3", cm3)
print_confusion("Model 4", cm4)

print("\n=== TASK 6: METRICS CALCULATED BY HAND (MODEL 4) ===")
tn, fp, fn, tp = cm4.ravel()
precision_hand = tp / (tp + fp) if (tp + fp) else 0.0
recall_hand = tp / (tp + fn) if (tp + fn) else 0.0
f1_hand = (2 * precision_hand * recall_hand / (precision_hand + recall_hand)
           if (precision_hand + recall_hand) else 0.0)
print(f"Precision = TP / (TP + FP) = {tp} / ({tp} + {fp}) = {precision_hand:.4f}")
print(f"Recall = TP / (TP + FN) = {tp} / ({tp} + {fn}) = {recall_hand:.4f}")
print(f"F1 = 2 * (Precision * Recall) / (Precision + Recall)")
print(f"   = 2 * ({precision_hand:.4f} * {recall_hand:.4f}) / ({precision_hand:.4f} + {recall_hand:.4f}) = {f1_hand:.4f}")
print("Classification report values:",
      "precision =", round(precision_score(y_test, pred4, pos_label="spam", zero_division=0), 4),
      "| recall =", round(recall_score(y_test, pred4, pos_label="spam", zero_division=0), 4),
      "| F1 =", round(f1_score(y_test, pred4, pos_label="spam", zero_division=0), 4))

print("\n=== TASK 7: CLASS IMBALANCE COMPARISON (MODEL 3 VS MODEL 4) ===")
tn3, fp3, fn3, tp3 = cm3.ravel()
tn4, fp4, fn4, tp4 = cm4.ravel()
print("Spam caught by model 3 (TP):", tp3)
print("Spam caught by model 4 (TP):", tp4)
print("Additional spam caught by balanced model:", tp4 - tp3)
print("False alarms in model 3 (FP):", fp3)
print("False alarms in model 4 (FP):", fp4)
print("Additional false alarms caused by balanced model:", fp4 - fp3)

print("\n=== TASK 8: WHAT MODEL 4 LEARNED ===")
vectorizer = models[model4_name].named_steps["vectorizer"]
classifier = models[model4_name].named_steps["classifier"]
feature_names = vectorizer.get_feature_names_out()
weights = classifier.coef_[0]
order = np.argsort(weights)
print("10 words/features with largest positive weights (toward spam):")
for term, weight in zip(feature_names[order[-10:][::-1]], weights[order[-10:][::-1]]):
    print(f"  {term}: {weight:.4f}")
print("10 words/features with most negative weights (toward ham):")
for term, weight in zip(feature_names[order[:10]], weights[order[:10]]):
    print(f"  {term}: {weight:.4f}")

print("\n=== TASK 9: ERROR ANALYSIS (MODEL 4) ===")
errors = pd.DataFrame({"text": X_test, "actual": y_test, "predicted": pred4})
missed_spam = errors[(errors.actual == "spam") & (errors.predicted == "ham")]
false_alarms = errors[(errors.actual == "ham") & (errors.predicted == "spam")]
print("Missed spam count:", len(missed_spam))
print("False alarm count:", len(false_alarms))
print("Five missed spam messages:")
for message in missed_spam["text"].head(5):
    print(" -", message)
print("Five false alarms:")
for message in false_alarms["text"].head(5):
    print(" -", message)

print("\n=== TASK 10: FIVE NEW MESSAGES ===")
new_messages = [
    "Congratulations! You have won a free cash prize. Claim your reward now.",
    "URGENT: Your account qualifies for a special bonus. Reply to claim today.",
    "Win a free ticket now. Call the number in this message for details.",
    "Hi, are we still meeting at the library after class?",
    "Please remember to bring the notebook tomorrow. See you soon."
]
spam_index = list(classifier.classes_).index("spam")
for message in new_messages:
    prediction = models[model4_name].predict([message])[0]
    probability = models[model4_name].predict_proba([message])[0][spam_index]
    print(f"Prediction: {prediction:4s} | Spam probability: {probability:.4f} | {message}")

print("\n=== END OF CLASSIFICATION PRACTICE ===")
