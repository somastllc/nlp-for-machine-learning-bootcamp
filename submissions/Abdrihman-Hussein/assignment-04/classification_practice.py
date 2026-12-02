# ============================================================
# Assignment 4 - Classical classification
# Student: Abdrihman Hussein
# Loads the cleaned SMS data and builds/evaluates five spam classifiers.
#
# Run from anywhere, after data_processing_practice.py:
#   python classification_practice.py >> output.txt
# ============================================================

import math
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Windows does not use UTF-8 by default, and some SMS contain special characters.
sys.stdout.reconfigure(encoding="utf-8")

# The script lives in submissions/<user>/assignment-04/, so go up three
# levels to the repository root and then into dataset/.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
CLEAN_PATH = REPO_ROOT / "dataset" / "clean_sms_spam_practice.csv"

if not CLEAN_PATH.exists():
    raise SystemExit(
        "Clean data not found. Run data_processing_practice.py first, "
        "then run this script."
    )

RANDOM_STATE = 7
TEST_SIZE = 0.2

# --------------------------------
# 2b) Load the clean data and split it
# stratify keeps the spam share the same in train and test.
# --------------------------------
df = pd.read_csv(CLEAN_PATH, encoding="utf-8")

print("\n=== 2b) LOAD CLEAN DATA AND STRATIFIED TRAIN/TEST SPLIT ===")
print("File:", CLEAN_PATH.relative_to(REPO_ROOT).as_posix())
print("Rows:", len(df))
print("Label counts:")
print(df["label"].value_counts().to_string())

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["label"],
)

print("\nTraining messages:", len(X_train), "| spam share:", round((y_train == "spam").mean() * 100, 2), "%")
print("Test messages:    ", len(X_test), "| spam share:", round((y_test == "spam").mean() * 100, 2), "%")
print("Spam share in the full cleaned data:", round((df["label"] == "spam").mean() * 100, 2), "%")

# --------------------------------
# 3) Five pipelines on the same split
# A Pipeline fits the vectorizer on the training text only, then trains the
# classifier. predict() reuses the same vocabulary on the test text.
# Positive class = spam, the class we want to catch.
# --------------------------------
models = [
    (
        "1) CountVectorizer + MultinomialNB",
        Pipeline([
            ("vectorizer", CountVectorizer()),
            ("model", MultinomialNB()),
        ]),
    ),
    (
        "2) TfidfVectorizer + MultinomialNB",
        Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("model", MultinomialNB()),
        ]),
    ),
    (
        "3) TfidfVectorizer + LogisticRegression",
        Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
    ),
    (
        "4) TfidfVectorizer + LogisticRegression (balanced)",
        Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
    ),
    (
        "5) TfidfVectorizer(stop_words=english) + LogisticRegression (balanced)",
        Pipeline([
            ("vectorizer", TfidfVectorizer(stop_words="english")),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
    ),
]

print("\n=== 3) FIVE PIPELINES: CLASSIFICATION REPORTS ===")
results = []
predictions = {}

for name, model in models:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions[name] = y_pred

    print("\n---", name, "---")
    print(classification_report(y_test, y_pred, labels=["ham", "spam"], digits=3, zero_division=0))

    results.append({
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "spam_precision": precision_score(y_test, y_pred, pos_label="spam", zero_division=0),
        "spam_recall": recall_score(y_test, y_pred, pos_label="spam", zero_division=0),
        "spam_f1": f1_score(y_test, y_pred, pos_label="spam", zero_division=0),
    })

# The code below reads coef_[0] and predict_proba(...)[0][1], which assume
# sklearn ordered the classes as ['ham', 'spam']. Stop loudly if that changes.
model_4 = models[3][1]
if list(model_4.classes_) != ["ham", "spam"]:
    raise SystemExit("Expected classes ['ham', 'spam'], got " + str(list(model_4.classes_)))

# --------------------------------
# 4) Comparison table
# Accuracy is overall correctness. Precision, recall and F1 are for spam.
# --------------------------------
results_df = pd.DataFrame(results)
print("\n=== 4) COMPARISON TABLE (positive class = spam) ===")
print(results_df.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

best_recall_row = results_df.loc[results_df["spam_recall"].idxmax()]
print("\nBest spam recall:", best_recall_row["model"], "->", round(best_recall_row["spam_recall"], 3))

counts_nb = results_df.loc[results_df["model"] == "1) CountVectorizer + MultinomialNB"].iloc[0]
tfidf_nb = results_df.loc[results_df["model"] == "2) TfidfVectorizer + MultinomialNB"].iloc[0]
print("Naive Bayes with counts: spam precision", round(counts_nb["spam_precision"], 3),
      "| recall", round(counts_nb["spam_recall"], 3),
      "| F1", round(counts_nb["spam_f1"], 3))
print("Naive Bayes with TF-IDF: spam precision", round(tfidf_nb["spam_precision"], 3),
      "| recall", round(tfidf_nb["spam_recall"], 3),
      "| F1", round(tfidf_nb["spam_f1"], 3))

# Exact error counts for every model, so the report can quote them directly.
print("\nError counts for every model (positive class = spam):")
count_rows = []
for name, y_pred in predictions.items():
    cm = confusion_matrix(y_test, y_pred, labels=["spam", "ham"])
    count_rows.append({
        "model": name,
        "TP": cm[0, 0],
        "FP": cm[1, 0],
        "FN": cm[0, 1],
        "TN": cm[1, 1],
    })
print(pd.DataFrame(count_rows).to_string(index=False))

# --------------------------------
# 5) Confusion matrices of models 3 and 4
# Rows = actual, columns = predicted, with spam first so that
# [0, 0] = TP, [0, 1] = FN, [1, 0] = FP, [1, 1] = TN.
# --------------------------------
model_3_name = "3) TfidfVectorizer + LogisticRegression"
model_4_name = "4) TfidfVectorizer + LogisticRegression (balanced)"

print("\n=== 5) CONFUSION MATRICES (models 3 and 4) ===")
confusion_counts = {}
for name in [model_3_name, model_4_name]:
    cm = confusion_matrix(y_test, predictions[name], labels=["spam", "ham"])
    confusion_counts[name] = cm
    print("\n---", name, "---")
    print(pd.DataFrame(
        cm,
        index=["Actual: spam", "Actual: ham"],
        columns=["Pred: spam", "Pred: ham"],
    ))
    tp, fn, fp, tn = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    print("TP =", tp, "| FP =", fp, "| FN =", fn, "| TN =", tn)

# --------------------------------
# 6) Metrics by hand from model 4's confusion matrix
# precision = TP / (TP + FP)
# recall    = TP / (TP + FN)
# F1        = 2 * precision * recall / (precision + recall)
# --------------------------------
cm4 = confusion_counts[model_4_name]
tp, fn, fp, tn = cm4[0, 0], cm4[0, 1], cm4[1, 0], cm4[1, 1]

precision_hand = tp / (tp + fp)
recall_hand = tp / (tp + fn)
f1_hand = 2 * precision_hand * recall_hand / (precision_hand + recall_hand)

print("\n=== 6) METRICS BY HAND (model 4) ===")
print("TP =", tp, "| FP =", fp, "| FN =", fn, "| TN =", tn)
print("Precision = TP / (TP + FP) =", tp, "/ (", tp, "+", fp, ") =", round(precision_hand, 3))
print("Recall    = TP / (TP + FN) =", tp, "/ (", tp, "+", fn, ") =", round(recall_hand, 3))
print("F1        = 2 * P * R / (P + R) =",
      f"2 * {precision_hand:.3f} * {recall_hand:.3f} / ({precision_hand:.3f} + {recall_hand:.3f})",
      "=", round(f1_hand, 3))

model_4_row = results_df.loc[results_df["model"] == model_4_name].iloc[0]
print("\nClassification report says: precision", round(model_4_row["spam_precision"], 3),
      "| recall", round(model_4_row["spam_recall"], 3),
      "| F1", round(model_4_row["spam_f1"], 3))
print("Hand calculation matches:",
      math.isclose(precision_hand, model_4_row["spam_precision"], abs_tol=1e-9),
      math.isclose(recall_hand, model_4_row["spam_recall"], abs_tol=1e-9),
      math.isclose(f1_hand, model_4_row["spam_f1"], abs_tol=1e-9))

# --------------------------------
# 7) Class imbalance: model 3 vs model 4
# The balanced model gives the spam class more weight during training.
# More spam caught = extra TP. Extra false alarms = extra FP.
# --------------------------------
cm3 = confusion_counts[model_3_name]
tp3, fn3, fp3, tn3 = cm3[0, 0], cm3[0, 1], cm3[1, 0], cm3[1, 1]

print("\n=== 7) CLASS IMBALANCE: MODEL 3 vs MODEL 4 ===")
print("Model 3 (no class weight): TP =", tp3, "| FP =", fp3, "| FN =", fn3, "| TN =", tn3)
print("Model 4 (balanced):        TP =", tp, "| FP =", fp, "| FN =", fn, "| TN =", tn)
print("Extra spam caught by balanced model:", tp - tp3)
print("Extra false alarms caused by balanced model:", fp - fp3)

# --------------------------------
# 8) What the model learned
# Logistic Regression gives every TF-IDF feature a weight.
# Positive weights push a message toward spam; negative weights push it
# toward ham. The size depends on the feature's scale and correlation
# with other features, so read the sign and the ranking, not the exact size.
# --------------------------------
vectorizer = model_4.named_steps["vectorizer"]
classifier = model_4.named_steps["model"]
feature_names = vectorizer.get_feature_names_out()
weights = classifier.coef_[0]
order = weights.argsort()

print("\n=== 8) WHAT MODEL 4 LEARNED (TF-IDF weights) ===")
print("Top 10 spam words (largest positive weights):")
for index in order[-10:][::-1]:
    print(f"  {feature_names[index]:<20} {weights[index]: .4f}")

print("\nTop 10 ham words (most negative weights):")
for index in order[:10]:
    print(f"  {feature_names[index]:<20} {weights[index]: .4f}")

# --------------------------------
# 9) Error analysis
# Read the real messages the model got wrong and look for patterns.
# --------------------------------
error_table = pd.DataFrame({
    "text": X_test,
    "true": y_test,
    "predicted": predictions[model_4_name],
})
missed_spam = error_table[(error_table["true"] == "spam") & (error_table["predicted"] == "ham")]
false_alarms = error_table[(error_table["true"] == "ham") & (error_table["predicted"] == "spam")]

print("\n=== 9) ERROR ANALYSIS (model 4) ===")
print("Missed spam:", len(missed_spam), "| False alarms:", len(false_alarms))

print("\nFive missed spam messages:")
for number, (_, row) in enumerate(missed_spam.head(5).iterrows(), start=1):
    print(f"  {number}. {row['text']}")

print("\nFive false alarms:")
for number, (_, row) in enumerate(false_alarms.head(5).iterrows(), start=1):
    print(f"  {number}. {row['text']}")

# --------------------------------
# 10) Five new messages written by me
# At least two spam and two ham. The model returns a label and a spam
# probability. A probability near 0.5 means the model is uncertain.
# --------------------------------
new_messages = [
    ("spam", "Congratulations! You have won a 500 pound Tesco gift card. Call 09061701461 now to claim."),
    ("spam", "URGENT! Your mobile number was selected for a free prize. Text WIN to 80086 today."),
    ("ham", "Hi mum, I will be home around 7. Do you need anything from the shop?"),
    ("ham", "Can we move our meeting to Thursday at 10? I have a doctor appointment."),
    ("unsure", "Free entry to the student event tonight, just bring your ID."),
]

print("\n=== 10) FIVE NEW MESSAGES (model 4) ===")
for my_label, message in new_messages:
    predicted_label = model_4.predict([message])[0]
    spam_probability = model_4.predict_proba([message])[0][1]
    print(f"  My label: {my_label:<6} | Predicted: {predicted_label:<4} | spam probability: {spam_probability:.3f} | {message}")
