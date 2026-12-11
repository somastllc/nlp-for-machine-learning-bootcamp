
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# STEP 1: LOAD CLEANED DATASET
# ==========================================

print("\n========== STEP 1: LOAD CLEANED DATASET ==========")

df = pd.read_csv("dataset/clean_sms_spam_practice.csv")

df["label"] = (
    df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
)

df = df.dropna(subset=["text", "label"])

X = df["text"].astype(str)
y = df["label"]

print("Dataset shape:", df.shape)
print("\nLabel counts:")
print(y.value_counts())


# ==========================================
# STEP 2: TRAIN / TEST SPLIT
# ==========================================

print("\n========== STEP 2: TRAIN / TEST SPLIT ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

train_spam_share = (y_train == "spam").mean() * 100
test_spam_share = (y_test == "spam").mean() * 100

print(f"Training spam share: {train_spam_share:.2f}%")
print(f"Testing spam share: {test_spam_share:.2f}%")


# ==========================================
# STEP 3: BUILD FIVE CLASSIFICATION PIPELINES
# ==========================================

print("\n========== STEP 3: BUILD CLASSIFIERS ==========")

models = {
    "Model 1 - Count + Naive Bayes": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB())
    ]),

    "Model 2 - TF-IDF + Naive Bayes": Pipeline([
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


# ==========================================
# STEP 4: TRAIN AND EVALUATE FIVE MODELS
# ==========================================

print("\n========== STEP 4: MODEL TRAINING & EVALUATION ==========")

results = {}
predictions = {}

for name, model in models.items():

    print(f"\n{'=' * 65}")
    print(name)
    print("=" * 65)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    print("\nClassification Report:")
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


# ==========================================
# STEP 5: MODEL COMPARISON TABLE
# ==========================================

print("\n========== STEP 5: MODEL COMPARISON ==========")

comparison = pd.DataFrame(results).T

print(comparison.round(4).to_string())

best_recall_model = comparison["Spam Recall"].idxmax()

print("\nBest spam recall:", best_recall_model)

print(
    "\nNaive Bayes comparison:"
    "\nCountVectorizer spam F1:",
    round(comparison.loc[
        "Model 1 - Count + Naive Bayes", "Spam F1"
    ], 4)
)

print(
    "TF-IDF spam F1:",
    round(comparison.loc[
        "Model 2 - TF-IDF + Naive Bayes", "Spam F1"
    ], 4)
)


# ==========================================
# STEP 6: CONFUSION MATRICES
# ==========================================

print("\n========== STEP 6: CONFUSION MATRICES ==========")

for model_name in [
    "Model 3 - TF-IDF + Logistic Regression",
    "Model 4 - TF-IDF + Balanced Logistic Regression"
]:

    cm = confusion_matrix(
        y_test,
        predictions[model_name],
        labels=["ham", "spam"]
    )

    tn, fp, fn, tp = cm.ravel()

    print(f"\n{model_name}")
    print("Confusion Matrix:")
    print(cm)

    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)


# ==========================================
# STEP 7: METRICS BY HAND - MODEL 4
# ==========================================

print("\n========== STEP 7: MANUAL METRIC CALCULATIONS ==========")

model4_name = "Model 4 - TF-IDF + Balanced Logistic Regression"

cm4 = confusion_matrix(
    y_test,
    predictions[model4_name],
    labels=["ham", "spam"]
)

tn, fp, fn, tp = cm4.ravel()

precision = tp / (tp + fp) if (tp + fp) else 0
recall = tp / (tp + fn) if (tp + fn) else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)

print(f"Precision = TP / (TP + FP) = {tp} / ({tp} + {fp}) = {precision:.4f}")

print(f"Recall = TP / (TP + FN) = {tp} / ({tp} + {fn}) = {recall:.4f}")

print(
    f"F1 = 2 * Precision * Recall / (Precision + Recall)"
    f" = {f1:.4f}"
)

print("\nClassification report values:")
print("Precision:", precision_score(
    y_test, predictions[model4_name],
    pos_label="spam", zero_division=0
))
print("Recall:", recall_score(
    y_test, predictions[model4_name],
    pos_label="spam", zero_division=0
))
print("F1:", f1_score(
    y_test, predictions[model4_name],
    pos_label="spam", zero_division=0
))


# ==========================================
# STEP 8: CLASS IMBALANCE COMPARISON
# ==========================================

print("\n========== STEP 8: CLASS IMBALANCE ==========")

model3_name = "Model 3 - TF-IDF + Logistic Regression"

cm3 = confusion_matrix(
    y_test,
    predictions[model3_name],
    labels=["ham", "spam"]
)

tn3, fp3, fn3, tp3 = cm3.ravel()

print("Model 3 spam caught (TP):", tp3)
print("Model 4 spam caught (TP):", tp)

print("Additional spam caught:", tp - tp3)
print("Additional false alarms:", fp - fp3)


# ==========================================
# STEP 9: FEATURE WEIGHTS
# ==========================================

print("\n========== STEP 9: WHAT THE MODEL LEARNED ==========")

model4 = models[model4_name]

vectorizer = model4.named_steps["vectorizer"]
classifier = model4.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
weights = classifier.coef_[0]

top_positive = np.argsort(weights)[-10:][::-1]
top_negative = np.argsort(weights)[:10]

print("\nTop 10 words indicating SPAM:")

for index in top_positive:
    print(f"{feature_names[index]}: {weights[index]:.4f}")

print("\nTop 10 words indicating HAM:")

for index in top_negative:
    print(f"{feature_names[index]}: {weights[index]:.4f}")


# ==========================================
# STEP 10: ERROR ANALYSIS
# ==========================================

print("\n========== STEP 10: ERROR ANALYSIS ==========")

model4_predictions = predictions[model4_name]

error_df = pd.DataFrame({
    "message": X_test.values,
    "actual": y_test.values,
    "predicted": model4_predictions
})

missed_spam = error_df[
    (error_df["actual"] == "spam") &
    (error_df["predicted"] == "ham")
]

false_alarms = error_df[
    (error_df["actual"] == "ham") &
    (error_df["predicted"] == "spam")
]

print("\nFive MISSED SPAM messages:")

if len(missed_spam):
    print(missed_spam.head(5).to_string(index=False))
else:
    print("No missed spam messages.")

print("\nFive FALSE ALARMS:")

if len(false_alarms):
    print(false_alarms.head(5).to_string(index=False))
else:
    print("No false alarms.")


# ==========================================
# STEP 11: PREDICT NEW MESSAGES
# ==========================================

print("\n========== STEP 11: NEW MESSAGE PREDICTIONS ==========")

new_messages = [
    "Congratulations! You have won a free prize. Call now!",
    "URGENT! Claim your free cash reward by clicking this link.",
    "Hey, are we meeting tomorrow at the library?",
    "Please send me the assignment notes when you are free.",
    "You have been selected for a free vacation. Reply WIN now!"
]

new_predictions = model4.predict(new_messages)

spam_index = list(classifier.classes_).index("spam")

spam_probabilities = model4.predict_proba(new_messages)[:, spam_index]

for i, message in enumerate(new_messages):

    print(f"\nMessage {i + 1}: {message}")
    print("Predicted label:", new_predictions[i])
    print(f"Spam probability: {spam_probabilities[i]:.4f}")


print("\n========== CLASSIFICATION COMPLETED ==========")
