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
    confusion_matrix
)

print("=" * 70)
print("CLASSIFICATION PRACTICE - SMS SPAM")
print("=" * 70)

# STEP 1: Load cleaned dataset
print("\n--- STEP 1: LOAD CLEANED DATA ---")

df = pd.read_csv("dataset/clean_sms_spam_practice.csv")

print("Dataset shape:", df.shape)
print(df.head())

# Convert labels into binary values
df["label"] = df["label"].str.lower().str.strip()
df["label"] = df["label"].map({"ham": 0, "spam": 1})

df = df.dropna(subset=["label", "text"])

X = df["text"]
y = df["label"].astype(int)

# STEP 2: Train/test split
print("\n--- STEP 2: TRAIN TEST SPLIT ---")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

print("Training size:", len(X_train))
print("Testing size:", len(X_test))

print("Training spam share:", round(y_train.mean() * 100, 2), "%")
print("Testing spam share:", round(y_test.mean() * 100, 2), "%")

# STEP 3: Build five models
print("\n--- STEP 3: BUILD FIVE MODELS ---")

models = {
    "Model 1 - Count + NB": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB())
    ]),

    "Model 2 - TFIDF + NB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", MultinomialNB())
    ]),

    "Model 3 - TFIDF + LR": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "Model 4 - Balanced LR": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Model 5 - Balanced LR + Stopwords": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])
}

results = {}
predictions = {}

# STEP 4: Train and evaluate
print("\n--- STEP 4: TRAIN AND EVALUATE ---")

for name, model in models.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    print(classification_report(
        y_test,
        y_pred,
        target_names=["Ham", "Spam"],
        zero_division=0
    ))

    results[name] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "spam_precision": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )["1"]["precision"] if "1" in classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ) else classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )["Spam"]["precision"],
    }

# STEP 5: Comparison table
print("\n--- STEP 5: MODEL COMPARISON ---")

comparison = []

for name, model in models.items():

    pred = predictions[name]

    report = classification_report(
        y_test, pred, output_dict=True, zero_division=0
    )

    spam_metrics = report["1"]

    comparison.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Spam Precision": round(spam_metrics["precision"], 4),
        "Spam Recall": round(spam_metrics["recall"], 4),
        "Spam F1": round(spam_metrics["f1-score"], 4)
    })

comparison_df = pd.DataFrame(comparison)

print(comparison_df.to_string(index=False))

print("\nBest spam recall:")
print(comparison_df.loc[
    comparison_df["Spam Recall"].idxmax()
])

print("\nNaive Bayes comparison:")
print(comparison_df.iloc[:2].to_string(index=False))

# STEP 6: Confusion matrices for Model 3 and Model 4
print("\n--- STEP 6: CONFUSION MATRICES ---")

for name in ["Model 3 - TFIDF + LR", "Model 4 - Balanced LR"]:

    pred = predictions[name]

    cm = confusion_matrix(y_test, pred, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    print("\n", name)
    print(cm)

    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

# STEP 7: Hand calculation using Model 4
print("\n--- STEP 7: HAND METRIC CALCULATION ---")

pred4 = predictions["Model 4 - Balanced LR"]

cm4 = confusion_matrix(y_test, pred4, labels=[0, 1])

tn, fp, fn, tp = cm4.ravel()

precision = tp / (tp + fp) if (tp + fp) else 0
recall = tp / (tp + fn) if (tp + fn) else 0
f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0

print("Precision = TP / (TP + FP)")
print(f"Precision = {tp} / ({tp} + {fp}) = {precision:.4f}")

print("\nRecall = TP / (TP + FN)")
print(f"Recall = {tp} / ({tp} + {fn}) = {recall:.4f}")

print("\nF1 = 2 * Precision * Recall / (Precision + Recall)")
print(f"F1 = {f1:.4f}")

# STEP 8: Compare Model 3 and Model 4
print("\n--- STEP 8: CLASS IMBALANCE COMPARISON ---")

pred3 = predictions["Model 3 - TFIDF + LR"]

cm3 = confusion_matrix(y_test, pred3, labels=[0, 1])
tn3, fp3, fn3, tp3 = cm3.ravel()

cm4 = confusion_matrix(y_test, pred4, labels=[0, 1])
tn4, fp4, fn4, tp4 = cm4.ravel()

print("Additional spam caught:", tp4 - tp3)
print("Additional false alarms:", fp4 - fp3)

# STEP 9: Feature weights Model 4
print("\n--- STEP 9: WHAT THE MODEL LEARNED ---")

model4 = models["Model 4 - Balanced LR"]

vectorizer4 = model4.named_steps["vectorizer"]
classifier4 = model4.named_steps["classifier"]

feature_names = vectorizer4.get_feature_names_out()
weights = classifier4.coef_[0]

sorted_indices = np.argsort(weights)

print("\n10 words with most negative weights (Ham):")

for i in sorted_indices[:10]:
    print(feature_names[i], round(weights[i], 4))

print("\n10 words with most positive weights (Spam):")

for i in sorted_indices[-10:][::-1]:
    print(feature_names[i], round(weights[i], 4))

# STEP 10: Error analysis
print("\n--- STEP 10: ERROR ANALYSIS ---")

test_results = pd.DataFrame({
    "text": X_test.values,
    "actual": y_test.values,
    "predicted": pred4
})

missed_spam = test_results[
    (test_results["actual"] == 1) &
    (test_results["predicted"] == 0)
]

false_alarms = test_results[
    (test_results["actual"] == 0) &
    (test_results["predicted"] == 1)
]

print("\n5 Missed Spam Messages:")

if len(missed_spam) > 0:
    print(missed_spam["text"].head(5).to_string(index=False))
else:
    print("No missed spam messages.")

print("\n5 False Alarm Messages:")

if len(false_alarms) > 0:
    print(false_alarms["text"].head(5).to_string(index=False))
else:
    print("No false alarm messages.")

# STEP 11: New messages
print("\n--- STEP 11: TEST NEW MESSAGES ---")

new_messages = [
    "Congratulations! You have won a free prize. Call now!",
    "URGENT! Claim your cash reward today.",
    "Hello, are we meeting for lunch today?",
    "I will call you when I arrive home.",
    "Win a free gift by clicking this link now!"
]

for message in new_messages:

    prediction = model4.predict([message])[0]
    probability = model4.predict_proba([message])[0][1]

    label = "SPAM" if prediction == 1 else "HAM"

    print("\nMessage:", message)
    print("Prediction:", label)
    print("Spam probability:", round(probability * 100, 2), "%")

print("\n" + "=" * 70)
print("CLASSIFICATION PRACTICE COMPLETED")
print("=" * 70)