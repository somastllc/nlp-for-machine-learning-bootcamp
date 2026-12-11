import re

import numpy as np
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

data_path = "dataset/clean_sms.csv"
df = pd.read_csv(data_path)
print(df.head())

X = df["text"]
y = df["label"]

X_train, X_test, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=7, stratify=y
)

print("train , test")
print("train sample", len(X_train))
print("test sample", len(X_test))

print("train label\n", ytrain.value_counts())
print("test label\n", ytest.value_counts())

# Build 5 models
models = {
    "1. count + multinomialnb": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB()),
    ]),
    "2. TfidfVectorizer + MultinomialNB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", MultinomialNB()),
    ]),
    "3. TfidfVectorizer + LogisticRegression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]),
    "4. TfidfVectorizer + LogisticRegression (balanced)": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "5. TfidfVectorizer (stop_words) + LogisticRegression (balanced)": (
        Pipeline([
            ("vectorizer", TfidfVectorizer(stop_words="english")),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])
    ),
}

# Train all models
for name, model in models.items():
    model.fit(X_train, ytrain)
    print(f"{name}: complete training")

# Evaluation
five_models = {}

for name, model in models.items():
    prediction = model.predict(X_test)
    print("=" * 60)
    print(f"MODEL: {name}")
    print("=" * 60)
    print(classification_report(ytest, prediction, target_names=["ham", "spam"]))
    five_models[name] = prediction

# 5. Confusion matrices for Model 3 and Model 4
print("=" * 60)
print("5. CONFUSION MATRICES")
print("=" * 60)

model3 = confusion_matrix(
    ytest,
    five_models["3. TfidfVectorizer + LogisticRegression"],
    labels=["ham", "spam"],
)
print("Model 3 confusion matrix:\n", model3)

model4 = confusion_matrix(
    ytest,
    five_models["4. TfidfVectorizer + LogisticRegression (balanced)"],
    labels=["ham", "spam"],
)
print("Model 4 confusion matrix:\n", model4)

# 6. Metrics by hand (from Model 4 confusion matrix)
print("=" * 60)
print("6. METRICS BY HAND (MODEL 4)")
print("=" * 60)

TN3, FP3, FN3, TP3 = model3.ravel()
TN4, FP4, FN4, TP4 = model4.ravel()

precision4 = TP4 / (TP4 + FP4)
recall4 = TP4 / (TP4 + FN4)
f1_4 = 2 * (precision4 * recall4) / (precision4 + recall4)
accuracy4 = (TP4 + TN4) / (TP4 + TN4 + FP4 + FN4)

print(f"TN={TN4}, FP={FP4}, FN={FN4}, TP={TP4}")
print("precision:", round(precision4, 4))
print("recall:", round(recall4, 4))
print("f1-score:", round(f1_4, 4))
print("accuracy:", round(accuracy4, 4))

# 7. Class imbalance
print("=" * 60)
print("7. CLASS IMBALANCE")
print("=" * 60)
print("Total label counts:\n", df["label"].value_counts())
print("Total label percentage (%):\n", round(df["label"].value_counts(normalize=True) * 100, 2))
print("Train label percentage (%):\n", round(ytrain.value_counts(normalize=True) * 100, 2))
print("Test label percentage (%):\n", round(ytest.value_counts(normalize=True) * 100, 2))

extra_spam_caught = TP4 - TP3
extra_false_alarms = FP4 - FP3
print(f"Model 3 -> TP={TP3}, FP={FP3}, FN={FN3}, TN={TN3}")
print(f"Model 4 -> TP={TP4}, FP={FP4}, FN={FN4}, TN={TN4}")
print(f"Extra spam caught by balanced model: {extra_spam_caught}")
print(f"Extra false alarms caused by balanced model: {extra_false_alarms}")

# 8. What the model learned (Model 4 top positive & negative weights)
print("=" * 60)
print("8. WHAT THE MODEL LEARNED (MODEL 4)")
print("=" * 60)

m4_pipe = models["4. TfidfVectorizer + LogisticRegression (balanced)"]
vec4 = m4_pipe.named_steps["vectorizer"]
clf4 = m4_pipe.named_steps["classifier"]

feature_names = np.array(vec4.get_feature_names_out())
weights = clf4.coef_[0]

top_pos_idx = np.argsort(weights)[-10:][::-1]
top_neg_idx = np.argsort(weights)[:10]

print("Top 10 positive weights (towards spam):")
for word, w in zip(feature_names[top_pos_idx], weights[top_pos_idx]):
    print(f" {word}: {w:.4f}")

print("\nTop 10 negative weights (towards ham):")
for word, w in zip(feature_names[top_neg_idx], weights[top_neg_idx]):
    print(f" {word}: {w:.4f}")

# 9. Error analysis (Model 4: 5 missed spam & 5 false alarms)
print("=" * 60)
print("9. ERROR ANALYSIS (MODEL 4)")
print("=" * 60)

y_pred4 = five_models["4. TfidfVectorizer + LogisticRegression (balanced)"]
test_df = pd.DataFrame({
    "text": X_test.values,
    "actual": ytest.values,
    "predicted": y_pred4,
})

missed_spam = test_df[(test_df["actual"] == "spam") & (test_df["predicted"] == "ham")]
false_alarms = test_df[(test_df["actual"] == "ham") & (test_df["predicted"] == "spam")]

print("5 Missed Spam messages (actual='spam', predicted='ham'):")
for i, msg in enumerate(missed_spam["text"].head(5), 1):
    print(f" {i}. {msg}")

print("\n5 False Alarm messages (actual='ham', predicted='spam'):")
for i, msg in enumerate(false_alarms["text"].head(5), 1):
    print(f" {i}. {msg}")

# 10. New messages (Model 4 predictions & spam probabilities)
print("=" * 60)
print("10. NEW MESSAGES (MODEL 4)")
print("=" * 60)

new_messages = [
    "Congratulations! You won a free iPhone. Call 0800123456 now to claim your prize!",
    "URGENT: Your bank account is suspended. Click here to verify your PIN immediately.",
    "Hey, are we still meeting at the library at 3pm today?",
    "Can you send me the notes from today's lecture when you get home?",
    "Don't forget to buy milk and bread on your way back.",
]

new_preds = m4_pipe.predict(new_messages)
new_probs = m4_pipe.predict_proba(new_messages)
spam_idx = list(clf4.classes_).index("spam")

for i, (msg, pred, prob) in enumerate(zip(new_messages, new_preds, new_probs), 1):
    print(f" {i}. [{pred.upper()} | spam_prob={prob[spam_idx]:.4f}] {msg}")
