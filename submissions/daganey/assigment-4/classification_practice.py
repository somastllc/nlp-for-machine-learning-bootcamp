import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

# Load cleaned dataset
DATA_PATH = "dataset/clean_sms_spam_practice.csv"

df = pd.read_csv(DATA_PATH)

X = df["message"]
y = df["label"]

print("\n========== 1. TRAIN TEST SPLIT ==========")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print(
    "Training spam share:",
    f"{(y_train == 'spam').mean() * 100:.2f}%"
)

print(
    "Testing spam share:",
    f"{(y_test == 'spam').mean() * 100:.2f}%"
)

# Five classification pipelines
models = {
    "1. CountVectorizer + MultinomialNB":
        Pipeline([
            ("vectorizer", CountVectorizer()),
            ("classifier", MultinomialNB())
        ]),

    "2. TF-IDF + MultinomialNB":
        Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("classifier", MultinomialNB())
        ]),

    "3. TF-IDF + Logistic Regression":
        Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("classifier", LogisticRegression(max_iter=1000))
        ]),

    "4. TF-IDF + Balanced Logistic Regression":
        Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            ))
        ]),

    "5. TF-IDF + Stop Words + Balanced Logistic Regression":
        Pipeline([
            ("vectorizer", TfidfVectorizer(stop_words="english")),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            ))
        ])
}

# Train and evaluate all models
results = {}
predictions = {}

print("\n========== 2. MODEL CLASSIFICATION REPORTS ==========")

for name, model in models.items():

    print(f"\n========== {name} ==========")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    print(classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        zero_division=0
    ))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=["spam"],
        zero_division=0
    )

    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Spam Precision": precision[0],
        "Spam Recall": recall[0],
        "Spam F1": f1[0]
    }


# Comparison table
print("\n========== 3. MODEL COMPARISON ==========")

comparison = pd.DataFrame(results).T

print(comparison.round(4).to_string())

best_recall_model = comparison["Spam Recall"].idxmax()

print("\nBest spam recall model:", best_recall_model)

# Compare Naive Bayes models
print("\nNaive Bayes comparison:")

print(
    "CountVectorizer F1:",
    round(comparison.iloc[0]["Spam F1"], 4)
)

print(
    "TF-IDF F1:",
    round(comparison.iloc[1]["Spam F1"], 4)
)


# Model 3 and Model 4
model3_name = "3. TF-IDF + Logistic Regression"
model4_name = "4. TF-IDF + Balanced Logistic Regression"

model3_pred = predictions[model3_name]
model4_pred = predictions[model4_name]


print("\n========== 4. CONFUSION MATRIX: MODEL 3 ==========")

cm3 = confusion_matrix(
    y_test,
    model3_pred,
    labels=["ham", "spam"]
)

print(cm3)

tn3, fp3, fn3, tp3 = cm3.ravel()

print("TN:", tn3)
print("FP:", fp3)
print("FN:", fn3)
print("TP:", tp3)


print("\n========== 5. CONFUSION MATRIX: MODEL 4 ==========")

cm4 = confusion_matrix(
    y_test,
    model4_pred,
    labels=["ham", "spam"]
)

print(cm4)

tn4, fp4, fn4, tp4 = cm4.ravel()

print("TN:", tn4)
print("FP:", fp4)
print("FN:", fn4)
print("TP:", tp4)


# Calculate metrics by hand
print("\n========== 6. METRICS BY HAND ==========")

precision_hand = tp4 / (tp4 + fp4) if (tp4 + fp4) else 0
recall_hand = tp4 / (tp4 + fn4) if (tp4 + fn4) else 0

f1_hand = (
    2 * precision_hand * recall_hand /
    (precision_hand + recall_hand)
    if (precision_hand + recall_hand) else 0
)

print("Precision =", tp4, "/", tp4 + fp4, "=", round(precision_hand, 4))
print("Recall =", tp4, "/", tp4 + fn4, "=", round(recall_hand, 4))
print("F1 =", round(f1_hand, 4))

print("Classification report F1:",
      round(comparison.loc[model4_name, "Spam F1"], 4))


# Class imbalance comparison
print("\n========== 7. CLASS IMBALANCE ==========")

extra_spam_caught = tp4 - tp3
extra_false_alarms = fp4 - fp3

print("Additional spam messages caught:", extra_spam_caught)
print("Additional false alarms:", extra_false_alarms)


# Feature weights
print("\n========== 8. WHAT THE MODEL LEARNED ==========")

tfidf = models[model4_name].named_steps["vectorizer"]
classifier = models[model4_name].named_steps["classifier"]

feature_names = tfidf.get_feature_names_out()
weights = classifier.coef_[0]

top_positive = weights.argsort()[-10:][::-1]
top_negative = weights.argsort()[:10]

print("\n10 words most associated with SPAM:")

for index in top_positive:
    print(feature_names[index], round(weights[index], 4))

print("\n10 words most associated with HAM:")

for index in top_negative:
    print(feature_names[index], round(weights[index], 4))


# Error analysis
print("\n========== 9. ERROR ANALYSIS ==========")

test_results = pd.DataFrame({
    "message": X_test.values,
    "actual": y_test.values,
    "predicted": model4_pred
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

for message in missed_spam["message"].head(5):
    print("-", message)

print("\n5 FALSE ALARMS:")

for message in false_alarms["message"].head(5):
    print("-", message)


# New messages
print("\n========== 10. NEW MESSAGES ==========")

new_messages = [
    "Congratulations! You have won a free cash prize. Call now to claim.",
    "URGENT! You have been selected for a free gift. Reply WIN now.",
    "Hey, are we still meeting tomorrow at the library?",
    "I will call you when I arrive home.",
    "Your account has won a special reward. Claim your free offer today."
]

new_predictions = classifier.predict(
    tfidf.transform(new_messages)
)

new_probabilities = classifier.predict_proba(
    tfidf.transform(new_messages)
)

spam_index = list(classifier.classes_).index("spam")

for message, prediction, probability in zip(
    new_messages,
    new_predictions,
    new_probabilities
):

    print("\nMessage:", message)
    print("Prediction:", prediction)
    print("Spam probability:", round(probability[spam_index], 4))


print("\n========== CLASSIFICATION COMPLETED ==========")