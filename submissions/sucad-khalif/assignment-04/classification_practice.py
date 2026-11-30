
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
    precision_score,
    recall_score,
    f1_score
)

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 7

# 1) LOAD DATA AND TRAIN/TEST SPLIT


print("\n=== 1) LOAD CLEANED DATASET ===")

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["text", "label"]).copy()
df["label"] = df["label"].str.strip().str.lower()

print("Rows:", len(df))
print("Labels:", df["label"].value_counts().to_dict())

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n=== TRAINING SET ===")
print("Rows:", len(X_train))
print("Spam messages:", (y_train == "spam").sum())
print("Spam share:", round((y_train == "spam").mean() * 100, 2), "%")

print("\n=== TEST SET ===")
print("Rows:", len(X_test))
print("Spam messages:", (y_test == "spam").sum())
print("Spam share:", round((y_test == "spam").mean() * 100, 2), "%")

print(
    "\nExplanation: stratify=y keeps approximately the same "
    "ham and spam proportions in both sets."
)


# 2) FIVE CLASSIFICATION PIPELINES


print("\n=== 2) TRAIN FIVE CLASSIFICATION PIPELINES ===")

models = {
    "Model 1 - Count + NB": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("model", MultinomialNB())
    ]),

    "Model 2 - TF-IDF + NB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", MultinomialNB())
    ]),

    "Model 3 - TF-IDF + Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Model 4 - TF-IDF + Balanced Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Model 5 - TF-IDF Stop Words + Balanced LR": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])
}

results = {}

for name, model in models.items():

    print("\n--------------------------------------")
    print(name)
    print("--------------------------------------")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    results[name] = {
        "model": model,
        "predictions": predictions,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, pos_label="spam", zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, pos_label="spam", zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, pos_label="spam", zero_division=0
        )
    }

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))


# 3) MODEL COMPARISON TABLE


print("\n=== 3) MODEL COMPARISON TABLE ===")

comparison = pd.DataFrame([
    {
        "Model": name,
        "Accuracy": result["accuracy"],
        "Spam Precision": result["precision"],
        "Spam Recall": result["recall"],
        "Spam F1": result["f1"]
    }
    for name, result in results.items()
])

print(comparison.to_string(
    index=False,
    formatters={
        "Accuracy": "{:.4f}".format,
        "Spam Precision": "{:.4f}".format,
        "Spam Recall": "{:.4f}".format,
        "Spam F1": "{:.4f}".format
    }
))

best_model = comparison.loc[
    comparison["Spam Recall"].idxmax()
]

print("\nBest spam recall:")
print(best_model["Model"])
print("Recall:", round(best_model["Spam Recall"], 4))

# Compare CountVectorizer and TF-IDF with Naive Bayes
count_f1 = results["Model 1 - Count + NB"]["f1"]
tfidf_f1 = results["Model 2 - TF-IDF + NB"]["f1"]

print("\nNaive Bayes comparison:")
print("CountVectorizer F1:", round(count_f1, 4))
print("TF-IDF F1:", round(tfidf_f1, 4))

if count_f1 > tfidf_f1:
    print("CountVectorizer performed better on spam F1.")
elif tfidf_f1 > count_f1:
    print("TF-IDF performed better on spam F1.")
else:
    print("Both performed equally on spam F1.")


# 4) CONFUSION MATRICES: MODELS 3 AND 4


print("\n=== 4) CONFUSION MATRICES ===")

model3_name = "Model 3 - TF-IDF + Logistic Regression"
model4_name = "Model 4 - TF-IDF + Balanced Logistic Regression"


def show_confusion_matrix(name, predictions):

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["spam", "ham"]
    )

    # Matrix layout: [[TP, FN], [FP, TN]]
    tp, fn, fp, tn = matrix.ravel()

    print("\n", name)
    print(matrix)

    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)
    print("TN:", tn)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }


cm3 = show_confusion_matrix(
    model3_name,
    results[model3_name]["predictions"]
)

cm4 = show_confusion_matrix(
    model4_name,
    results[model4_name]["predictions"]
)


# 5) CALCULATE PRECISION, RECALL AND F1 BY HAND


print("\n=== 5) MANUAL METRICS FOR MODEL 4 ===")

tp = cm4["TP"]
fp = cm4["FP"]
fn = cm4["FN"]

precision = tp / (tp + fp) if (tp + fp) > 0 else 0

recall = tp / (tp + fn) if (tp + fn) > 0 else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) > 0 else 0
)

print(f"Precision = {tp} / ({tp} + {fp}) = {precision:.4f}")
print(f"Recall = {tp} / ({tp} + {fn}) = {recall:.4f}")
print(f"F1 = 2 * P * R / (P + R) = {f1:.4f}")

print("\nCheck against classification report:")
print("Manual Precision:", round(precision, 4))
print("Report Precision:", round(results[model4_name]["precision"], 4))

print("Manual Recall:", round(recall, 4))
print("Report Recall:", round(results[model4_name]["recall"], 4))

print("Manual F1:", round(f1, 4))
print("Report F1:", round(results[model4_name]["f1"], 4))



# 6) CLASS IMBALANCE: MODEL 3 VS MODEL 4


print("\n=== 6) CLASS IMBALANCE COMPARISON ===")

extra_spam = cm4["TP"] - cm3["TP"]
extra_false_alarms = cm4["FP"] - cm3["FP"]

print("Model 3 spam caught:", cm3["TP"])
print("Model 4 spam caught:", cm4["TP"])

print("Additional spam caught:", extra_spam)

print("\nModel 3 false alarms:", cm3["FP"])
print("Model 4 false alarms:", cm4["FP"])

print("Additional false alarms:", extra_false_alarms)


# 7) WHAT THE MODEL LEARNED: FEATURE WEIGHTS


print("\n=== 7) WHAT MODEL 4 LEARNED ===")

balanced_model = results[model4_name]["model"]

feature_names = (
    balanced_model
    .named_steps["vectorizer"]
    .get_feature_names_out()
)

weights = balanced_model.named_steps["model"].coef_[0]

order = weights.argsort()

print("\nTop 10 positive weights (spam-related words):")

for index in order[-10:][::-1]:
    print(feature_names[index], ":", round(weights[index], 4))

print("\nTop 10 negative weights (ham-related words):")

for index in order[:10]:
    print(feature_names[index], ":", round(weights[index], 4))



# 8) ERROR ANALYSIS: 5 MISSED SPAM AND 5 FALSE ALARMS


print("\n=== 8) ERROR ANALYSIS ===")

balanced_predictions = results[model4_name]["predictions"]

error_results = pd.DataFrame({
    "text": X_test.reset_index(drop=True),
    "true": y_test.reset_index(drop=True),
    "predicted": pd.Series(balanced_predictions)
})

missed_spam = error_results[
    (error_results["true"] == "spam") &
    (error_results["predicted"] == "ham")
]

false_alarms = error_results[
    (error_results["true"] == "ham") &
    (error_results["predicted"] == "spam")
]

print("\n5 MISSED SPAM MESSAGES:")

if missed_spam.empty:
    print("No missed spam messages.")
else:
    for message in missed_spam["text"].head(5):
        print("-", message)

print("\n5 FALSE ALARMS:")

if false_alarms.empty:
    print("No false alarms.")
else:
    for message in false_alarms["text"].head(5):
        print("-", message)



# 9) FIVE NEW MESSAGES


print("\n=== 9) NEW SMS MESSAGE PREDICTIONS ===")

new_messages = [
    # Ham
    "Hi, are we meeting at the library today?",
    "I will call you when I arrive home.",

    # Spam
    "Congratulations! You have won a free prize. Call now.",
    "URGENT! You have been selected for a cash reward. Reply WIN.",

    # Ham
    "Please bring your class notes tomorrow."
]

model = results[model4_name]["model"]

classes = list(model.named_steps["model"].classes_)
spam_index = classes.index("spam")

predictions = model.predict(new_messages)
probabilities = model.predict_proba(new_messages)

for i, message in enumerate(new_messages):

    spam_probability = probabilities[i][spam_index]

    print("\nMessage:", message)
    print("Prediction:", predictions[i])

    print(
        "Spam probability:",
        round(spam_probability * 100, 2),
        "%"
    )


