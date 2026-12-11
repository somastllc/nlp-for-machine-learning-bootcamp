import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 7


# --------------------------------
# 1) Load cleaned dataset
# --------------------------------
df = pd.read_csv(DATA_PATH)

print("\n=== 1) LOAD CLEANED DATASET ===")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")


# --------------------------------
# 2) Train/test split
# 80% training, 20% test
# Stratification keeps the class proportions similar.
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["label"],
)

print("\n=== 2) STRATIFIED TRAIN/TEST SPLIT ===")
print("Training messages:", len(X_train))
print("Training spam share:", round((y_train == "spam").mean() * 100, 2), "%")
print("Test messages:", len(X_test))
print("Test spam share:", round((y_test == "spam").mean() * 100, 2), "%")


# --------------------------------
# 3) Five classification pipelines
# --------------------------------
models = {
    "1. CountVectorizer + MultinomialNB": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("model", MultinomialNB()),
    ]),

    "2. TF-IDF + MultinomialNB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", MultinomialNB()),
    ]),

    "3. TF-IDF + Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000)),
    ]),

    "4. TF-IDF + Balanced Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        )),
    ]),

    "5. TF-IDF + English Stopwords + Balanced Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        )),
    ]),
}


predictions = {}
metrics = {}


for name, model in models.items():
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)

    print("\n===", name, "===")
    print(classification_report(
        y_test,
        predictions[name],
        target_names=["ham", "spam"],
        zero_division=0,
    ))

    metrics[name] = {
        "Accuracy": accuracy_score(y_test, predictions[name]),
        "Spam Precision": precision_score(
            y_test,
            predictions[name],
            pos_label="spam",
            zero_division=0,
        ),
        "Spam Recall": recall_score(
            y_test,
            predictions[name],
            pos_label="spam",
            zero_division=0,
        ),
        "Spam F1": f1_score(
            y_test,
            predictions[name],
            pos_label="spam",
            zero_division=0,
        ),
    }


# --------------------------------
# 4) Comparison table
# --------------------------------
comparison = pd.DataFrame(metrics).T

print("\n=== 4) MODEL COMPARISON ===")
print(comparison.round(3))

best_recall = comparison["Spam Recall"].idxmax()

print("\nBest spam recall:", best_recall)
print("Spam recall:", round(comparison.loc[best_recall, "Spam Recall"], 3))


nb_count_recall = comparison.loc[
    "1. CountVectorizer + MultinomialNB",
    "Spam Recall"
]

nb_tfidf_recall = comparison.loc[
    "2. TF-IDF + MultinomialNB",
    "Spam Recall"
]

print("\nNaive Bayes comparison:")
print("CountVectorizer spam recall:", round(nb_count_recall, 3))
print("TF-IDF spam recall:", round(nb_tfidf_recall, 3))


# --------------------------------
# 5) Confusion matrices
# --------------------------------
model_3_name = "3. TF-IDF + Logistic Regression"
model_4_name = "4. TF-IDF + Balanced Logistic Regression"

cm_3 = confusion_matrix(
    y_test,
    predictions[model_3_name],
    labels=["spam", "ham"],
)

cm_4 = confusion_matrix(
    y_test,
    predictions[model_4_name],
    labels=["spam", "ham"],
)

print("\n=== 5) CONFUSION MATRIX: MODEL 3 ===")
print("Rows = actual, columns = predicted")
print(pd.DataFrame(
    cm_3,
    index=["Actual spam", "Actual ham"],
    columns=["Predicted spam", "Predicted ham"],
))

print("\n=== MODEL 3 VALUES ===")
tp_3 = cm_3[0, 0]
fn_3 = cm_3[0, 1]
fp_3 = cm_3[1, 0]
tn_3 = cm_3[1, 1]

print("TP:", tp_3)
print("FP:", fp_3)
print("FN:", fn_3)
print("TN:", tn_3)


print("\n=== 5) CONFUSION MATRIX: MODEL 4 ===")
print("Rows = actual, columns = predicted")
print(pd.DataFrame(
    cm_4,
    index=["Actual spam", "Actual ham"],
    columns=["Predicted spam", "Predicted ham"],
))

print("\n=== MODEL 4 VALUES ===")
tp_4 = cm_4[0, 0]
fn_4 = cm_4[0, 1]
fp_4 = cm_4[1, 0]
tn_4 = cm_4[1, 1]

print("TP:", tp_4)
print("FP:", fp_4)
print("FN:", fn_4)
print("TN:", tn_4)


# --------------------------------
# 6) Metrics by hand
# --------------------------------
precision_hand = tp_4 / (tp_4 + fp_4)
recall_hand = tp_4 / (tp_4 + fn_4)
f1_hand = 2 * precision_hand * recall_hand / (precision_hand + recall_hand)

print("\n=== 6) MODEL 4 METRICS BY HAND ===")

print(
    "Precision = TP / (TP + FP) =",
    tp_4,
    "/",
    tp_4 + fp_4,
    "=",
    round(precision_hand, 4),
)

print(
    "Recall = TP / (TP + FN) =",
    tp_4,
    "/",
    tp_4 + fn_4,
    "=",
    round(recall_hand, 4),
)

print(
    "F1 = 2 * Precision * Recall / (Precision + Recall) =",
    round(f1_hand, 4),
)

print("\nClassification report values:")
print(
    "Precision:",
    round(metrics[model_4_name]["Spam Precision"], 4),
)

print(
    "Recall:",
    round(metrics[model_4_name]["Spam Recall"], 4),
)

print(
    "F1:",
    round(metrics[model_4_name]["Spam F1"], 4),
)


# --------------------------------
# 7) Class imbalance comparison
# --------------------------------
tp_model_3 = tp_3
tp_model_4 = tp_4

fp_model_3 = fp_3
fp_model_4 = fp_4

extra_spam_caught = tp_model_4 - tp_model_3
extra_false_alarms = fp_model_4 - fp_model_3

print("\n=== 7) CLASS IMBALANCE COMPARISON ===")
print("Model 3 spam caught:", tp_model_3)
print("Model 4 spam caught:", tp_model_4)
print("Additional spam caught:", extra_spam_caught)

print("Model 3 false alarms:", fp_model_3)
print("Model 4 false alarms:", fp_model_4)
print("Additional false alarms:", extra_false_alarms)


# --------------------------------
# 8) What the model learned
# --------------------------------
balanced_model = models[model_4_name]

feature_names = balanced_model.named_steps["vectorizer"].get_feature_names_out()
weights = balanced_model.named_steps["model"].coef_[0]

order = weights.argsort()

print("\n=== 8) WHAT MODEL 4 LEARNED ===")

print("10 strongest positive spam features:")

for index in order[-10:][::-1]:
    print(
        " ",
        feature_names[index],
        "| weight:",
        round(weights[index], 4),
    )

print("\n10 strongest negative ham features:")

for index in order[:10]:
    print(
        " ",
        feature_names[index],
        "| weight:",
        round(weights[index], 4),
    )


# --------------------------------
# 9) Error analysis
# --------------------------------
results = pd.DataFrame({
    "text": X_test,
    "true": y_test,
    "predicted": predictions[model_4_name],
})

missed_spam = results[
    (results["true"] == "spam") &
    (results["predicted"] == "ham")
]

false_alarms = results[
    (results["true"] == "ham") &
    (results["predicted"] == "spam")
]

print("\n=== 9) ERROR ANALYSIS ===")

print("Missed spam:", len(missed_spam))
print("False alarms:", len(false_alarms))

print("\nFive missed spam messages:")

for text in missed_spam["text"].head(5):
    print(" -", text)

print("\nFive false alarms:")

for text in false_alarms["text"].head(5):
    print(" -", text)


# --------------------------------
# 10) New messages
# --------------------------------
new_messages = [
    "Congratulations! You have won a free cash prize. Claim it now!",
    "URGENT! Call now to receive your £1000 reward.",
    "Are we still meeting for lunch tomorrow?",
    "Please send me the notes from today's class.",
    "Hey, can you call me when you get home?",
]

print("\n=== 10) NEW MESSAGE PREDICTIONS ===")

for message in new_messages:
    prediction = balanced_model.predict([message])[0]
    spam_probability = balanced_model.predict_proba([message])[0][
        list(balanced_model.named_steps["model"].classes_).index("spam")
    ]

    print(
        prediction,
        "| spam probability:",
        round(spam_probability, 3),
        "|",
        message,
    )