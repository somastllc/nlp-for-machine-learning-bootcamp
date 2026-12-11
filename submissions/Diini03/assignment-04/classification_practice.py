import sys

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 7

NEW_MESSAGES = {
    "Spam 1": "WINNER!! You have been selected to receive a free 500 pound gift card. Text CLAIM to 80808 now",
    "Spam 2": "URGENT: your bank account is locked. Call 09012345678 to unlock it today",
    "Ham 1": "Are you coming to class tomorrow? The lecture starts at 9",
    "Ham 2": "Mom said dinner is ready, come home before it gets cold",
    "Tricky": "Free tonight? Call me when you finish work, I have news",
}


def heading(number, title):
    print("\n=== " + str(number) + ") " + title + " ===")


def spam_scores(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Spam precision": precision_score(y_true, y_pred, pos_label="spam"),
        "Spam recall": recall_score(y_true, y_pred, pos_label="spam"),
        "Spam F1": f1_score(y_true, y_pred, pos_label="spam"),
    }


def matrix_table(y_true, y_pred):
    return pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=["spam", "ham"]),
        index=["Actual: spam", "Actual: ham"],
        columns=["Pred: spam", "Pred: ham"],
    )


def cells(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=["ham", "spam"]).ravel()
    return int(tp), int(fp), int(fn), int(tn)


df = pd.read_csv(DATA_PATH)

heading(1, "LOAD THE CLEAN DATA")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum(), "| Duplicate text:", df["text"].duplicated().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 1), "%")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"]
)

heading(2, "STRATIFIED TRAIN AND TEST SPLIT")
print("Settings: test_size =", TEST_SIZE, "| random_state =", RANDOM_STATE, "| stratify = label")
print("Training messages:", len(X_train), "| spam:", int((y_train == "spam").sum()), "| spam share:", round((y_train == "spam").mean() * 100, 2), "%")
print("Test messages:    ", len(X_test), "| spam:", int((y_test == "spam").sum()), "| spam share:", round((y_test == "spam").mean() * 100, 2), "%")

MODELS = {
    "1) CountVectorizer + MultinomialNB": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("model", MultinomialNB()),
    ]),
    "2) TfidfVectorizer + MultinomialNB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", MultinomialNB()),
    ]),
    "3) TfidfVectorizer + LogisticRegression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000)),
    ]),
    "4) TfidfVectorizer + LogisticRegression balanced": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "5) TfidfVectorizer stop words + LogisticRegression balanced": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
}

heading(3, "FIVE PIPELINES AND THEIR CLASSIFICATION REPORTS")
predictions = {}
for name, pipeline in MODELS.items():
    pipeline.fit(X_train, y_train)
    predictions[name] = pipeline.predict(X_test)
    print("\nModel " + name)
    print(classification_report(y_test, predictions[name], digits=3))

names = list(MODELS)

heading(4, "COMPARISON TABLE (spam is the positive class)")
table = pd.DataFrame({name: spam_scores(y_test, predictions[name]) for name in names}).T.round(3)
print(table.to_string())
cell_table = pd.DataFrame(
    {name: dict(zip(["TP", "FP", "FN", "TN"], cells(y_test, predictions[name]))) for name in names}
).T
print("\nCells of the confusion matrix for every model (spam is positive):")
print(cell_table.to_string())
best_recall = table["Spam recall"].idxmax()
print("Best spam recall:", best_recall, "|", table.loc[best_recall, "Spam recall"])
print("Naive Bayes, spam F1 with counts:", table.loc[names[0], "Spam F1"], "| with TF IDF:", table.loc[names[1], "Spam F1"])
print("Naive Bayes, spam recall with counts:", table.loc[names[0], "Spam recall"], "| with TF IDF:", table.loc[names[1], "Spam recall"])

heading(5, "CONFUSION MATRICES OF MODELS 3 AND 4 (rows actual, columns predicted)")
for name in (names[2], names[3]):
    tp, fp, fn, tn = cells(y_test, predictions[name])
    print("\nModel " + name)
    print(matrix_table(y_test, predictions[name]))
    print("TP =", tp, "| FP =", fp, "| FN =", fn, "| TN =", tn)

heading(6, "METRICS BY HAND FOR MODEL 4")
tp, fp, fn, tn = cells(y_test, predictions[names[3]])
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
accuracy = (tp + tn) / (tp + fp + fn + tn)
print("TP =", tp, "| FP =", fp, "| FN =", fn, "| TN =", tn)
print("Precision = TP / (TP + FP) =", tp, "/", tp + fp, "=", round(precision, 4))
print("Recall    = TP / (TP + FN) =", tp, "/", tp + fn, "=", round(recall, 4))
print("F1        = 2 * P * R / (P + R) = 2 *", round(precision, 4), "*", round(recall, 4), "/", "(" + str(round(precision, 4)), "+", str(round(recall, 4)) + ") =", round(f1, 4))
print("Accuracy  = (TP + TN) / all =", tp + tn, "/", tp + fp + fn + tn, "=", round(accuracy, 4))
print("From sklearn:", {key: round(value, 4) for key, value in spam_scores(y_test, predictions[names[3]]).items()})
print("Matches sklearn:",
      round(precision, 4) == round(precision_score(y_test, predictions[names[3]], pos_label="spam"), 4)
      and round(recall, 4) == round(recall_score(y_test, predictions[names[3]], pos_label="spam"), 4)
      and round(f1, 4) == round(f1_score(y_test, predictions[names[3]], pos_label="spam"), 4))

heading(7, "CLASS IMBALANCE: MODEL 3 AGAINST MODEL 4")
tp3, fp3, fn3, tn3 = cells(y_test, predictions[names[2]])
tp4, fp4, fn4, tn4 = cells(y_test, predictions[names[3]])
print("Model 3: spam caught", tp3, "| missed", fn3, "| false alarms", fp3)
print("Model 4: spam caught", tp4, "| missed", fn4, "| false alarms", fp4)
print("Extra spam caught by balanced:", tp4 - tp3)
print("Extra false alarms caused by balanced:", fp4 - fp3)

heading(8, "WHAT MODEL 4 LEARNED")
model_4 = MODELS[names[3]]
feature_names = model_4.named_steps["vectorizer"].get_feature_names_out()
weights = model_4.named_steps["model"].coef_[0]
order = weights.argsort()
print("Vocabulary size:", len(feature_names))
print("Classes order in the model:", model_4.named_steps["model"].classes_.tolist(), "(a positive weight pushes toward the second class, spam)")
print("Top 10 spam words (largest positive weights):")
for index in order[-10:][::-1]:
    print("  ", feature_names[index].ljust(12), round(weights[index], 3))
print("Top 10 ham words (most negative weights):")
for index in order[:10]:
    print("  ", feature_names[index].ljust(12), round(weights[index], 3))

heading(9, "ERROR ANALYSIS FOR MODEL 4")
results = pd.DataFrame({"text": X_test, "true": y_test, "predicted": predictions[names[3]]})
missed_spam = results[(results["true"] == "spam") & (results["predicted"] == "ham")]
false_alarms = results[(results["true"] == "ham") & (results["predicted"] == "spam")]
print("Missed spam:", len(missed_spam), "| False alarms:", len(false_alarms))
print("\nFive missed spam messages:")
for text in missed_spam["text"].head(5):
    print("  -", text)
print("\nFive false alarms:")
for text in false_alarms["text"].head(5):
    print("  -", text)

heading(10, "NEW MESSAGES WITH MODEL 4")
for label, message in NEW_MESSAGES.items():
    predicted = model_4.predict([message])[0]
    spam_probability = model_4.predict_proba([message])[0][list(model_4.classes_).index("spam")]
    print(label.ljust(7), "|", predicted.ljust(4), "| spam probability:", round(spam_probability, 2), "|", message)
