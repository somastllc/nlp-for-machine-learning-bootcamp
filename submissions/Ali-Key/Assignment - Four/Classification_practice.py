# Assignment 4: SMS Spam Classification (Practice)
# Model training and evaluation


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

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 7

# --------------------------------
# 1) Load the clean dataset
# data_processing_practice.py already removed missing text, fixed the labels,
# normalized the text and removed duplicates.
# One row = one SMS message with a label: ham (normal) or spam.
# --------------------------------
df = pd.read_csv(DATA_PATH)

print("\n=== 1) LOAD THE CLEAN DATASET ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum(), "| Duplicate text:", df["text"].duplicated().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")
print("Example ham: ", df[df["label"] == "ham"]["text"].iloc[0])
print("Example spam:", df[df["label"] == "spam"]["text"].iloc[0])

# --------------------------------
# 2) Stratified train/test split
# 80% training, 20% test. stratify keeps the same spam share in both parts,
# so the small spam class is also well represented in the test set.
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
)

print("\n=== 2) STRATIFIED TRAIN/TEST SPLIT ===")
print("Training messages:", len(X_train), "| spam share:", round((y_train == "spam").mean() * 100, 2), "%")
print("Test messages:    ", len(X_test), "| spam share:", round((y_test == "spam").mean() * 100, 2), "%")
print("Training labels:", y_train.value_counts().to_dict())
print("Test labels:    ", y_test.value_counts().to_dict())

# --------------------------------
# 3) Five pipelines
# A Pipeline chains the vectorizer and the classifier. fit() learns the
# vocabulary from the training text only, then trains the model.
# predict() reuses the same vocabulary on new text.
# --------------------------------
models = {
    "Count + NB": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB()),
    ]),
    "TF-IDF + NB": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", MultinomialNB()),
    ]),
    "TF-IDF + LR": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]),
    "Balanced LR": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "Balanced LR + Stop Words": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
}

predictions = {}

print("\n=== 3) FIVE PIPELINES: CLASSIFICATION REPORTS ===")
for number, (name, model) in enumerate(models.items(), start=1):
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)
    print(f"\n--- Model {number}: {name} ---")
    print(classification_report(y_test, predictions[name]))

# --------------------------------
# 4) Comparison table
# Positive class = spam, the class we want to catch.
# Precision: of messages flagged as spam, how many were spam?
# Recall: of all real spam, how many did we catch?
# --------------------------------
comparison = pd.DataFrame({
    "Model": list(models.keys()),
    "Accuracy": [accuracy_score(y_test, p) for p in predictions.values()],
    "Spam Precision": [precision_score(y_test, p, pos_label="spam") for p in predictions.values()],
    "Spam Recall": [recall_score(y_test, p, pos_label="spam") for p in predictions.values()],
    "Spam F1": [f1_score(y_test, p, pos_label="spam") for p in predictions.values()],
})

print("\n=== 4) COMPARISON OF ALL FIVE MODELS ===")
print(comparison.round(4).to_string(index=False))

best_recall = comparison.loc[comparison["Spam Recall"].idxmax()]
count_recall = comparison.loc[0, "Spam Recall"]
tfidf_recall = comparison.loc[1, "Spam Recall"]

print("\nBest spam recall:", best_recall["Model"], "->", round(best_recall["Spam Recall"], 4))
print("Naive Bayes spam recall: Count =", round(count_recall, 4), "| TF-IDF =", round(tfidf_recall, 4))
print("Better with Naive Bayes:", "Count" if count_recall > tfidf_recall else "TF-IDF")

# --------------------------------
# 5) Confusion matrices for models 3 and 4
# Rows = actual, columns = predicted. Label order is ham, then spam.
# ravel() returns the four numbers in this order: TN, FP, FN, TP.
# --------------------------------
labels = ["ham", "spam"]
cm_3 = confusion_matrix(y_test, predictions["TF-IDF + LR"], labels=labels)
cm_4 = confusion_matrix(y_test, predictions["Balanced LR"], labels=labels)

print("\n=== 5) CONFUSION MATRICES ===")
for title, cm in [("Model 3: TF-IDF + LR", cm_3), ("Model 4: Balanced LR", cm_4)]:
    tn, fp, fn, tp = cm.ravel()
    print(f"\n{title}")
    print(pd.DataFrame(cm, index=["Actual: ham", "Actual: spam"], columns=["Pred: ham", "Pred: spam"]))
    print(f"TP = {tp} | FP = {fp} | FN = {fn} | TN = {tn}")

# --------------------------------
# 6) Metrics by hand (model 4)
# Calculate the numbers from the confusion matrix and compare with the report.
# --------------------------------
tn, fp, fn, tp = cm_4.ravel()
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

print("\n=== 6) METRICS BY HAND (MODEL 4) ===")
print(f"Precision = TP / (TP + FP) = {tp} / ({tp} + {fp}) = {precision:.4f}")
print(f"Recall    = TP / (TP + FN) = {tp} / ({tp} + {fn}) = {recall:.4f}")
print(f"F1        = 2 * P * R / (P + R) = {f1:.4f}")
print("Matches sklearn precision:", round(precision, 4) == round(precision_score(y_test, predictions["Balanced LR"], pos_label="spam"), 4))
print("Matches sklearn recall:   ", round(recall, 4) == round(recall_score(y_test, predictions["Balanced LR"], pos_label="spam"), 4))
print("Matches sklearn F1:       ", round(f1, 4) == round(f1_score(y_test, predictions["Balanced LR"], pos_label="spam"), 4))

# --------------------------------
# 7) Class imbalance: model 3 vs model 4
# class_weight="balanced" gives more weight to errors on the minority class (spam).
# --------------------------------
_, fp_3, fn_3, tp_3 = cm_3.ravel()
_, fp_4, fn_4, tp_4 = cm_4.ravel()

print("\n=== 7) CLASS IMBALANCE: MODEL 3 vs MODEL 4 ===")
print("Spam caught (TP):  ", tp_3, "->", tp_4, "| extra caught:", tp_4 - tp_3)
print("Spam missed (FN):  ", fn_3, "->", fn_4)
print("False alarms (FP): ", fp_3, "->", fp_4, "| extra false alarms:", fp_4 - fp_3)

# --------------------------------
# 8) What the model learned (model 4)
# Logistic Regression gives every word a weight. The largest positive weights
# push a message toward spam; the most negative weights push it toward ham.
# --------------------------------
model_4 = models["Balanced LR"]
feature_names = model_4.named_steps["vectorizer"].get_feature_names_out()
weights = model_4.named_steps["classifier"].coef_[0]
order = weights.argsort()

print("\n=== 8) WHAT THE MODEL LEARNED (MODEL 4) ===")
print("Top 10 spam words:")
for index in order[-10:][::-1]:
    print(f"  {feature_names[index]}: {weights[index]:.4f}")
print("Top 10 ham words:")
for index in order[:10]:
    print(f"  {feature_names[index]}: {weights[index]:.4f}")

# --------------------------------
# 9) Error analysis (model 4)
# Read real messages the model got wrong and ask why.
# --------------------------------
results = pd.DataFrame({"text": X_test, "true": y_test, "predicted": predictions["Balanced LR"]})
missed_spam = results[(results["true"] == "spam") & (results["predicted"] == "ham")]
false_alarms = results[(results["true"] == "ham") & (results["predicted"] == "spam")]

print("\n=== 9) ERROR ANALYSIS (MODEL 4) ===")
print("Missed spam:", len(missed_spam), "| False alarms:", len(false_alarms))
print("\n5 missed spam messages:")
for text in missed_spam["text"].head(5):
    print("  -", text)
print("\n5 false alarms:")
for text in false_alarms["text"].head(5):
    print("  -", text)

# --------------------------------
# 10) New messages written by me (model 4)
# Five messages that are not in the dataset. The spam probability shows how
# sure the model is. It is not a guarantee.
# --------------------------------
new_messages = [
    ("spam", "WINNER! You have been selected for a free $500 gift card. Reply YES to claim now"),
    ("spam", "Your account is locked. Verify now at www.secure-bank-login.com to avoid closure"),
    ("ham", "Hey, I will be home late tonight. Can you start dinner without me?"),
    ("ham", "Thanks for helping me with the project today. See you in class tomorrow"),
    ("ham", "Please call me when you get this, I missed your call earlier"),
]

print("\n=== 10) NEW MESSAGES (MODEL 4) ===")
spam_column = list(model_4.classes_).index("spam")
for actual, message in new_messages:
    predicted = model_4.predict([message])[0]
    spam_probability = model_4.predict_proba([message])[0][spam_column]
    status = "OK" if predicted == actual else "WRONG"
    print(f"\nMessage: {message}")
    print(f"Actual: {actual} | Predicted: {predicted} | Spam probability: {spam_probability:.4f} | {status}")