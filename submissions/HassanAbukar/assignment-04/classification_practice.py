import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    f1_score, precision_score, recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 7

# 1) Load the clean dataset
df = pd.read_csv(DATA_PATH)

print("\n=== 1) EXPLORE DATASET ===")
print("Total rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Label counts:")
print(df["label"].value_counts())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 1), "%")


# 2) Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

print("\n=== 2) TRAIN/TEST SPLIT ===")
print("Training messages:", len(X_train))
print("Training spam share:", round((y_train == "spam").mean() * 100, 1), "%")

print("Test messages:", len(X_test))
print("Test spam share:", round((y_test == "spam").mean() * 100, 1), "%")

# 3) Model 1: CountVectorizer + MultinomialNB

model_1 = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])

model_1.fit(X_train, y_train)

predictions_1 = model_1.predict(X_test)

print("\n=== MODEL 1: COUNT VECTORIZER + NAIVE BAYES ===")
print(classification_report(y_test, predictions_1))


# 3) Model 2: TF-IDF + MultinomialNB

model_2 = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

model_2.fit(X_train, y_train)

predictions_2 = model_2.predict(X_test)

print("\n=== MODEL 2: TF-IDF + NAIVE BAYES ===")
print(classification_report(y_test, predictions_2))

# 3) Model 3: TF-IDF + Logistic Regression

model_3 = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model_3.fit(X_train, y_train)

predictions_3 = model_3.predict(X_test)

print("\n=== MODEL 3: TF-IDF + LOGISTIC REGRESSION ===")
print(classification_report(y_test, predictions_3))


# 3) Model 4: Balanced Logistic Regression

model_4 = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

model_4.fit(X_train, y_train)

predictions_4 = model_4.predict(X_test)

print("\n=== MODEL 4: BALANCED LOGISTIC REGRESSION ===")
print(classification_report(y_test, predictions_4))


# 3) Model 5: TF-IDF + Stop Words + Balanced Logistic Regression

model_5 = Pipeline([
    ("vectorizer", TfidfVectorizer(stop_words="english")),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

model_5.fit(X_train, y_train)

predictions_5 = model_5.predict(X_test)

print("\n=== MODEL 5: TF-IDF + STOP WORDS + BALANCED LR ===")
print(classification_report(y_test, predictions_5))

# 4) Compare all five models

models = [
    ("Model 1: Count + NB", predictions_1),
    ("Model 2: TF-IDF + NB", predictions_2),
    ("Model 3: TF-IDF + LR", predictions_3),
    ("Model 4: Balanced LR", predictions_4),
    ("Model 5: Stop Words + LR", predictions_5)
]

print("\n=== MODEL COMPARISON ===")

for name, predictions in models:
    print(
        name,
        "| Accuracy:", round(accuracy_score(y_test, predictions), 3),
        "| Precision:", round(precision_score(y_test, predictions, pos_label="spam"), 3),
        "| Recall:", round(recall_score(y_test, predictions, pos_label="spam"), 3),
        "| F1:", round(f1_score(y_test, predictions, pos_label="spam"), 3)
    )


# 5) Confusion Matrices for Model 3 and Model 4

print("\n=== MODEL 3 CONFUSION MATRIX ===")
print(pd.DataFrame(
    confusion_matrix(y_test, predictions_3, labels=["spam", "ham"]),
    index=["Actual: spam", "Actual: ham"],
    columns=["Pred: spam", "Pred: ham"]
))

print("\n=== MODEL 4 CONFUSION MATRIX ===")
print(pd.DataFrame(
    confusion_matrix(y_test, predictions_4, labels=["spam", "ham"]),
    index=["Actual: spam", "Actual: ham"],
    columns=["Pred: spam", "Pred: ham"]
))

# 6) Calculate metrics by hand using Model 4

TP = 119
FP = 11
FN = 9

precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1 = 2 * (precision * recall) / (precision + recall)

print("\n=== TASK 6: METRICS BY HAND ===")
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1-score:", round(f1, 3))

# 7) Compare Model 3 and Model 4

cm_3 = confusion_matrix(y_test, predictions_3, labels=["spam", "ham"])
cm_4 = confusion_matrix(y_test, predictions_4, labels=["spam", "ham"])

extra_spam_caught = cm_4[0][0] - cm_3[0][0]
extra_false_alarms = cm_4[1][0] - cm_3[1][0]

print("\n=== TASK 7: CLASS IMBALANCE ===")
print("Extra spam messages caught:", extra_spam_caught)
print("Extra false alarms:", extra_false_alarms)

# 8) What the model learned

feature_names = model_4.named_steps["vectorizer"].get_feature_names_out()
weights = model_4.named_steps["classifier"].coef_[0]

order = weights.argsort()

print("\n=== TASK 8: WHAT THE MODEL LEARNED ===")
print("Top 10 spam words:")
print(feature_names[order[-10:][::-1]])

print("\nTop 10 ham words:")
print(feature_names[order[:10]])



# 9) Error Analysis

results = pd.DataFrame({
    "text": X_test,
    "true": y_test,
    "predicted": predictions_4
})

missed_spam = results[
    (results["true"] == "spam") & (results["predicted"] == "ham")
]

false_alarms = results[
    (results["true"] == "ham") & (results["predicted"] == "spam")
]

print("\n=== TASK 9: ERROR ANALYSIS ===")

print("\nFive missed spam messages:")
for message in missed_spam["text"].head(5):
    print("-", message)

print("\nFive false alarms:")
for message in false_alarms["text"].head(5):
    print("-", message)


# 10) Test five new messages

new_messages = [
    "Congratulations! You have won a free prize. Claim now!",
    "URGENT! Call now to receive your cash reward.",
    "Are we meeting tomorrow morning?",
    "Hello, how are you doing today?",
    "Please send me the assignment when you finish."
]

print("\n=== TASK 10: NEW MESSAGES ===")

for message in new_messages:
    prediction = model_4.predict([message])[0]
    probability = model_4.predict_proba([message])[0][
        list(model_4.classes_).index("spam")
    ]

    print("Message:", message)
    print("Prediction:", prediction)
    print("Spam probability:", round(probability, 3))
    print()