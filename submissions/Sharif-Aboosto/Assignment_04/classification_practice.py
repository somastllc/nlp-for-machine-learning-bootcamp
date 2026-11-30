# Assignment 4 - Part B: train and test spam classifiers
# Run: python classification_practice.py >> output.txt

import sys
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Some SMS messages have special characters (like £).
# This line stops Windows from crashing when we save the output to a file.
sys.stdout.reconfigure(encoding="utf-8")


# ============================================================
print("\n===== TASK 2: LOAD AND SPLIT =====")
# ============================================================

df = pd.read_csv("dataset/clean_sms_spam_practice.csv")
print("Rows:", len(df))

X = df["text"]    # the messages
y = df["label"]   # the answers: "ham" or "spam"

# 80% train, 20% test. stratify=y keeps the same spam share in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7, stratify=y
)

print("Train size:", len(y_train), "| spam share:", round((y_train == "spam").mean() * 100, 2), "%")
print("Test size: ", len(y_test), "| spam share:", round((y_test == "spam").mean() * 100, 2), "%")


# ============================================================
print("\n===== TASK 3: FIVE PIPELINES =====")
# ============================================================
# A pipeline = (1) turn text into numbers, then (2) a classifier.

model1 = Pipeline([("vec", CountVectorizer()), ("clf", MultinomialNB())])
model2 = Pipeline([("vec", TfidfVectorizer()), ("clf", MultinomialNB())])
model3 = Pipeline([("vec", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=1000))])
model4 = Pipeline([("vec", TfidfVectorizer()),
                   ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
model5 = Pipeline([("vec", TfidfVectorizer(stop_words="english")),
                   ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])

models = {
    "1) Count + NB": model1,
    "2) TF-IDF + NB": model2,
    "3) TF-IDF + LR": model3,
    "4) TF-IDF + LR balanced": model4,
    "5) TF-IDF(stop) + LR balanced": model5,
}

predictions = {}   # we save each model's test predictions here

for name in models:
    model = models[name]
    model.fit(X_train, y_train)        # learn from the training data
    y_pred = model.predict(X_test)     # predict the test data
    predictions[name] = y_pred

    print("\n---", name, "---")
    print(classification_report(y_test, y_pred, digits=4))


# ============================================================
print("\n===== TASK 4: COMPARISON TABLE (spam = positive class) =====")
# ============================================================

rows = []
for name in predictions:
    y_pred = predictions[name]
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "spam_precision": precision_score(y_test, y_pred, pos_label="spam"),
        "spam_recall": recall_score(y_test, y_pred, pos_label="spam"),
        "spam_f1": f1_score(y_test, y_pred, pos_label="spam"),
    })

table = pd.DataFrame(rows)
print(table.round(4).to_string(index=False))

best_row = table.loc[table["spam_recall"].idxmax()]
print("\nBest spam recall:", best_row["model"], "=", round(best_row["spam_recall"], 4))


# ============================================================
print("\n===== TASK 5: CONFUSION MATRICES =====")
# ============================================================
# Layout (labels in the order ham, spam):
#                 predicted ham   predicted spam
#   true ham          TN               FP
#   true spam         FN               TP
# Model 1 is also shown because we use it in the final model choice.

for name in ["3) TF-IDF + LR", "4) TF-IDF + LR balanced", "1) Count + NB"]:
    cm = confusion_matrix(y_test, predictions[name], labels=["ham", "spam"])
    TN = cm[0][0]
    FP = cm[0][1]
    FN = cm[1][0]
    TP = cm[1][1]
    print("\n---", name, "---")
    print(cm)
    print("TP =", TP, "| FP =", FP, "| FN =", FN, "| TN =", TN)


# ============================================================
print("\n===== TASK 6: METRICS BY HAND (model 4) =====")
# ============================================================

cm = confusion_matrix(y_test, predictions["4) TF-IDF + LR balanced"], labels=["ham", "spam"])
TN = cm[0][0]
FP = cm[0][1]
FN = cm[1][0]
TP = cm[1][1]

precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1 = 2 * precision * recall / (precision + recall)

print("Precision = TP / (TP + FP) =", TP, "/", TP + FP, "=", round(precision, 4))
print("Recall    = TP / (TP + FN) =", TP, "/", TP + FN, "=", round(recall, 4))
print("F1        = 2 * P * R / (P + R) =", round(f1, 4))
print("These match the spam row of model 4's classification report above.")


# ============================================================
print("\n===== TASK 7: MODEL 3 vs MODEL 4 =====")
# ============================================================

cm3 = confusion_matrix(y_test, predictions["3) TF-IDF + LR"], labels=["ham", "spam"])
cm4 = confusion_matrix(y_test, predictions["4) TF-IDF + LR balanced"], labels=["ham", "spam"])

print("Spam caught (TP):  model 3 =", cm3[1][1], "| model 4 =", cm4[1][1])
print("False alarms (FP): model 3 =", cm3[0][1], "| model 4 =", cm4[0][1])
print("Extra spam caught by model 4:", cm4[1][1] - cm3[1][1])
print("Extra false alarms by model 4:", cm4[0][1] - cm3[0][1])


# ============================================================
print("\n===== TASK 8: TOP WORDS IN MODEL 4 =====")
# ============================================================
# Positive weight = word pushes toward spam. Negative weight = toward ham.

words = model4.named_steps["vec"].get_feature_names_out()
weights = model4.named_steps["clf"].coef_[0]

word_table = pd.DataFrame({"word": words, "weight": weights})
word_table = word_table.sort_values("weight")

print("10 most spam-like words:")
print(word_table.tail(10).iloc[::-1].round(4).to_string(index=False))
print("\n10 most ham-like words:")
print(word_table.head(10).round(4).to_string(index=False))


# ============================================================
print("\n===== TASK 9: ERROR ANALYSIS (model 4) =====")
# ============================================================

results = pd.DataFrame({
    "text": X_test,
    "true": y_test,
    "pred": predictions["4) TF-IDF + LR balanced"],
    "p_spam": model4.predict_proba(X_test)[:, 1],   # column 1 = probability of spam
})

missed_spam = results[(results["true"] == "spam") & (results["pred"] == "ham")]
false_alarms = results[(results["true"] == "ham") & (results["pred"] == "spam")]

print("Total missed spam:", len(missed_spam), "| Total false alarms:", len(false_alarms))

print("\n5 missed spam (true spam, predicted ham):")
for i in range(5):
    row = missed_spam.iloc[i]
    print("  p_spam =", round(row["p_spam"], 3), "|", row["text"])

print("\n5 false alarms (true ham, predicted spam):")
for i in range(5):
    row = false_alarms.iloc[i]
    print("  p_spam =", round(row["p_spam"], 3), "|", row["text"])


# ============================================================
print("\n===== TASK 10: NEW MESSAGES (model 4) =====")
# ============================================================

new_messages = [
    "Congratulations! You have won a GBP 500 shopping voucher. Text CLAIM to 80088 now to collect your prize.",  # spam
    "URGENT: your mobile account will be suspended today. Call 0800 123 456 to verify your details.",            # spam
    "Hey, are we still meeting at the library at 4? I will bring the notes.",                                   # ham
    "Mum says dinner is ready, come home soon and don't forget the bread.",                                     # ham
    "Free tonight? We could watch the match at my place, call me when you finish work.",                        # ham
]
expected = ["spam", "spam", "ham", "ham", "ham"]

new_pred = model4.predict(new_messages)
new_prob = model4.predict_proba(new_messages)[:, 1]

for i in range(len(new_messages)):
    print("expected =", expected[i], "| predicted =", new_pred[i],
          "| p_spam =", round(new_prob[i], 3), "|", new_messages[i])


# ============================================================
print("\n===== EXTRA: 5-FOLD CROSS-VALIDATION ON THE TRAINING DATA =====")
# ============================================================
# We choose the final model WITHOUT looking at the test set.
# cross_val_predict splits the training data into 5 parts and predicts each
# part with a model trained on the other 4 parts.

rows = []
for name in models:
    y_cv = cross_val_predict(models[name], X_train, y_train, cv=5)
    cm = confusion_matrix(y_train, y_cv, labels=["ham", "spam"])
    rows.append({
        "model": name,
        "spam_precision": precision_score(y_train, y_cv, pos_label="spam"),
        "spam_recall": recall_score(y_train, y_cv, pos_label="spam"),
        "spam_f1": f1_score(y_train, y_cv, pos_label="spam"),
        "FP": cm[0][1],
        "FN": cm[1][0],
    })
print(pd.DataFrame(rows).round(4).to_string(index=False))


# ============================================================
print("\n===== EXTRA: DECISION THRESHOLD FOR MODEL 4 (cross-validation) =====")
# ============================================================
# Normally a message is spam if p_spam >= 0.5. A higher threshold = fewer false alarms.

p_spam_cv = cross_val_predict(model4, X_train, y_train, cv=5, method="predict_proba")[:, 1]
is_spam = (y_train == "spam").values

for threshold in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]:
    pred_spam = p_spam_cv >= threshold
    TP = (pred_spam & is_spam).sum()
    FP = (pred_spam & ~is_spam).sum()
    FN = (~pred_spam & is_spam).sum()
    precision = TP / (TP + FP)
    recall = TP / (TP + FN)
    f1 = 2 * precision * recall / (precision + recall)
    print("threshold =", threshold, "| precision =", round(precision, 4),
          "| recall =", round(recall, 4), "| f1 =", round(f1, 4),
          "| FP =", FP, "| FN =", FN)
