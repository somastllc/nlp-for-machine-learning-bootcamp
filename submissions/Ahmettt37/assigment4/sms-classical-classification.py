
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (classification_report, accuracy_score, confusion_matrix)


# ==========================================
# STEP 1: LOAD CLEANED DATASET
# ==========================================

print("\n========== STEP 1: LOAD CLEANED DATASET ==========")

DATA_PATH = "submissions/Ahmettt37/assigment4/clean_sms_spam.csv"

df = pd.read_csv(DATA_PATH)

print("Cleaned dataset loaded.")
print("Rows:", len(df))
print("Columns:", list(df.columns))

print("\nLabel counts:")
print(df["label"].value_counts())


# ==========================================
# STEP 2: SPLIT DATASET
# ==========================================

print("\n========== STEP 2: TRAIN / TEST SPLIT ==========")

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7,
    stratify=y
)

train_spam_share = (y_train == "spam").mean() * 100
test_spam_share = (y_test == "spam").mean() * 100

print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))

print("Training spam share: {:.2f}%".format(train_spam_share))
print("Testing spam share: {:.2f}%".format(test_spam_share))


# ==========================================
# STEP 3: CREATE FIVE PIPELINES
# ==========================================

print("\n========== STEP 3: CREATE FIVE MODELS ==========")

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

    "Model 5 - TF-IDF + English Stop Words + Balanced Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])
}


# ==========================================
# STEP 4: TRAIN AND PRINT CLASSIFICATION REPORTS
# ==========================================

print("\n========== STEP 4: TRAIN AND EVALUATE MODELS ==========")

results = {}
predictions = {}

for model_name, model in models.items():

    print("\n------------------------------------------")
    print(model_name)
    print("------------------------------------------")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    predictions[model_name] = y_pred

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        zero_division=0
    ))

    report = classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        output_dict=True,
        zero_division=0
    )

    results[model_name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Spam Precision": report["spam"]["precision"],
        "Spam Recall": report["spam"]["recall"],
        "Spam F1": report["spam"]["f1-score"]
    }


# ==========================================
# STEP 5: COMPARISON TABLE
# ==========================================

print("\n========== STEP 5: MODEL COMPARISON ==========")

comparison = pd.DataFrame(results).T

print(comparison.round(4).to_string())

best_recall_model = comparison["Spam Recall"].idxmax()

print("\nBest spam recall:")
print(best_recall_model)

print("\nNaive Bayes comparison:")

count_recall = comparison.loc[
    "Model 1 - Count + Naive Bayes",
    "Spam Recall"
]

tfidf_recall = comparison.loc[
    "Model 2 - TF-IDF + Naive Bayes",
    "Spam Recall"
]

print("CountVectorizer spam recall:", round(count_recall, 4))
print("TfidfVectorizer spam recall:", round(tfidf_recall, 4))

if count_recall > tfidf_recall:
    print("CountVectorizer caught a higher share of spam.")
elif tfidf_recall > count_recall:
    print("TfidfVectorizer caught a higher share of spam.")
else:
    print("Both methods had the same spam recall.")


# ==========================================
# STEP 6: CONFUSION MATRICES
# ==========================================

print("\n========== STEP 6: CONFUSION MATRICES ==========")

model3_name = "Model 3 - TF-IDF + Logistic Regression"
model4_name = "Model 4 - TF-IDF + Balanced Logistic Regression"

model3_pred = predictions[model3_name]
model4_pred = predictions[model4_name]

cm3 = confusion_matrix(
    y_test,
    model3_pred,
    labels=["ham", "spam"]
)

cm4 = confusion_matrix(
    y_test,
    model4_pred,
    labels=["ham", "spam"]
)

print("\nModel 3 confusion matrix:")
print(cm3)

tn3, fp3, fn3, tp3 = cm3.ravel()

print("TN:", tn3)
print("FP:", fp3)
print("FN:", fn3)
print("TP:", tp3)


print("\nModel 4 confusion matrix:")
print(cm4)

tn4, fp4, fn4, tp4 = cm4.ravel()

print("TN:", tn4)
print("FP:", fp4)
print("FN:", fn4)
print("TP:", tp4)


# ==========================================
# STEP 7: CALCULATE METRICS BY HAND
# ==========================================

print("\n========== STEP 7: METRICS BY HAND ==========")

precision = tp4 / (tp4 + fp4) if (tp4 + fp4) > 0 else 0
recall = tp4 / (tp4 + fn4) if (tp4 + fn4) > 0 else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) > 0
    else 0
)

print("Precision = TP / (TP + FP)")
print("{} / ({} + {}) = {:.4f}".format(tp4, tp4, fp4, precision))

print("\nRecall = TP / (TP + FN)")
print("{} / ({} + {}) = {:.4f}".format(tp4, tp4, fn4, recall))

print("\nF1 = 2 * (Precision * Recall) / (Precision + Recall)")
print("2 * ({:.4f} * {:.4f}) / ({:.4f} + {:.4f}) = {:.4f}".format(
    precision, recall, precision, recall, f1
))

print("\nModel 4 classification report metrics:")
print("Precision:", round(
    comparison.loc[model4_name, "Spam Precision"], 4
))
print("Recall:", round(
    comparison.loc[model4_name, "Spam Recall"], 4
))
print("F1:", round(
    comparison.loc[model4_name, "Spam F1"], 4
))


# ==========================================
# STEP 8: CLASS IMBALANCE COMPARISON
# ==========================================

print("\n========== STEP 8: CLASS IMBALANCE ==========")

extra_spam_caught = tp4 - tp3
extra_false_alarms = fp4 - fp3

print("Model 3 true positives:", tp3)
print("Model 4 true positives:", tp4)
print("Extra spam messages caught by Model 4:", extra_spam_caught)

print("\nModel 3 false positives:", fp3)
print("Model 4 false positives:", fp4)
print("Extra false alarms caused by Model 4:", extra_false_alarms)


# ==========================================
# STEP 9: FEATURE WEIGHTS
# ==========================================

print("\n========== STEP 9: WHAT THE MODEL LEARNED ==========")

model4 = models[model4_name]

vectorizer = model4.named_steps["vectorizer"]
classifier = model4.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
weights = classifier.coef_[0]

# Positive weights are associated with classes_[1].
positive_class = classifier.classes_[1]

print("Positive coefficient class:", positive_class)

feature_weights = pd.DataFrame({
    "word": feature_names,
    "weight": weights
})

print("\n10 largest positive weights:")
print(
    feature_weights
    .sort_values(by="weight", ascending=False)
    .head(10)
    .to_string(index=False)
)

print("\n10 most negative weights:")
print(
    feature_weights
    .sort_values(by="weight", ascending=True)
    .head(10)
    .to_string(index=False)
)


# ==========================================
# STEP 10: ERROR ANALYSIS
# ==========================================

print("\n========== STEP 10: ERROR ANALYSIS ==========")

error_results = pd.DataFrame({
    "text": X_test,
    "actual": y_test,
    "predicted": model4_pred
})

# Missed spam: actual spam, predicted ham.
missed_spam = error_results[
    (error_results["actual"] == "spam") &
    (error_results["predicted"] == "ham")
]

# False alarms: actual ham, predicted spam.
false_alarms = error_results[
    (error_results["actual"] == "ham") &
    (error_results["predicted"] == "spam")
]

print("\n5 missed spam messages:")

if len(missed_spam) == 0:
    print("No missed spam messages.")
else:
    for i, message in enumerate(missed_spam["text"].head(5), start=1):
        print("\n{}. {}".format(i, message))

print("\n5 false alarms:")

if len(false_alarms) == 0:
    print("No false alarms.")
else:
    for i, message in enumerate(false_alarms["text"].head(5), start=1):
        print("\n{}. {}".format(i, message))


# ==========================================
# STEP 11: TEST FIVE NEW MESSAGES
# ==========================================

print("\n========== STEP 11: NEW MESSAGES ==========")

new_messages = [
    "Congratulations! You have won a free prize. Call now to claim.",
    "URGENT! You have been selected for a cash reward. Reply WIN.",
    "Hey, are we meeting at the library this afternoon?",
    "I am on my way home. See you soon.",
    "You have been selected for a special offer. Click here to claim."
]

spam_class_index = list(classifier.classes_).index("spam")

for i, message in enumerate(new_messages, start=1):

    prediction = model4.predict([message])[0]

    probabilities = model4.predict_proba([message])[0]
    spam_probability = probabilities[spam_class_index] * 100

    print("\nMessage {}: {}".format(i, message))
    print("Prediction:", prediction)
    print("Spam probability: {:.2f}%".format(spam_probability))


print("\n========== ALL TASKS COMPLETED ==========")
