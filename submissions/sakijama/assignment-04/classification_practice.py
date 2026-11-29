import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = "dataset/clean_sms_spam_practice.csv"
RANDOM_STATE = 7

# 1) Load the cleaned SMS dataset
df = pd.read_csv(DATA_PATH)

print("\n=== 1) LOAD THE CLEAN DATASET ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")

# 2) Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2,
    random_state=RANDOM_STATE, stratify=df["label"],
)

print("\n=== 2) STRATIFIED TRAIN/TEST SPLIT ===")
print("Training messages:", len(X_train), "| spam share:", round((y_train == "spam").mean() * 100, 2), "%")
print("Test messages:    ", len(X_test), "| spam share:", round((y_test == "spam").mean() * 100, 2), "%")

# 3) Train five pipelines on the SAME training split
models = {
    "1. Count + Naive Bayes": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("model", MultinomialNB()),
    ]),
    "2. TF-IDF + Naive Bayes": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", MultinomialNB()),
    ]),
    "3. TF-IDF + Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000)),
    ]),
    "4. TF-IDF + Balanced Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "5. TF-IDF + Stopwords + Balanced LR": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
}

predictions = {}
print("\n=== 3) FIVE PIPELINES AND CLASSIFICATION REPORTS ===")
for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    predictions[name] = pipeline.predict(X_test)
    print("\n", name)
    print("Steps:", [step_name for step_name, _ in pipeline.steps])
    print("Vocabulary size:", len(pipeline.named_steps["vectorizer"].vocabulary_))
    print(classification_report(y_test, predictions[name], labels=["ham", "spam"], digits=3, zero_division=0))

# 4) Comparison table: spam is the positive class
rows = []
for name, preds in predictions.items():
    rows.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, preds), 3),
        "Spam precision": round(precision_score(y_test, preds, pos_label="spam", zero_division=0), 3),
        "Spam recall": round(recall_score(y_test, preds, pos_label="spam", zero_division=0), 3),
        "Spam F1": round(f1_score(y_test, preds, pos_label="spam", zero_division=0), 3),
    })
comparison = pd.DataFrame(rows)

print("\n=== 4) MODEL COMPARISON ===")
print(comparison.to_string(index=False))
print("Best spam recall:", comparison.loc[comparison["Spam recall"].idxmax(), "Model"])
print("Naive Bayes F1 — Count:", comparison.iloc[0]["Spam F1"], "| TF-IDF:", comparison.iloc[1]["Spam F1"])
count_nb_matrix = confusion_matrix(y_test, predictions["1. Count + Naive Bayes"], labels=["spam", "ham"])
count_tp, count_fn, count_fp, count_tn = count_nb_matrix.ravel()
print("Model 1 caught spam:", count_tp, "| false alarms:", count_fp)

# 5) Confusion matrices for models 3 and 4
name_3 = "3. TF-IDF + Logistic Regression"
name_4 = "4. TF-IDF + Balanced Logistic Regression"
cm_3 = confusion_matrix(y_test, predictions[name_3], labels=["spam", "ham"])
cm_4 = confusion_matrix(y_test, predictions[name_4], labels=["spam", "ham"])
tp3, fn3, fp3, tn3 = cm_3.ravel()
tp4, fn4, fp4, tn4 = cm_4.ravel()

print("\n=== 5) CONFUSION MATRICES ===")
for name, matrix in [(name_3, cm_3), (name_4, cm_4)]:
    print("\n", name)
    print(pd.DataFrame(matrix, index=["Actual spam", "Actual ham"], columns=["Pred spam", "Pred ham"]))
    tp, fn, fp, tn = matrix.ravel()
    print("TP =", tp, "| FP =", fp, "| FN =", fn, "| TN =", tn)

# 6) Calculate model 4 metrics by hand from TP, FP and FN
precision = tp4 / (tp4 + fp4) if tp4 + fp4 else 0
recall = tp4 / (tp4 + fn4) if tp4 + fn4 else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

print("\n=== 6) METRICS BY HAND (MODEL 4) ===")
print("Precision =", tp4, "/ (", tp4, "+", fp4, ") =", round(precision, 6))
print("Recall    =", tp4, "/ (", tp4, "+", fn4, ") =", round(recall, 6))
print("F1        = 2 *", round(precision, 6), "*", round(recall, 6), "/ (P + R) =", round(f1, 6))
print("Matches sklearn:",
      round(precision_score(y_test, predictions[name_4], pos_label="spam"), 6),
      round(recall_score(y_test, predictions[name_4], pos_label="spam"), 6),
      round(f1_score(y_test, predictions[name_4], pos_label="spam"), 6))

# 7) Class imbalance: ordinary vs balanced Logistic Regression
print("\n=== 7) CLASS IMBALANCE COMPARISON ===")
print("Model 3 caught spam:", tp3, "| false alarms:", fp3)
print("Model 4 caught spam:", tp4, "| false alarms:", fp4)
print("Extra spam caught (model 4 - model 3):", tp4 - tp3)
print("Extra false alarms (model 4 - model 3):", fp4 - fp3)

# 8) Inspect the learned words of model 4
balanced_model = models[name_4]
feature_names = balanced_model.named_steps["vectorizer"].get_feature_names_out()
classifier = balanced_model.named_steps["model"]
assert classifier.classes_[1] == "spam"
weights = classifier.coef_[0]
order = weights.argsort()

print("\n=== 8) WHAT THE MODEL LEARNED ===")
print("Top 10 spam words (positive weights):", feature_names[order[-10:][::-1]].tolist())
print("Top 10 ham words (negative weights): ", feature_names[order[:10]].tolist())

# 9) Error analysis — read real mistakes
results = pd.DataFrame({
    "text": X_test.to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": predictions[name_4],
})
missed_spam = results[(results["actual"] == "spam") & (results["predicted"] == "ham")]
false_alarms = results[(results["actual"] == "ham") & (results["predicted"] == "spam")]

print("\n=== 9) ERROR ANALYSIS ===")
print("Missed spam:", len(missed_spam), "| False alarms:", len(false_alarms))
print("Up to 5 missed spam messages:")
for message in missed_spam["text"].head(5):
    print("  -", message)
print("Up to 5 false alarms:")
for message in false_alarms["text"].head(5):
    print("  -", message)

# 10) Predict five new messages
new_messages = [
    ("spam", "Congratulations! Claim your free shopping voucher now, call 07712345678."),
    ("spam", "URGENT: You won a cash reward. Reply WIN to receive your prize!"),
    ("ham", "Can you send me the homework notes before tomorrow's lesson?"),
    ("ham", "I will meet you near the library after class at four."),
    ("uncertain", "Your parcel is ready to collect; please confirm your address."),
]

print("\n=== 10) PREDICT FIVE NEW MESSAGES ===")
for expected, message in new_messages:
    label = balanced_model.predict([message])[0]
    spam_index = list(classifier.classes_).index("spam")
    spam_probability = balanced_model.predict_proba([message])[0][spam_index]
    print("Expected:", expected, "| Predicted:", label,
          "| Spam probability:", round(spam_probability, 3), "|", message)
    print("  Uncertain (probability from 0.4 to 0.6):", 0.4 <= spam_probability <= 0.6)
