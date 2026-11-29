"""Train and evaluate five SMS classifiers on one stratified holdout split."""

import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


DATA_FILE = Path(__file__).resolve().parent / "dataset" / "clean_sms_spam_practice.csv"
LABEL_ORDER = ["ham", "spam"]
NEW_MESSAGES = [
    "Congratulations you won a cash prize! Reply CLAIM to collect it now.",
    "URGENT: your account is suspended, verify your details at this link.",
    "Hi, are we still meeting for lunch at one today?",
    "Your appointment is confirmed for tomorrow at 10 AM.",
    "Can you call me when you arrive? Thanks.",
]


def heading(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Clean dataset not found: {DATA_FILE}. Run data_processing_practice.py first."
    )
with DATA_FILE.open("r", encoding="utf-8-sig", newline="") as source:
    rows = list(csv.DictReader(source))
texts = [row["text"] for row in rows]
labels = np.asarray([row["label"] for row in rows])
if set(labels) != set(LABEL_ORDER):
    raise ValueError(f"Expected both labels {LABEL_ORDER}; received {sorted(set(labels))}.")


heading("1. STRATIFIED TRAIN/TEST SPLIT")
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=7, stratify=labels
)
for split_name, split_labels in [("Training", y_train), ("Test", y_test)]:
    spam_share = float(np.mean(split_labels == "spam"))
    print(f"{split_name} rows: {len(split_labels)}")
    print(f"{split_name} spam count: {int(np.sum(split_labels == 'spam'))}")
    print(f"{split_name} spam share: {spam_share:.4%}")


heading("2. TRAIN FIVE PIPELINES AND PRINT CLASSIFICATION REPORTS")
models = {
    "Count + MultinomialNB": Pipeline([
        ("vectorizer", CountVectorizer()), ("classifier", MultinomialNB())
    ]),
    "TF-IDF + MultinomialNB": Pipeline([
        ("vectorizer", TfidfVectorizer()), ("classifier", MultinomialNB())
    ]),
    "TF-IDF + LogisticRegression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]),
    "TF-IDF + LogisticRegression (balanced)": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "TF-IDF English stopwords + LogisticRegression (balanced)": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
}
predictions = {}
for name, model in models.items():
    print(f"\n--- {name} ---")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    predictions[name] = pred
    print(classification_report(y_test, pred, labels=LABEL_ORDER, zero_division=0))


heading("3. COMPARISON TABLE: ACCURACY AND SPAM METRICS")
metrics = {}
print(f"{'Model':58} {'Accuracy':>9} {'Precision':>10} {'Recall':>9} {'F1':>9}")
for name, pred in predictions.items():
    report = classification_report(
        y_test, pred, labels=LABEL_ORDER, output_dict=True, zero_division=0
    )
    metrics[name] = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": report["spam"]["precision"],
        "recall": report["spam"]["recall"],
        "f1": report["spam"]["f1-score"],
    }
    values = metrics[name]
    print(f"{name:58} {values['accuracy']:9.4f} {values['precision']:10.4f} {values['recall']:9.4f} {values['f1']:9.4f}")
best_recall = max(metrics, key=lambda name: metrics[name]["recall"])
print("Best spam recall:", best_recall, f"({metrics[best_recall]['recall']:.4f})")
print("Naive Bayes count vs TF-IDF spam F1:",
      f"{metrics['Count + MultinomialNB']['f1']:.4f} vs {metrics['TF-IDF + MultinomialNB']['f1']:.4f}")


heading("4. CONFUSION MATRICES: LOGISTIC REGRESSION MODELS")
plain_name = "TF-IDF + LogisticRegression"
balanced_name = "TF-IDF + LogisticRegression (balanced)"
for name in [plain_name, balanced_name]:
    matrix = confusion_matrix(y_test, predictions[name], labels=LABEL_ORDER)
    tn, fp, fn, tp = matrix.ravel()
    print(f"\n{name} (rows=true [ham, spam], columns=predicted [ham, spam]):")
    print(matrix)
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")


heading("5. HAND CALCULATION FROM BALANCED MODEL CONFUSION MATRIX")
balanced_cm = confusion_matrix(y_test, predictions[balanced_name], labels=LABEL_ORDER)
tn, fp, fn, tp = balanced_cm.ravel()
precision = tp / (tp + fp) if tp + fp else 0.0
recall = tp / (tp + fn) if tp + fn else 0.0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
print(f"Precision = TP/(TP+FP) = {tp}/({tp}+{fp}) = {precision:.6f}")
print(f"Recall = TP/(TP+FN) = {tp}/({tp}+{fn}) = {recall:.6f}")
print(f"F1 = 2*precision*recall/(precision+recall) = {f1:.6f}")
print("Classification report values should match up to rounding.")


heading("6. EFFECT OF BALANCED CLASS WEIGHTS")
plain_cm = confusion_matrix(y_test, predictions[plain_name], labels=LABEL_ORDER)
_, plain_fp, plain_fn, plain_tp = plain_cm.ravel()
_, balanced_fp, balanced_fn, balanced_tp = balanced_cm.ravel()
print("Additional spam messages caught (TP increase):", balanced_tp - plain_tp)
print("Additional false alarms (FP increase):", balanced_fp - plain_fp)
print("Change in missed spam (FN, positive means more missed):", balanced_fn - plain_fn)


heading("7. MOST POSITIVE AND NEGATIVE LOGISTIC REGRESSION WORD WEIGHTS")
balanced_model = models[balanced_name]
vectorizer = balanced_model.named_steps["vectorizer"]
classifier = balanced_model.named_steps["classifier"]
features = vectorizer.get_feature_names_out()
# Binary LogisticRegression stores one coefficient row for classes_[1].
weights = classifier.coef_[0]
order = np.argsort(weights)
print("Most negative weights (push toward ham):")
for index in order[:10]:
    print(f"  {features[index]}: {weights[index]:.6f}")
print("Largest positive weights (push toward spam):")
for index in order[-10:][::-1]:
    print(f"  {features[index]}: {weights[index]:.6f}")


heading("8. ERROR ANALYSIS: MISSED SPAM AND FALSE ALARMS")
test_rows = list(zip(X_test, y_test, predictions[balanced_name]))
missed_spam = [(text, actual) for text, actual, pred in test_rows if actual == "spam" and pred == "ham"]
false_alarms = [(text, actual) for text, actual, pred in test_rows if actual == "ham" and pred == "spam"]
print("Missed spam messages (actual spam predicted ham):")
for text, _ in missed_spam[:5]:
    print(" -", text)
print("False alarms (actual ham predicted spam):")
for text, _ in false_alarms[:5]:
    print(" -", text)
print(f"Missed spam available: {len(missed_spam)}; false alarms available: {len(false_alarms)}")


heading("9. PREDICTIONS FOR FIVE NEW EXAMPLE MESSAGES")
probabilities = balanced_model.predict_proba(NEW_MESSAGES)
spam_index = list(balanced_model.named_steps["classifier"].classes_).index("spam")
new_predictions = balanced_model.predict(NEW_MESSAGES)
for message, prediction, probability_row in zip(NEW_MESSAGES, new_predictions, probabilities):
    spam_probability = probability_row[spam_index]
    print(f"Prediction={prediction}; spam probability={spam_probability:.6f}; message={message}")
