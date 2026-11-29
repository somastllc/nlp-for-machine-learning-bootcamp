from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILE = SCRIPT_DIR / "dataset" / "clean_sms_spam_practice.csv"
if not DATA_FILE.exists():
    raise FileNotFoundError("Run data_processing_practice.py first.")

df = pd.read_csv(DATA_FILE)
X = df["text"].astype(str)
y = df["label"].astype(str).str.lower()

if set(y.unique()) != {"ham", "spam"}:
    raise ValueError(f"Expected ham and spam labels; found {sorted(y.unique())}")

print("===== CLASSIFICATION =====")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7, stratify=y
)

print("Total:", len(df))
print("Train:", len(X_train), "Test:", len(X_test))
print(f"Train spam share: {(y_train == 'spam').mean() * 100:.2f}%")
print(f"Test spam share: {(y_test == 'spam').mean() * 100:.2f}%")

models = {
    "Model 1 - Count + Naive Bayes": Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB()),
    ]),
    "Model 2 - TF-IDF + Naive Bayes": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", MultinomialNB()),
    ]),
    "Model 3 - TF-IDF + Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]),
    "Model 4 - Balanced Logistic Regression": Pipeline([
        ("vectorizer", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "Model 5 - Balanced LR + Stop Words": Pipeline([
        ("vectorizer", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
}

results, predictions = {}, {}
for name, model in models.items():
    print("\n" + "=" * 60 + "\n" + name)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    predictions[name] = pred
    print(classification_report(
        y_test, pred, labels=["ham", "spam"], zero_division=0
    ))
    report = classification_report(
        y_test, pred, labels=["ham", "spam"],
        output_dict=True, zero_division=0
    )
    results[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Spam Precision": report["spam"]["precision"],
        "Spam Recall": report["spam"]["recall"],
        "Spam F1": report["spam"]["f1-score"],
    }

comparison = pd.DataFrame(results).T
print("\nMODEL COMPARISON\n", comparison.round(4).to_string())
print("Best spam recall:", comparison["Spam Recall"].idxmax())

for name in [
    "Model 3 - TF-IDF + Logistic Regression",
    "Model 4 - Balanced Logistic Regression",
]:
    cm = confusion_matrix(y_test, predictions[name], labels=["ham", "spam"])
    tn, fp, fn, tp = cm.ravel()
    print(f"\n{name}\n{cm}\nTN={tn}, FP={fp}, FN={fn}, TP={tp}")

cm4 = confusion_matrix(
    y_test,
    predictions["Model 4 - Balanced Logistic Regression"],
    labels=["ham", "spam"],
)
tn, fp, fn, tp = cm4.ravel()
precision = tp / (tp + fp) if tp + fp else 0.0
recall = tp / (tp + fn) if tp + fn else 0.0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
print(f"\nModel 4 precision={precision:.4f}")
print(f"Model 4 recall={recall:.4f}")
print(f"Model 4 F1={f1:.4f}")

cm3 = confusion_matrix(
    y_test,
    predictions["Model 3 - TF-IDF + Logistic Regression"],
    labels=["ham", "spam"],
)
tn3, fp3, fn3, tp3 = cm3.ravel()
print("\nModel 4 minus Model 3:")
print("Change in TP:", tp - tp3)
print("Change in FP:", fp - fp3)

model4 = models["Model 4 - Balanced Logistic Regression"]
vectorizer = model4.named_steps["vectorizer"]
classifier = model4.named_steps["classifier"]
features = vectorizer.get_feature_names_out()
weights = classifier.coef_[0]
order = np.argsort(weights)

print(f"\nFeatures most associated with {classifier.classes_[1]}:")
for i in order[-10:][::-1]:
    print(features[i], round(float(weights[i]), 4))

print("\nFeatures most associated with the other class:")
for i in order[:10]:
    print(features[i], round(float(weights[i]), 4))

errors = pd.DataFrame({
    "text": X_test.to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": predictions["Model 4 - Balanced Logistic Regression"],
})
print("\nMissed spam examples:")
for msg in errors.loc[
    (errors.actual == "spam") & (errors.predicted == "ham"), "text"
].head(5):
    print("-", msg)

print("\nFalse alarm examples:")
for msg in errors.loc[
    (errors.actual == "ham") & (errors.predicted == "spam"), "text"
].head(5):
    print("-", msg)

new_messages = [
    "Congratulations! You have won a free prize. Claim now!",
    "URGENT! You have received a cash reward. Call now!",
    "Hello, how are you doing today?",
    "I will meet you at school tomorrow.",
    "Thank you for your help. See you soon.",
]
preds = model4.predict(new_messages)
probs = model4.predict_proba(new_messages)
spam_idx = list(classifier.classes_).index("spam")

print("\nNew message predictions:")
for message, label, probability in zip(new_messages, preds, probs[:, spam_idx]):
    print(f"\nMessage: {message}\nPrediction: {label}\nSpam probability: {probability:.4f}")

print("\nCLASSIFICATION COMPLETED")
