import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 2. Load and split
print("=" * 60)
print("2. Load the clean data and split it")
print("=" * 60)

df = pd.read_csv("dataset/clean_sms_spam_practice.csv")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=7, stratify=df["label"]
)

print("Train size:", len(X_train))
print(f"Train spam share: {(y_train == 'spam').mean() * 100:.2f}%")
print("Test size:", len(X_test))
print(f"Test spam share: {(y_test == 'spam').mean() * 100:.2f}%")

# 3. Five pipelines
print()
print("=" * 60)
print("3. Train five pipelines")
print("=" * 60)

models = {
    "Model 1: Count + NB": Pipeline([
        ("vec", CountVectorizer()),
        ("clf", MultinomialNB()),
    ]),
    "Model 2: TF-IDF + NB": Pipeline([
        ("vec", TfidfVectorizer()),
        ("clf", MultinomialNB()),
    ]),
    "Model 3: TF-IDF + LR": Pipeline([
        ("vec", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000)),
    ]),
    "Model 4: TF-IDF + LR balanced": Pipeline([
        ("vec", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "Model 5: TF-IDF stop words + LR balanced": Pipeline([
        ("vec", TfidfVectorizer(stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
}

predictions = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)
    print(f"\n{name}")
    print(classification_report(y_test, predictions[name]))

# 4. Comparison table
print("=" * 60)
print("4. Model comparison")
print("=" * 60)

rows = []
for name, pred in predictions.items():
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "spam_precision": precision_score(y_test, pred, pos_label="spam"),
        "spam_recall": recall_score(y_test, pred, pos_label="spam"),
        "spam_f1": f1_score(y_test, pred, pos_label="spam"),
    })

comparison = pd.DataFrame(rows).round(4)
print(comparison.to_string(index=False))

best = comparison.loc[comparison["spam_recall"].idxmax(), "model"]
print("\nBest spam recall:", best)

nb_count = comparison.loc[0, "spam_f1"]
nb_tfidf = comparison.loc[1, "spam_f1"]
print("Naive Bayes spam F1 with counts:", nb_count)
print("Naive Bayes spam F1 with TF-IDF:", nb_tfidf)

# 5. Confusion matrices
print()
print("=" * 60)
print("5. Confusion matrices (rows = actual, columns = predicted)")
print("=" * 60)

pred3 = predictions["Model 3: TF-IDF + LR"]
pred4 = predictions["Model 4: TF-IDF + LR balanced"]

cm3 = confusion_matrix(y_test, pred3, labels=["ham", "spam"])
cm4 = confusion_matrix(y_test, pred4, labels=["ham", "spam"])

tn3, fp3, fn3, tp3 = cm3.ravel()
tn4, fp4, fn4, tp4 = cm4.ravel()

print("\nModel 3 (labels: ham, spam)")
print(cm3)
print("TP:", tp3, "FP:", fp3, "FN:", fn3, "TN:", tn3)

print("\nModel 4 (labels: ham, spam)")
print(cm4)
print("TP:", tp4, "FP:", fp4, "FN:", fn4, "TN:", tn4)

# 6. Metrics by hand
print()
print("=" * 60)
print("6. Model 4 metrics by hand")
print("=" * 60)

precision = tp4 / (tp4 + fp4)
recall = tp4 / (tp4 + fn4)
f1 = 2 * precision * recall / (precision + recall)

print(f"Precision = TP / (TP + FP) = {tp4} / ({tp4} + {fp4}) = {precision:.4f}")
print(f"Recall = TP / (TP + FN) = {tp4} / ({tp4} + {fn4}) = {recall:.4f}")
print(f"F1 = 2 * P * R / (P + R) = {f1:.4f}")

print("\nFrom sklearn:")
print("Precision:", round(precision_score(y_test, pred4, pos_label="spam"), 4))
print("Recall:", round(recall_score(y_test, pred4, pos_label="spam"), 4))
print("F1:", round(f1_score(y_test, pred4, pos_label="spam"), 4))

# 7. Class imbalance
print()
print("=" * 60)
print("7. Effect of class_weight='balanced' (Model 4 vs Model 3)")
print("=" * 60)

print("Spam caught by Model 3:", tp3)
print("Spam caught by Model 4:", tp4)
print("Extra spam caught:", tp4 - tp3)
print("False alarms Model 3:", fp3)
print("False alarms Model 4:", fp4)
print("Extra false alarms:", fp4 - fp3)

# 8. What the model learned
print()
print("=" * 60)
print("8. Top words in Model 4")
print("=" * 60)

model4 = models["Model 4: TF-IDF + LR balanced"]
words = model4.named_steps["vec"].get_feature_names_out()
weights = model4.named_steps["clf"].coef_[0]

weights_table = pd.DataFrame({"word": words, "weight": weights})
weights_table = weights_table.sort_values("weight", ascending=False)

print("\nTop 10 spam words (largest positive weights):")
print(weights_table.head(10).to_string(index=False))

print("\nTop 10 ham words (most negative weights):")
print(weights_table.tail(10).sort_values("weight").to_string(index=False))

# 9. Error analysis
print()
print("=" * 60)
print("9. Error analysis (Model 4)")
print("=" * 60)

results = pd.DataFrame({
    "text": X_test.values,
    "actual": y_test.values,
    "predicted": pred4,
})

missed_spam = results[(results["actual"] == "spam") & (results["predicted"] == "ham")]
false_alarms = results[(results["actual"] == "ham") & (results["predicted"] == "spam")]

print("\nMissed spam (showing up to 5 of", len(missed_spam), "):")
for text in missed_spam["text"].head(5):
    print("-", text)

print("\nFalse alarms (showing up to 5 of", len(false_alarms), "):")
for text in false_alarms["text"].head(5):
    print("-", text)

# 10. New messages
print()
print("=" * 60)
print("10. Predictions for new messages (Model 4)")
print("=" * 60)

new_messages = [
    "Congratulations! You won a free iPhone. Click the link now to claim your prize",
    "URGENT: your bank account is locked. Reply with your PIN to unlock it",
    "Hey, are we still meeting for lunch tomorrow at 1?",
    "Can you send me the notes from today's class please",
    "Free entry to win 1000 cash, text WIN to 80082 now",
]

new_predictions = model4.predict(new_messages)
spam_index = list(model4.classes_).index("spam")
new_probabilities = model4.predict_proba(new_messages)[:, spam_index]

for message, prediction, probability in zip(new_messages, new_predictions, new_probabilities):
    print(f"\nMessage: {message}")
    print(f"Prediction: {prediction}  |  Spam probability: {probability:.3f}")
