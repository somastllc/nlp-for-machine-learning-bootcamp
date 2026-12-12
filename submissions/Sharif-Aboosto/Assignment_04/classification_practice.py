# Assignment 4 - Part B

from pathlib import Path
import numpy as np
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

DATA_PATH = Path("dataset/clean_sms_spam_practice.csv")
TEST_SIZE = 0.2
RANDOM_STATE = 7
POS = "spam"
LABELS = ["ham", "spam"]  # fixed order: row/column 0 = ham, 1 = spam

pd.set_option("display.width", 120)


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def short(text, n=110):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


#Load + split
heading("CLASSIFICATION PRACTICE - SMS SPAM")
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} cleaned messages from {DATA_PATH}")

heading("TASK 2: TRAIN/TEST SPLIT (test_size=0.2, random_state=7, stratify=label)")
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"],
    test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"],
)
print(f"{'Set':<10}{'Size':>8}{'Spam':>8}{'Spam share':>14}")
for name, y in [("Full", df["label"]), ("Train", y_train), ("Test", y_test)]:
    n_spam = int((y == POS).sum())
    print(f"{name:<10}{len(y):>8}{n_spam:>8}{n_spam / len(y):>14.2%}")

# Five pipelines
heading("TASK 3: FIVE PIPELINES - CLASSIFICATION REPORTS")
models = {
    "1. Count + MultinomialNB": Pipeline([
        ("vec", CountVectorizer()), ("clf", MultinomialNB())]),
    "2. TF-IDF + MultinomialNB": Pipeline([
        ("vec", TfidfVectorizer()), ("clf", MultinomialNB())]),
    "3. TF-IDF + LogReg": Pipeline([
        ("vec", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=1000))]),
    "4. TF-IDF + LogReg (balanced)": Pipeline([
        ("vec", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
    "5. TF-IDF(stop words) + LogReg (balanced)": Pipeline([
        ("vec", TfidfVectorizer(stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
}

predictions = {}
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, digits=4))
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Spam precision": precision_score(y_test, y_pred, pos_label=POS),
        "Spam recall": recall_score(y_test, y_pred, pos_label=POS),
        "Spam F1": f1_score(y_test, y_pred, pos_label=POS),
    })

# Comparison
heading("TASK 4: COMPARISON TABLE")
table = pd.DataFrame(rows).set_index("Model")
print(table.round(4).to_string())
best = table["Spam recall"].idxmax()
print(f"\nBest spam recall: {best} ({table.loc[best, 'Spam recall']:.4f})")
nb_count = table.iloc[0]
nb_tfidf = table.iloc[1]
print("Naive Bayes, counts vs TF-IDF:")
for metric in ["Accuracy", "Spam recall", "Spam F1"]:
    print(f"  {metric:<13} counts={nb_count[metric]:.4f}  tfidf={nb_tfidf[metric]:.4f}")
print("  -> " + ("Counts" if nb_count["Spam F1"] > nb_tfidf["Spam F1"] else "TF-IDF")
      + " worked better with Naive Bayes on this split (by spam F1).")

print("\nMarkdown version of the table:")
print("| Model | Accuracy | Spam precision | Spam recall | Spam F1 |")
print("|---|---|---|---|---|")
for name, r in table.iterrows():
    print(f"| {name} | {r['Accuracy']:.4f} | {r['Spam precision']:.4f} | "
          f"{r['Spam recall']:.4f} | {r['Spam F1']:.4f} |")

# Confusion matrices
heading("TASK 5: CONFUSION MATRICES (models 3 and 4)")
cm_parts = {}
for key in ["3. TF-IDF + LogReg", "4. TF-IDF + LogReg (balanced)"]:
    cm = confusion_matrix(y_test, predictions[key], labels=LABELS)
    tn, fp, fn, tp = cm.ravel()
    cm_parts[key] = dict(TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn))
    print(f"\n{key}")
    print(pd.DataFrame(cm, index=["actual ham", "actual spam"],
                       columns=["pred ham", "pred spam"]).to_string())
    print(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")

# Metrics by hand
heading("TASK 6: METRICS BY HAND (model 4, positive class = spam)")
m4 = "4. TF-IDF + LogReg (balanced)"
c = cm_parts[m4]
TP, FP, FN, TN = c["TP"], c["FP"], c["FN"], c["TN"]
precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1 = 2 * precision * recall / (precision + recall)
accuracy = (TP + TN) / (TP + TN + FP + FN)
print(f"Precision = TP / (TP + FP) = {TP} / ({TP} + {FP}) = {precision:.4f}")
print(f"Recall    = TP / (TP + FN) = {TP} / ({TP} + {FN}) = {recall:.4f}")
print(f"F1        = 2 * P * R / (P + R) = 2 * {precision:.4f} * {recall:.4f} / "
      f"({precision:.4f} + {recall:.4f}) = {f1:.4f}")
print(f"Accuracy  = (TP + TN) / total = ({TP} + {TN}) / {TP + TN + FP + FN} = {accuracy:.4f}")
r4 = table.loc[m4]
print("\nCheck against sklearn:")
for label, mine, theirs in [("Precision", precision, r4["Spam precision"]),
                            ("Recall", recall, r4["Spam recall"]),
                            ("F1", f1, r4["Spam F1"]),
                            ("Accuracy", accuracy, r4["Accuracy"])]:
    print(f"  {label:<10} hand={mine:.4f}  sklearn={theirs:.4f}  "
          f"match={np.isclose(mine, theirs)}")

# Imbalance
heading("TASK 7: CLASS IMBALANCE - MODEL 3 vs MODEL 4")
c3 = cm_parts["3. TF-IDF + LogReg"]
c4 = cm_parts[m4]
print(f"{'':<28}{'Model 3':>10}{'Model 4':>10}{'Change':>10}")
for k, desc in [("TP", "Spam caught (TP)"), ("FN", "Spam missed (FN)"),
                ("FP", "False alarms (FP)"), ("TN", "Ham correctly passed (TN)")]:
    print(f"{desc:<28}{c3[k]:>10}{c4[k]:>10}{c4[k] - c3[k]:>+10}")
print(f"\nclass_weight='balanced' caught {c4['TP'] - c3['TP']} more spam messages "
      f"and caused {c4['FP'] - c3['FP']} extra false alarms.")

# Weights
heading("TASK 8: WHAT MODEL 4 LEARNED (logistic regression weights)")
model4 = models[m4]
vocab = model4.named_steps["vec"].get_feature_names_out()
clf = model4.named_steps["clf"]
print(f"Classes in order: {list(clf.classes_)} -> positive weight pushes towards "
      f"'{clf.classes_[1]}'")
coefs = clf.coef_[0]
order = np.argsort(coefs)
print("\nTop 10 positive weights (spam indicators):")
for i in order[::-1][:10]:
    print(f"  {vocab[i]:<15}{coefs[i]:>+8.3f}")
print("\nTop 10 negative weights (ham indicators):")
for i in order[:10]:
    print(f"  {vocab[i]:<15}{coefs[i]:>+8.3f}")

# Errors
heading("TASK 9: ERROR ANALYSIS (model 4)")
proba = model4.predict_proba(X_test)[:, list(clf.classes_).index(POS)]
errors = pd.DataFrame({"text": X_test.values, "true": y_test.values,
                       "pred": predictions[m4], "p_spam": proba})
missed = errors[(errors["true"] == "spam") & (errors["pred"] == "ham")]
false_alarms = errors[(errors["true"] == "ham") & (errors["pred"] == "spam")]
print(f"Missed spam (FN): {len(missed)} total, showing up to 5 (lowest spam probability first)")
for _, r in missed.sort_values("p_spam").head(5).iterrows():
    print(f"  p(spam)={r['p_spam']:.3f} | {short(r['text'])}")
print(f"\nFalse alarms (FP): {len(false_alarms)} total, showing up to 5 (highest spam probability first)")
for _, r in false_alarms.sort_values("p_spam", ascending=False).head(5).iterrows():
    print(f"  p(spam)={r['p_spam']:.3f} | {short(r['text'])}")

# New messages
heading("TASK 10: NEW MESSAGES (model 4)")
new_messages = [
    ("spam", "CONGRATULATIONS! You have won a GBP 1000 cash prize. Call 09061234567 now to claim, T&Cs apply"),
    ("spam", "URGENT: your mobile number has been selected for a free iPhone. Reply YES to 80082 to claim today"),
    ("spam", "Hi, I'm from your bank's security team. Please confirm your account details at the link we sent"),
    ("ham", "Hey, are we still meeting for lunch at 1? I'll be a few minutes late"),
    ("ham", "Can you call me when you get home? Mum wants to know about the weekend plans"),
]
new_text = [m for _, m in new_messages]
new_pred = model4.predict(new_text)
new_proba = model4.predict_proba(new_text)[:, list(clf.classes_).index(POS)]
print(f"{'Expected':<9}{'Predicted':<10}{'p(spam)':>8}  Message")
for (expected, text), pred, p in zip(new_messages, new_pred, new_proba):
    flag = "" if pred == expected else "  <-- WRONG"
    if 0.35 <= p <= 0.65:
        flag += "  <-- UNCERTAIN"
    print(f"{expected:<9}{pred:<10}{p:>8.3f}  {short(text, 80)}{flag}")
