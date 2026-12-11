"""Train, evaluate, compare, and inspect five SMS spam classifiers."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dataset" / "clean_sms_spam_practice.csv"


def heading(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def spam_share(labels: pd.Series) -> float:
    return float(labels.eq("spam").mean() * 100)


def main() -> None:
    heading("STEP 1 — LOAD CLEANED DATA AND CREATE THE STRATIFIED SPLIT")
    data = pd.read_csv(DATA_FILE)
    X = data["text"].fillna("").astype(str)
    y = data["label"].astype(str).str.lower()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7, stratify=y
    )
    print(f"Cleaned rows: {len(data):,}")
    print(f"Training rows: {len(X_train):,}; spam: {spam_share(y_train):.2f}%")
    print(f"Test rows: {len(X_test):,}; spam: {spam_share(y_test):.2f}%")
    print("Explanation: stratify=y keeps approximately the same ham/spam class proportions in both subsets.")

    heading("STEP 2 — TRAIN FIVE CLASSIFICATION PIPELINES")
    models = {
        "1. CountVectorizer + MultinomialNB": Pipeline([
            ("vectorizer", CountVectorizer()), ("classifier", MultinomialNB())]),
        "2. TfidfVectorizer + MultinomialNB": Pipeline([
            ("vectorizer", TfidfVectorizer()), ("classifier", MultinomialNB())]),
        "3. TF-IDF + LogisticRegression": Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("classifier", LogisticRegression(max_iter=1000))]),
        "4. TF-IDF + balanced LogisticRegression": Pipeline([
            ("vectorizer", TfidfVectorizer()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "5. TF-IDF English stop words + balanced LogisticRegression": Pipeline([
            ("vectorizer", TfidfVectorizer(stop_words="english")),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
    }
    predictions = {}
    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        accuracy = accuracy_score(y_test, pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, pred, labels=["spam"], average=None, zero_division=0
        )
        metrics[name] = {"accuracy": accuracy, "precision": precision[0],
                         "recall": recall[0], "f1": f1[0]}
        print(f"\n{name}")
        print(classification_report(y_test, pred, labels=["ham", "spam"],
                                    target_names=["ham", "spam"], zero_division=0, digits=4))

    heading("STEP 3 — MODEL COMPARISON (SPAM IS THE POSITIVE CLASS)")
    comparison = pd.DataFrame(metrics).T
    comparison.columns = ["Accuracy", "Spam precision", "Spam recall", "Spam F1"]
    print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))
    best_name = comparison["Spam recall"].idxmax()
    print(f"Best spam recall: {best_name} ({comparison.loc[best_name, 'Spam recall']:.4f})")
    nb_names = list(models)[:2]
    better_nb = comparison.loc[nb_names, "Spam F1"].idxmax()
    print(f"Naive Bayes comparison by spam F1: {better_nb} performed better on this split.")

    heading("STEP 4 — CONFUSION MATRICES FOR MODELS 3 AND 4")
    model3_name, model4_name = list(models)[2], list(models)[3]
    matrices = {}
    for name in [model3_name, model4_name]:
        cm = confusion_matrix(y_test, predictions[name], labels=["ham", "spam"])
        tn, fp, fn, tp = cm.ravel()
        matrices[name] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        print(f"\n{name} — rows=actual [ham, spam], columns=predicted [ham, spam]")
        print(cm)
        print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    heading("STEP 5 — MANUAL METRICS FOR MODEL 4")
    m4 = matrices[model4_name]
    tp, fp, fn = m4["tp"], m4["fp"], m4["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    report_values = metrics[model4_name]
    print(f"Precision = TP / (TP + FP) = {tp} / ({tp} + {fp}) = {precision:.6f}")
    print(f"Recall = TP / (TP + FN) = {tp} / ({tp} + {fn}) = {recall:.6f}")
    print(f"F1 = 2 × (precision × recall) / (precision + recall) = {f1:.6f}")
    print(f"Classification report values: precision={report_values['precision']:.6f}, "
          f"recall={report_values['recall']:.6f}, F1={report_values['f1']:.6f}")

    heading("STEP 6 — EFFECT OF CLASS WEIGHTING (MODEL 3 VS MODEL 4)")
    m3 = matrices[model3_name]
    more_caught = m4["tp"] - m3["tp"]
    extra_false_alarms = m4["fp"] - m3["fp"]
    print(f"Additional spam messages caught by balanced model: {more_caught}")
    print(f"Additional false alarms caused by balanced model: {extra_false_alarms}")

    heading("STEP 7 — WHAT MODEL 4 LEARNED: STRONGEST WORD WEIGHTS")
    vectorizer = models[model4_name].named_steps["vectorizer"]
    classifier = models[model4_name].named_steps["classifier"]
    features = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]
    top_positive = np.argsort(weights)[-10:][::-1]
    top_negative = np.argsort(weights)[:10]
    print("Largest positive weights (push prediction toward spam):")
    for index in top_positive:
        print(f"{features[index]:<24} {weights[index]: .6f}")
    print("\nMost negative weights (push prediction toward ham):")
    for index in top_negative:
        print(f"{features[index]:<24} {weights[index]: .6f}")

    heading("STEP 8 — ERROR ANALYSIS FOR MODEL 4")
    error_frame = pd.DataFrame({"text": X_test, "actual": y_test,
                                "predicted": predictions[model4_name]}, index=X_test.index)
    missed_spam = error_frame[(error_frame.actual == "spam") & (error_frame.predicted == "ham")]
    false_alarms = error_frame[(error_frame.actual == "ham") & (error_frame.predicted == "spam")]
    print(f"Missed spam count: {len(missed_spam)}; showing up to 5")
    for i, row in enumerate(missed_spam.head(5).itertuples(), 1):
        print(f"{i}. {row.text}")
    print(f"\nFalse alarm count: {len(false_alarms)}; showing up to 5")
    for i, row in enumerate(false_alarms.head(5).itertuples(), 1):
        print(f"{i}. {row.text}")
    print("Pattern note: inspect the examples above for short, ambiguous, promotional, or conversational wording; do not assume every error shares one cause.")

    heading("STEP 9 — PREDICT FIVE NEW MESSAGES")
    new_messages = [
        "Congratulations! You have won a free shopping voucher. Claim it today by replying WIN.",
        "URGENT: Your account has been selected for a cash reward. Call 08001234567 now.",
        "Hi, are we still meeting at the library after class today?",
        "I have reached home safely. Thank you for helping me this morning.",
        "Your package delivery is scheduled for tomorrow. Track the parcel using the official app.",
    ]
    spam_index = list(classifier.classes_).index("spam")
    new_predictions = models[model4_name].predict(new_messages)
    new_probabilities = models[model4_name].predict_proba(new_messages)[:, spam_index]
    for i, (message, prediction, probability) in enumerate(zip(new_messages, new_predictions, new_probabilities), 1):
        certainty = "uncertain (0.40–0.60)" if 0.40 <= probability <= 0.60 else "more confident"
        print(f"{i}. Message: {message}")
        print(f"   Prediction: {prediction}; spam probability: {probability:.4f} ({certainty})")

    heading("STEP 10 — REPORT-READY SUMMARY")
    print(f"Cleaned dataset rows: {len(data)}")
    print(f"Train/test sizes: {len(X_train)}/{len(X_test)}")
    print(f"Training/test spam shares: {spam_share(y_train):.2f}%/{spam_share(y_test):.2f}%")
    print(f"Best spam recall model: {best_name}")
    print(f"Model 3 vs 4 TP change: {more_caught}; FP change: {extra_false_alarms}")


if __name__ == "__main__":
    main()
