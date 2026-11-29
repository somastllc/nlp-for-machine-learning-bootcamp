from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def main() -> None:
    clean_path = Path("dataset/clean_sms_spam_practice.csv")

    print("=== STEP 1: LOAD CLEANED DATA & STRATIFIED SPLIT ===")
    df = pd.read_csv(clean_path)
    text_col = "text" if "text" in df.columns else df.columns[1]
    label_col = "label" if "label" in df.columns else df.columns[0]

    X = df[text_col].astype(str)
    y = df[label_col].astype(str).str.strip().str.lower()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=7,
        stratify=y,
    )

    train_spam_share = (y_train == "spam").mean()
    test_spam_share = (y_test == "spam").mean()

    print(f"Training set size: {len(X_train)} | Spam share: {train_spam_share:.4f} ({train_spam_share * 100:.2f}%)")
    print(f"Test set size:     {len(X_test)} | Spam share: {test_spam_share:.4f} ({test_spam_share * 100:.2f}%)")

    print("\n=== STEP 2: TRAIN AND EVALUATE FIVE PIPELINES ===")
    models = {
        "1. CountVectorizer + MultinomialNB": Pipeline([
            ("vec", CountVectorizer()),
            ("clf", MultinomialNB()),
        ]),
        "2. TfidfVectorizer + MultinomialNB": Pipeline([
            ("vec", TfidfVectorizer()),
            ("clf", MultinomialNB()),
        ]),
        "3. TfidfVectorizer + LogisticRegression(max_iter=1000)": Pipeline([
            ("vec", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        "4. TfidfVectorizer + LogisticRegression(max_iter=1000, class_weight='balanced')": Pipeline([
            ("vec", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "5. TfidfVectorizer(stop_words='english') + LogisticRegression(max_iter=1000, class_weight='balanced')": Pipeline([
            ("vec", TfidfVectorizer(stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
    }

    summary_rows = []
    fitted_models = {}
    predictions = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        fitted_models[name] = pipe
        predictions[name] = y_pred

        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred, digits=4))

        acc = accuracy_score(y_test, y_pred)
        prec_s, rec_s, f1_s, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=["spam"], zero_division=0
        )
        summary_rows.append({
            "Model": name,
            "Accuracy": acc,
            "Spam Precision": prec_s[0],
            "Spam Recall": rec_s[0],
            "Spam F1": f1_s[0],
        })

    print("\n=== STEP 3: COMPARISON TABLE ===")
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    best_recall_row = summary_df.loc[summary_df["Spam Recall"].idxmax()]
    print(f"\nBest spam recall: {best_recall_row['Model']} ({best_recall_row['Spam Recall']:.4f})")

    m1_f1 = summary_df.loc[0, "Spam F1"]
    m2_f1 = summary_df.loc[1, "Spam F1"]
    m1_rec = summary_df.loc[0, "Spam Recall"]
    m2_rec = summary_df.loc[1, "Spam Recall"]
    print(
        f"Naive Bayes comparison on this split -> CountVectorizer Spam F1: {m1_f1:.4f} (Recall: {m1_rec:.4f}) "
        f"vs. TfidfVectorizer Spam F1: {m2_f1:.4f} (Recall: {m2_rec:.4f})"
    )

    m3_name = "3. TfidfVectorizer + LogisticRegression(max_iter=1000)"
    m4_name = "4. TfidfVectorizer + LogisticRegression(max_iter=1000, class_weight='balanced')"

    print("\n=== STEP 4: CONFUSION MATRICES (MODELS 3 & 4) ===")
    # Positive class = "spam", Negative class = "ham"
    cm3 = confusion_matrix(y_test, predictions[m3_name], labels=["spam", "ham"])
    tp3, fn3, fp3, tn3 = cm3[0, 0], cm3[0, 1], cm3[1, 0], cm3[1, 1]
    print("Model 3 Confusion Matrix [rows: actual spam, ham | cols: pred spam, ham]:")
    print(cm3)
    print(f"Model 3 -> TP={tp3}, FP={fp3}, FN={fn3}, TN={tn3}")

    cm4 = confusion_matrix(y_test, predictions[m4_name], labels=["spam", "ham"])
    tp4, fn4, fp4, tn4 = cm4[0, 0], cm4[0, 1], cm4[1, 0], cm4[1, 1]
    print("\nModel 4 Confusion Matrix [rows: actual spam, ham | cols: pred spam, ham]:")
    print(cm4)
    print(f"Model 4 -> TP={tp4}, FP={fp4}, FN={fn4}, TN={tn4}")

    print("\n=== STEP 5: HAND CALCULATION FOR MODEL 4 ===")
    hand_prec = tp4 / (tp4 + fp4) if (tp4 + fp4) > 0 else 0.0
    hand_rec = tp4 / (tp4 + fn4) if (tp4 + fn4) > 0 else 0.0
    hand_f1 = (2 * hand_prec * hand_rec) / (hand_prec + hand_rec) if (hand_prec + hand_rec) > 0 else 0.0
    print(f"Precision = TP / (TP + FP) = {tp4} / ({tp4} + {fp4}) = {hand_prec:.4f}")
    print(f"Recall    = TP / (TP + FN) = {tp4} / ({tp4} + {fn4}) = {hand_rec:.4f}")
    print(f"F1        = 2 * P * R / (P + R) = 2 * {hand_prec:.4f} * {hand_rec:.4f} / ({hand_prec:.4f} + {hand_rec:.4f}) = {hand_f1:.4f}")

    print("\n=== STEP 6: CLASS IMBALANCE IMPACT (MODEL 4 VS MODEL 3) ===")
    extra_spam_caught = tp4 - tp3
    extra_false_alarms = fp4 - fp3
    print(f"Extra spam caught by Model 4 vs Model 3 (TP4 - TP3): {extra_spam_caught} ({tp3} -> {tp4})")
    print(f"Extra false alarms by Model 4 vs Model 3 (FP4 - FP3): {extra_false_alarms} ({fp3} -> {fp4})")

    print("\n=== STEP 7: TOP POSITIVE & NEGATIVE WEIGHTS (MODEL 4) ===")
    pipe4 = fitted_models[m4_name]
    vocab = np.array(pipe4.named_steps["vec"].get_feature_names_out())
    weights = pipe4.named_steps["clf"].coef_[0]

    top_pos_idx = np.argsort(weights)[::-1][:10]
    top_neg_idx = np.argsort(weights)[:10]

    print("Top 10 largest positive weights (toward SPAM):")
    for idx in top_pos_idx:
        print(f"  {vocab[idx]:<20} {weights[idx]:+.4f}")

    print("\nTop 10 most negative weights (toward HAM):")
    for idx in top_neg_idx:
        print(f"  {vocab[idx]:<20} {weights[idx]:+.4f}")

    print("\n=== STEP 8: ERROR ANALYSIS (MODEL 4) ===")
    y_pred4 = predictions[m4_name]
    eval_df = pd.DataFrame({
        "text": X_test.values,
        "actual": y_test.values,
        "predicted": y_pred4,
        "spam_prob": pipe4.predict_proba(X_test)[:, list(pipe4.named_steps["clf"].classes_).index("spam")],
    })

    missed_spam = eval_df[(eval_df["actual"] == "spam") & (eval_df["predicted"] == "ham")]
    false_alarms = eval_df[(eval_df["actual"] == "ham") & (eval_df["predicted"] == "spam")]

    print(f"Total missed spam (FN): {len(missed_spam)} (showing up to 5):")
    for _, row in missed_spam.head(5).iterrows():
        print(f"  [p_spam={row['spam_prob']:.3f}] {row['text']}")

    print(f"\nTotal false alarms (FP): {len(false_alarms)} (showing up to 5):")
    for _, row in false_alarms.head(5).iterrows():
        print(f"  [p_spam={row['spam_prob']:.3f}] {row['text']}")

    print("\n=== STEP 9: NEW MESSAGES EVALUATION (MODEL 4) ===")
    new_messages = [
        ("spam", "CONGRATULATIONS! You won a $1,000 cash reward. Text CLAIM to 88421 now!"),
        ("spam", "Urgent account notice: your bank card is suspended. Verify details at http://bit.ly/chk-now"),
        ("ham", "Hey, are we still meeting at the library around 3pm to review the notes?"),
        ("ham", "Can you pick up milk and bread on your way home tonight?"),
        ("ham", "Free free tickets for the campus talk tomorrow morning if you want to come along"),
    ]
    texts_new = [m[1] for m in new_messages]
    probs_spam = pipe4.predict_proba(texts_new)[:, list(pipe4.named_steps["clf"].classes_).index("spam")]
    preds_new = pipe4.predict(texts_new)

    for (true_lbl, msg), pred_lbl, p_s in zip(new_messages, preds_new, probs_spam):
        print(f"  Expected={true_lbl:<4} | Pred={pred_lbl:<4} | P(spam)={p_s:.4f} | Text: {msg}")


if __name__ == "__main__":
    main()