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


def load_and_split_cleaned_data(clean_path: Path):
    """Task 2B: Load cleaned CSV and split with test_size=0.2, random_state=7, stratify=y."""
    print("========================================================================")
    print("TASK 2B: LOAD CLEANED DATASET & PERFORM STRATIFIED TRAIN/TEST SPLIT")
    print("========================================================================")

    if not clean_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{clean_path}'. "
            "Please run data_processing_practice.py first."
        )

    df = pd.read_csv(clean_path)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label_norm"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label_norm"].isin(["ham", "spam"])].reset_index(drop=True)

    X = df["text"]
    y = (df["label_norm"] == "spam").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=7,
        stratify=y,
    )

    n_total = len(df)
    n_train = len(X_train)
    n_test = len(X_test)

    train_spam = int(y_train.sum())
    train_ham = n_train - train_spam
    test_spam = int(y_test.sum())
    test_ham = n_test - test_spam

    train_spam_pct = (train_spam / n_train * 100.0) if n_train > 0 else 0.0
    test_spam_pct = (test_spam / n_test * 100.0) if n_test > 0 else 0.0
    overall_spam_pct = (int(y.sum()) / n_total * 100.0) if n_total > 0 else 0.0

    print(f"Cleaned dataset size:            {n_total} messages (overall spam share = {overall_spam_pct:.2f}%)")
    print(
        f"Training split (test_size=0.2):  {n_train} messages "
        f"[ham={train_ham}, spam={train_spam}] | Spam share = {train_spam_pct:.2f}%"
    )
    print(
        f"Test split (test_size=0.2):      {n_test} messages "
        f"[ham={test_ham}, spam={test_spam}] | Spam share = {test_spam_pct:.2f}%"
    )
    print(f"Absolute spam share difference:  {abs(train_spam_pct - test_spam_pct):.4f} percentage points")

    return X_train, X_test, y_train, y_test


def create_five_pipelines() -> list[tuple[str, Pipeline]]:
    """Task 3: Construct the five required text classification pipelines."""
    return [
        (
            "Model 1: CountVectorizer + MultinomialNB",
            Pipeline([
                ("vectorizer", CountVectorizer()),
                ("classifier", MultinomialNB()),
            ]),
        ),
        (
            "Model 2: TfidfVectorizer + MultinomialNB",
            Pipeline([
                ("vectorizer", TfidfVectorizer()),
                ("classifier", MultinomialNB()),
            ]),
        ),
        (
            "Model 3: TfidfVectorizer + LogisticRegression(max_iter=1000)",
            Pipeline([
                ("vectorizer", TfidfVectorizer()),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]),
        ),
        (
            "Model 4: TfidfVectorizer + LogisticRegression(max_iter=1000, class_weight='balanced')",
            Pipeline([
                ("vectorizer", TfidfVectorizer()),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]),
        ),
        (
            "Model 5: TfidfVectorizer(stop_words='english') + LogisticRegression(max_iter=1000, class_weight='balanced')",
            Pipeline([
                ("vectorizer", TfidfVectorizer(stop_words="english")),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]),
        ),
    ]


def fit_and_evaluate_pipelines(
    pipeline_list: list[tuple[str, Pipeline]],
    X_train: pd.Series,
    y_train: pd.Series,
    X_test: pd.Series,
    y_test: pd.Series,
):
    """Task 3: Train each pipeline on the training set and print its full classification report."""
    print("\n========================================================================")
    print("TASK 3: TRAIN FIVE PIPELINES & PRINT CLASSIFICATION REPORTS")
    print("========================================================================")

    fitted_dict: dict[str, Pipeline] = {}
    preds_dict: dict[str, np.ndarray] = {}
    metrics_rows = []

    for idx, (model_name, pipe) in enumerate(pipeline_list, start=1):
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        fitted_dict[model_name] = pipe
        preds_dict[model_name] = y_pred

        acc = accuracy_score(y_test, y_pred)
        spam_prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        spam_rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        spam_f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

        vocab_len = len(pipe.named_steps["vectorizer"].vocabulary_)

        metrics_rows.append({
            "Model": model_name,
            "Vocab": vocab_len,
            "Accuracy": round(acc, 4),
            "Spam Precision": round(spam_prec, 4),
            "Spam Recall": round(spam_rec, 4),
            "Spam F1": round(spam_f1, 4),
        })

        print(f"\n--- [{idx}/5] {model_name} | Learned Vocabulary Size: {vocab_len} ---")
        print(
            classification_report(
                y_test,
                y_pred,
                target_names=["ham (0)", "spam (1)"],
                digits=4,
                zero_division=0,
            )
        )

    return fitted_dict, preds_dict, pd.DataFrame(metrics_rows)


def display_task4_comparison(metrics_df: pd.DataFrame) -> None:
    """Task 4: Print comparison table, best spam recall model, and Naive Bayes feature comparison."""
    print("\n========================================================================")
    print("TASK 4: MODEL COMPARISON TABLE & KEY FINDINGS")
    print("========================================================================")

    display_cols = ["Model", "Accuracy", "Spam Precision", "Spam Recall", "Spam F1"]
    print(metrics_df[display_cols].to_string(index=False))

    best_rec_idx = metrics_df["Spam Recall"].idxmax()
    best_f1_idx = metrics_df["Spam F1"].idxmax()
    best_acc_idx = metrics_df["Accuracy"].idxmax()

    print(f"\nBest Spam Recall:   {metrics_df.loc[best_rec_idx, 'Model']} ({metrics_df.loc[best_rec_idx, 'Spam Recall']:.4f})")
    print(f"Best Spam F1:       {metrics_df.loc[best_f1_idx, 'Model']} ({metrics_df.loc[best_f1_idx, 'Spam F1']:.4f})")
    print(f"Best Accuracy:      {metrics_df.loc[best_acc_idx, 'Model']} ({metrics_df.loc[best_acc_idx, 'Accuracy']:.4f})")

    nb_count_acc = metrics_df.loc[0, "Accuracy"]
    nb_count_f1 = metrics_df.loc[0, "Spam F1"]
    nb_tfidf_acc = metrics_df.loc[1, "Accuracy"]
    nb_tfidf_f1 = metrics_df.loc[1, "Spam F1"]

    print(
        "\nNaive Bayes comparison on this split:\n"
        f"  - CountVectorizer + MultinomialNB : Accuracy={nb_count_acc:.4f}, Spam F1={nb_count_f1:.4f}\n"
        f"  - TfidfVectorizer + MultinomialNB : Accuracy={nb_tfidf_acc:.4f}, Spam F1={nb_tfidf_f1:.4f}"
    )


def display_tasks_5_to_7(y_test: pd.Series, preds_dict: dict[str, np.ndarray]) -> tuple[str, str]:
    """Tasks 5, 6, and 7: Confusion matrices (Models 3 & 4), hand metrics, and imbalance delta."""
    m3_name = "Model 3: TfidfVectorizer + LogisticRegression(max_iter=1000)"
    m4_name = "Model 4: TfidfVectorizer + LogisticRegression(max_iter=1000, class_weight='balanced')"

    print("\n========================================================================")
    print("TASK 5: CONFUSION MATRICES FOR MODEL 3 AND MODEL 4")
    print("========================================================================")
    print("Convention: rows = actual [ham=0, spam=1], columns = predicted [ham=0, spam=1]")

    cm3 = confusion_matrix(y_test, preds_dict[m3_name], labels=[0, 1])
    tn3, fp3, fn3, tp3 = cm3.ravel()
    print(f"\n--- {m3_name} ---")
    print(cm3)
    print(f"Breakdown -> TP={tp3}, FP={fp3}, FN={fn3}, TN={tn3}")

    cm4 = confusion_matrix(y_test, preds_dict[m4_name], labels=[0, 1])
    tn4, fp4, fn4, tp4 = cm4.ravel()
    print(f"\n--- {m4_name} ---")
    print(cm4)
    print(f"Breakdown -> TP={tp4}, FP={fp4}, FN={fn4}, TN={tn4}")

    print("\n========================================================================")
    print("TASK 6: HAND-CALCULATED PRECISION, RECALL, AND F1 FOR MODEL 4")
    print("========================================================================")
    prec_calc = tp4 / (tp4 + fp4) if (tp4 + fp4) > 0 else 0.0
    rec_calc = tp4 / (tp4 + fn4) if (tp4 + fn4) > 0 else 0.0
    f1_calc = (2.0 * prec_calc * rec_calc / (prec_calc + rec_calc)) if (prec_calc + rec_calc) > 0 else 0.0

    print(f"Given Model 4 confusion matrix: TP={tp4}, FP={fp4}, FN={fn4}, TN={tn4}")
    print(f"Step 1 (Precision) = TP / (TP + FP) = {tp4} / ({tp4} + {fp4}) = {tp4}/{tp4 + fp4} = {prec_calc:.4f}")
    print(f"Step 2 (Recall)    = TP / (TP + FN) = {tp4} / ({tp4} + {fn4}) = {tp4}/{tp4 + fn4} = {rec_calc:.4f}")
    print(
        f"Step 3 (F1-Score)  = 2 * (Precision * Recall) / (Precision + Recall) "
        f"= 2 * ({prec_calc:.4f} * {rec_calc:.4f}) / ({prec_calc:.4f} + {rec_calc:.4f}) = {f1_calc:.4f}"
    )

    print("\n========================================================================")
    print("TASK 7: CLASS IMBALANCE IMPACT (MODEL 3 VS. MODEL 4)")
    print("========================================================================")
    extra_spam_caught = int(tp4 - tp3)
    extra_false_alarms = int(fp4 - fp3)
    missed_spam_delta = int(fn4 - fn3)

    print(f"Model 3 (unweighted LR) : TP={tp3}, FP={fp3}, FN={fn3}, TN={tn3}")
    print(f"Model 4 (balanced LR)   : TP={tp4}, FP={fp4}, FN={fn4}, TN={tn4}")
    print(f"More spam messages caught by Model 4 (TP4 - TP3) : {extra_spam_caught:+d} (FN change: {missed_spam_delta:+d})")
    print(f"Extra false alarms caused by Model 4 (FP4 - FP3) : {extra_false_alarms:+d}")

    return m3_name, m4_name


def display_task8_weights(model4: Pipeline) -> None:
    """Task 8: Print top 10 largest positive and 10 most negative weights in Model 4."""
    print("\n========================================================================")
    print("TASK 8: FEATURE WEIGHTS LEARNED BY MODEL 4")
    print("========================================================================")

    vec = model4.named_steps["vectorizer"]
    clf = model4.named_steps["classifier"]

    tokens = np.array(vec.get_feature_names_out())
    weights = clf.coef_[0]
    bias = float(clf.intercept_[0])

    pos_order = np.argsort(weights)[-10:][::-1]
    neg_order = np.argsort(weights)[:10]

    print(f"Intercept (bias term): {bias:+.4f}")
    print("\nTop 10 largest positive weights (pushing toward SPAM):")
    for rank, idx in enumerate(pos_order, start=1):
        print(f"  {rank:2d}. {tokens[idx]:<24} coef = {weights[idx]:+.4f}")

    print("\nTop 10 most negative weights (pushing toward HAM):")
    for rank, idx in enumerate(neg_order, start=1):
        print(f"  {rank:2d}. {tokens[idx]:<24} coef = {weights[idx]:+.4f}")


def display_task9_errors(model4: Pipeline, X_test: pd.Series, y_test: pd.Series, pred4: np.ndarray) -> None:
    """Task 9: Print up to 5 missed spam (FN) and 5 false alarms (FP) from Model 4."""
    print("\n========================================================================")
    print("TASK 9: ERROR ANALYSIS ON TEST SET (MODEL 4)")
    print("========================================================================")

    probs = model4.predict_proba(X_test)[:, 1]
    analysis_df = pd.DataFrame({
        "text": X_test.values,
        "actual": y_test.values,
        "predicted": pred4,
        "spam_prob": probs,
    })

    fn_cases = analysis_df[(analysis_df["actual"] == 1) & (analysis_df["predicted"] == 0)]
    fp_cases = analysis_df[(analysis_df["actual"] == 0) & (analysis_df["predicted"] == 1)]

    print(f"Missed spam (False Negatives): {len(fn_cases)} total | Showing up to 5:")
    for idx, (_, row) in enumerate(fn_cases.head(5).iterrows(), start=1):
        print(f"  [FN #{idx} | P(spam)={row['spam_prob']:.4f}] {row['text']}")

    print(f"\nFalse alarms (False Positives): {len(fp_cases)} total | Showing up to 5:")
    for idx, (_, row) in enumerate(fp_cases.head(5).iterrows(), start=1):
        print(f"  [FP #{idx} | P(spam)={row['spam_prob']:.4f}] {row['text']}")


def display_task10_new_messages(model4: Pipeline) -> None:
    """Task 10: Predict labels and spam probabilities on five newly written messages."""
    print("\n========================================================================")
    print("TASK 10: FIVE NEW MESSAGES EVALUATION (MODEL 4)")
    print("========================================================================")

    new_samples = [
        ("URGENT! You have been selected for a £1,200 cash prize. Call 09067788990 now to claim!", "spam"),
        ("Congratulations! Free entry to win a new laptop. Text WIN to 85233 before 8pm.", "spam"),
        ("Hey, are we meeting in the computer lab at 2 PM to practice subnetting?", "ham"),
        ("Don't forget to commit and push your assignment files to GitHub tonight.", "ham"),
        ("I just got home, let's revise our lecture notes tomorrow morning.", "ham"),
    ]

    sample_texts = [item[0] for item in new_samples]
    spam_probs = model4.predict_proba(sample_texts)[:, 1]
    pred_labels = model4.predict(sample_texts)

    for idx, ((msg, expected), p_spam, pred_int) in enumerate(
        zip(new_samples, spam_probs, pred_labels), start=1
    ):
        pred_str = "spam" if pred_int == 1 else "ham"
        match_str = "CORRECT" if pred_str == expected else "WRONG"
        uncertainty_note = " [BORDERLINE PROBABILITY]" if 0.35 <= p_spam <= 0.65 else ""
        print(
            f"  Message {idx}: Pred={pred_str.upper()} | P(spam)={p_spam:.4f} | "
            f"Expected={expected.upper()} | {match_str}{uncertainty_note}\n"
            f"             \"{msg}\""
        )


def main() -> None:
    clean_csv_path = Path("dataset/clean_sms_spam_practice.csv")

    X_train, X_test, y_train, y_test = load_and_split_cleaned_data(clean_csv_path)
    pipelines = create_five_pipelines()
    fitted_models, predictions, summary_df = fit_and_evaluate_pipelines(
        pipelines, X_train, y_train, X_test, y_test
    )

    display_task4_comparison(summary_df)
    _, m4_key = display_tasks_5_to_7(y_test, predictions)

    model4 = fitted_models[m4_key]
    pred4 = predictions[m4_key]

    display_task8_weights(model4)
    display_task9_errors(model4, X_test, y_test, pred4)
    display_task10_new_messages(model4)


if __name__ == "__main__":
    main()