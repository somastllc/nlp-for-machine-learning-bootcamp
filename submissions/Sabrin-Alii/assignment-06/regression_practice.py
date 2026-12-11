"""Assignment 6 - Sentiment Analysis: TF-IDF regression experiments.

Run after data_processing_practice.py, from the assignment folder:
    python regression_practice.py

Input: dataset/clean_hotel_reviews_practice.csv
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path("dataset/clean_hotel_reviews_practice.csv")
RANDOM_STATE = 7
TEST_SIZE = 0.2
LOWEST_SCORE = 2.5
HIGHEST_SCORE = 10.0


def make_pipeline(model, stop_words=None) -> Pipeline:
    """Build a model with the TF-IDF settings required by the assignment."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            stop_words=stop_words,
        )),
        ("model", model),
    ])


def main() -> None:
    print("\n=== TASK 2: LOAD CLEAN DATA AND MAKE THE REQUIRED SPLIT ===")
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Run data_processing_practice.py first."
        )

    df = pd.read_csv(DATA_PATH)
    if not {"text", "score"}.issubset(df.columns):
        raise ValueError("The cleaned CSV must contain 'text' and 'score' columns.")
    df = df.dropna(subset=["text", "score"]).copy()
    df["text"] = df["text"].astype(str)
    df["score"] = pd.to_numeric(df["score"], errors="raise")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["score"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    print("Cleaned reviews:", len(df))
    print("Split settings: test_size=0.2, random_state=7, stratify=None")
    print("Training reviews:", len(X_train), "| mean score:", round(float(y_train.mean()), 3))
    print("Test reviews:    ", len(X_test), "| mean score:", round(float(y_test.mean()), 3))
    print("No stratify is used because the target is a continuous numeric score, not a class label.")

    print("\n=== TASK 3: MEAN AND MEDIAN BASELINES ===")
    baseline_predictions = {
        "Training mean": np.full(len(y_test), y_train.mean(), dtype=float),
        "Training median": np.full(len(y_test), y_train.median(), dtype=float),
    }
    for name, predictions in baseline_predictions.items():
        print(
            f"{name}: prediction={predictions[0]:.3f} | "
            f"MAE={mean_absolute_error(y_test, predictions):.4f} | "
            f"RMSE={root_mean_squared_error(y_test, predictions):.4f}"
        )

    print("\n=== TASK 4: TRAIN THE FIVE REQUIRED TF-IDF REGRESSION MODELS ===")
    models = {
        "1. TF-IDF + LinearRegression": make_pipeline(LinearRegression()),
        "2. TF-IDF + Ridge(alpha=0.1)": make_pipeline(Ridge(alpha=0.1)),
        "3. TF-IDF + Ridge(alpha=1)": make_pipeline(Ridge(alpha=1.0)),
        "4. TF-IDF + Ridge(alpha=10)": make_pipeline(Ridge(alpha=10.0)),
        "5. TF-IDF + Ridge(alpha=1, stop_words=english)": make_pipeline(
            Ridge(alpha=1.0), stop_words="english"
        ),
    }

    metrics = {}
    predictions = {}
    for name, model in models.items():
        print("\nFitting", name)
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        predictions[name] = test_pred
        metrics[name] = {
            "Training MAE": mean_absolute_error(y_train, train_pred),
            "Test MAE": mean_absolute_error(y_test, test_pred),
            "Test RMSE": root_mean_squared_error(y_test, test_pred),
            "Test R2": r2_score(y_test, test_pred),
        }
        print("Vocabulary size:", len(model.named_steps["tfidf"].vocabulary_))
        for metric_name, value in metrics[name].items():
            print(f"{metric_name}: {value:.4f}")

    comparison = pd.DataFrame(metrics).T
    print("\n=== TASK 5: MODEL COMPARISON TABLE ===")
    print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))
    print("\nThe largest train/test MAE gap is:")
    gaps = comparison["Test MAE"] - comparison["Training MAE"]
    for model_name, gap in gaps.items():
        print(f"{model_name}: {gap:.4f}")

    model3_name = "3. TF-IDF + Ridge(alpha=1)"
    model3 = models[model3_name]
    model3_test_predictions = predictions[model3_name]

    print("\n=== TASK 6: CALCULATE THE FIRST FIVE ERRORS BY HAND ===")
    first_five_true = y_test.iloc[:5].to_numpy(dtype=float)
    first_five_pred = model3_test_predictions[:5].astype(float)
    errors = first_five_pred - first_five_true
    absolute_errors = np.abs(errors)
    squared_errors = errors ** 2
    print("Index | True score | Prediction | Error (pred - true) | Absolute error | Squared error")
    for position, (true_value, pred_value, error, abs_error, sq_error) in enumerate(
        zip(first_five_true, first_five_pred, errors, absolute_errors, squared_errors), start=1
    ):
        print(
            f"{position:>5} | {true_value:>10.3f} | {pred_value:>10.3f} | "
            f"{error:>19.3f} | {abs_error:>14.3f} | {sq_error:>13.3f}"
        )
    manual_mae = float(absolute_errors.mean())
    manual_rmse = float(np.sqrt(squared_errors.mean()))
    function_mae = mean_absolute_error(first_five_true, first_five_pred)
    function_rmse = root_mean_squared_error(first_five_true, first_five_pred)
    print("Manual MAE = (sum of 5 absolute errors) / 5 =", f"{manual_mae:.6f}")
    print("Manual RMSE = sqrt((sum of 5 squared errors) / 5) =", f"{manual_rmse:.6f}")
    print("sklearn MAE:", f"{function_mae:.6f}")
    print("sklearn RMSE:", f"{function_rmse:.6f}")
    print("Manual and sklearn calculations match:", bool(
        np.isclose(manual_mae, function_mae) and np.isclose(manual_rmse, function_rmse)
    ))

    print("\n=== TASK 7: CLIP MODEL 3 PREDICTIONS TO THE VALID SCORE SCALE ===")
    raw_low = float(np.min(model3_test_predictions))
    raw_high = float(np.max(model3_test_predictions))
    clipped_model3_predictions = np.clip(
        model3_test_predictions, LOWEST_SCORE, HIGHEST_SCORE
    )
    print("Lowest raw prediction:", f"{raw_low:.4f}")
    print("Highest raw prediction:", f"{raw_high:.4f}")
    print("Clipped MAE:", f"{mean_absolute_error(y_test, clipped_model3_predictions):.4f}")
    print("Clipped RMSE:", f"{root_mean_squared_error(y_test, clipped_model3_predictions):.4f}")
    print("Clipped R2:", f"{r2_score(y_test, clipped_model3_predictions):.4f}")
    within_one = np.mean(np.abs(clipped_model3_predictions - y_test.to_numpy()) <= 1.0)
    print("Predictions within 1 score point:", f"{within_one * 100:.2f}%")
    print("Number of raw predictions outside [2.5, 10]:",
          int(np.sum((model3_test_predictions < LOWEST_SCORE) | (model3_test_predictions > HIGHEST_SCORE))))

    print("\n=== TASK 8: NEGATION - MODEL 3 VERSUS MODEL 5 ===")
    model5_name = "5. TF-IDF + Ridge(alpha=1, stop_words=english)"
    model5 = models[model5_name]
    negated_reviews = [
        "The breakfast was not good and the coffee was cold.",
        "The hotel room was not clean and the bathroom smelled bad.",
        "The staff were not rude; they were actually kind and helpful.",
    ]
    model3_vocab = model3.named_steps["tfidf"].vocabulary_
    model5_vocab = model5.named_steps["tfidf"].vocabulary_
    print("Is 'not' in Model 3 vocabulary?", "not" in model3_vocab)
    print("Is 'not' in Model 5 vocabulary?", "not" in model5_vocab)
    for review in negated_reviews:
        pred3 = float(model3.predict([review])[0])
        pred5 = float(model5.predict([review])[0])
        print("Review:", review)
        print(f"  Model 3 (stopwords kept): {pred3:.3f}")
        print(f"  Model 5 (English stopwords removed): {pred5:.3f}")

    print("\n=== TASK 9: WHAT MODEL 3 LEARNED FROM WORD WEIGHTS ===")
    feature_names = model3.named_steps["tfidf"].get_feature_names_out()
    coefficients = model3.named_steps["model"].coef_
    weight_order = np.argsort(coefficients)
    negative_features = list(zip(feature_names[weight_order[:10]], coefficients[weight_order[:10]]))
    positive_features = list(zip(feature_names[weight_order[-10:][::-1]], coefficients[weight_order[-10:][::-1]]))
    print("10 most negative word/phrase weights:")
    for word, weight in negative_features:
        print(f"  {word}: {weight:.5f}")
    print("10 most positive word/phrase weights:")
    for word, weight in positive_features:
        print(f"  {word}: {weight:.5f}")

    # Use 'fault' when present in this dataset; otherwise pick a high-weight term
    # that occurs in at least three training reviews, so the examples are real.
    candidate_words = ["fault", "nothing", "old", "small", "noise"]
    candidate_words += [str(word) for word, _ in positive_features]
    surprise_word = None
    surprise_examples = None
    for word in candidate_words:
        if word not in model3_vocab:
            continue
        matching = X_train[X_train.str.contains(rf"(?i)(?<!\w){re.escape(word)}(?!\w)", regex=True)]
        # Phrase features and punctuation can make regex matching awkward; use a
        # straightforward case-insensitive literal match as a safe fallback.
        if len(matching) < 3:
            matching = X_train[X_train.str.contains(word, case=False, regex=False)]
        if len(matching) >= 3:
            surprise_word = word
            surprise_examples = matching.iloc[:3]
            break
    print("Selected word/feature for context check:", surprise_word)
    if surprise_word is not None:
        print("Three training reviews containing the selected feature:")
        for i, review in enumerate(surprise_examples, start=1):
            print(f"  {i}. {review}")
        if surprise_word in feature_names:
            feature_index = int(np.where(feature_names == surprise_word)[0][0])
            print("Selected feature coefficient:", f"{coefficients[feature_index]:.5f}")
    else:
        print("Could not find a feature with at least three training examples.")

    print("\n=== TASK 10: ERROR ANALYSIS USING CLIPPED MODEL 3 PREDICTIONS ===")
    error_results = pd.DataFrame({
        "text": X_test.to_numpy(),
        "true_score": y_test.to_numpy(dtype=float),
        "predicted_score": clipped_model3_predictions,
    })
    error_results["error"] = error_results["predicted_score"] - error_results["true_score"]
    error_results["score_band"] = np.round(error_results["true_score"])
    print("Average prediction for each rounded true-score band:")
    print(error_results.groupby("score_band")["predicted_score"].mean().round(3).to_string())

    print("\nFive biggest overestimates (prediction - true score is largest):")
    for _, row in error_results.sort_values("error", ascending=False).head(5).iterrows():
        print(f"  True={row['true_score']:.2f} | Predicted={row['predicted_score']:.2f} | "
              f"Error={row['error']:.2f} | Review={row['text'][:250]}")
    print("\nFive biggest underestimates (prediction - true score is smallest):")
    for _, row in error_results.sort_values("error", ascending=True).head(5).iterrows():
        print(f"  True={row['true_score']:.2f} | Predicted={row['predicted_score']:.2f} | "
              f"Error={row['error']:.2f} | Review={row['text'][:250]}")

    print("\n=== TASK 11: PREDICT FIVE NEW HOTEL REVIEWS ===")
    new_reviews = [
        "The room was spotless, the bed was comfortable, and every staff member was welcoming.",
        "Excellent location, delicious breakfast, and fast service. I would happily stay here again.",
        "The room was dirty, the bathroom smelled bad, and the staff ignored our requests.",
        "The heating did not work, the bed was uncomfortable, and the hotel was very noisy at night.",
        "The location was convenient and the staff were friendly, but breakfast was poor and the room was small.",
    ]
    for number, review in enumerate(new_reviews, start=1):
        raw_prediction = float(model3.predict([review])[0])
        clipped_prediction = float(np.clip(raw_prediction, LOWEST_SCORE, HIGHEST_SCORE))
        print(f"{number}. Clipped prediction={clipped_prediction:.2f} | Review={review}")

    print("\n=== END OF ASSIGNMENT 6 REGRESSION PRACTICE ===")


if __name__ == "__main__":
    main()
