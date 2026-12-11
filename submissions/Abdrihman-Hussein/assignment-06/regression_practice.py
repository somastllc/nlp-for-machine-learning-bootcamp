# ============================================================
# Assignment 6 - Sentiment analysis (regression)
# Student: Abdrihman Hussein
# Loads dataset/clean_hotel_reviews_practice.csv, predicts Reviewer_Score
# from review text with TF-IDF + Linear Regression / Ridge, and evaluates.
#
# Run from anywhere, after data_processing_practice.py:
#   python regression_practice.py >> output.txt
# ============================================================

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
CLEAN_PATH = REPO_ROOT / "dataset" / "clean_hotel_reviews_practice.csv"

if not CLEAN_PATH.exists():
    raise SystemExit(
        "Clean data not found. Run data_processing_practice.py first."
    )

TEST_SIZE = 0.2
RANDOM_STATE = 7
LOWEST_SCORE = 2.5
HIGHEST_SCORE = 10.0


def make_pipeline(model, stop_words=None):
    """Every model uses the same TF-IDF settings unless stop_words is given."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words=stop_words)),
        ("model", model),
    ])


def short(text, limit=170):
    """One-line review excerpt for readable console output."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --------------------------------
# 2) Load the cleaned data and split it
# --------------------------------
df = pd.read_csv(CLEAN_PATH)

print("\n=== 2) LOAD THE CLEANED DATA AND SPLIT IT ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", int(df["text"].isna().sum()),
      "| Duplicate text:", int(df["text"].duplicated().sum()))

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["score"], test_size=TEST_SIZE, random_state=RANDOM_STATE
)

print("Split settings: test_size =", TEST_SIZE, "| random_state =", RANDOM_STATE)
print("Training reviews:", len(X_train), "| mean score:", round(y_train.mean(), 4))
print("Test reviews:    ", len(X_test), "| mean score:", round(y_test.mean(), 4))
print("Test score range:", y_test.min(), "to", y_test.max())
print("No stratify: the target is a continuous score, not a class label, so")
print("there are no class proportions to preserve (stratify needs classes).")

# --------------------------------
# 3) Two baselines: training mean and training median
# --------------------------------
mean_prediction = np.full(len(y_test), y_train.mean())
median_prediction = np.full(len(y_test), y_train.median())

print("\n=== 3) BASELINES: ALWAYS PREDICT THE TRAINING MEAN OR MEDIAN ===")
print("Training mean:", round(y_train.mean(), 4), "| training median:", y_train.median())
for name, predictions in [("Mean baseline", mean_prediction), ("Median baseline", median_prediction)]:
    print(f"{name}: MAE = {mean_absolute_error(y_test, predictions):.4f}"
          f" | RMSE = {root_mean_squared_error(y_test, predictions):.4f}"
          f" | R2 = {r2_score(y_test, predictions):.4f}")
print("The median baseline has the lower MAE because the median minimizes")
print("absolute error; the mean minimizes squared error, so it fits RMSE better.")

# --------------------------------
# 4) Five pipelines on the same split
# --------------------------------
print("\n=== 4) TRAIN THE FIVE PIPELINES ===")
models = {
    "1 LinearRegression": make_pipeline(LinearRegression()),
    "2 Ridge alpha=0.1": make_pipeline(Ridge(alpha=0.1)),
    "3 Ridge alpha=1": make_pipeline(Ridge(alpha=1)),
    "4 Ridge alpha=10": make_pipeline(Ridge(alpha=10)),
    "5 Ridge alpha=1 + stopwords": make_pipeline(Ridge(alpha=1), stop_words="english"),
}

results = {}
for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    train_predictions = pipeline.predict(X_train)
    test_predictions = pipeline.predict(X_test)
    vocabulary_size = len(pipeline.named_steps["tfidf"].vocabulary_)
    results[name] = {
        "train_mae": mean_absolute_error(y_train, train_predictions),
        "test_mae": mean_absolute_error(y_test, test_predictions),
        "test_rmse": root_mean_squared_error(y_test, test_predictions),
        "test_r2": r2_score(y_test, test_predictions),
        "vocabulary": vocabulary_size,
    }
    print(f"\n{name} (vocabulary: {vocabulary_size:,} terms)")
    print(f"  Training MAE: {results[name]['train_mae']:.4f}")
    print(f"  Test MAE:     {results[name]['test_mae']:.4f}")
    print(f"  Test RMSE:    {results[name]['test_rmse']:.4f}")
    print(f"  Test R2:      {results[name]['test_r2']:.4f}")
    print(f"  Lowest / highest raw test prediction: "
          f"{test_predictions.min():.2f} / {test_predictions.max():.2f}")

ridge_model = models["3 Ridge alpha=1"]
stopword_model = models["5 Ridge alpha=1 + stopwords"]
ridge_predictions = ridge_model.predict(X_test)

# --------------------------------
# 5) Comparison table
# --------------------------------
print("\n=== 5) COMPARISON TABLE (same split for every model) ===")
table = pd.DataFrame(
    {
        "Train MAE": {name: round(row["train_mae"], 4) for name, row in results.items()},
        "Test MAE": {name: round(row["test_mae"], 4) for name, row in results.items()},
        "Test RMSE": {name: round(row["test_rmse"], 4) for name, row in results.items()},
        "Test R2": {name: round(row["test_r2"], 4) for name, row in results.items()},
        "Gap test-train": {
            name: round(row["test_mae"] - row["train_mae"], 4) for name, row in results.items()
        },
    }
)
print(table.to_string())
print("\nBest test MAE:", table["Test MAE"].idxmin())
print("Largest train/test gap (overfitting):", table["Gap test-train"].idxmax())

# --------------------------------
# 6) MAE and RMSE by hand on the first five test reviews
# --------------------------------
print("\n=== 6) MAE AND RMSE BY HAND (FIRST FIVE TEST REVIEWS, MODEL 3) ===")
five_true = y_test.iloc[:5].to_numpy()
five_predicted = ridge_predictions[:5]
errors = five_predicted - five_true
absolute_errors = np.abs(errors)
squared_errors = errors ** 2

print("  # |  True | Predicted | Error (pred-true) | |Error| | Error^2")
for i, (true, predicted, error, absolute, squared) in enumerate(
    zip(five_true, five_predicted, errors, absolute_errors, squared_errors), start=1
):
    print(f"  {i} | {true:5.1f} | {predicted:9.4f} | {error:17.4f} | {absolute:6.4f} | {squared:8.4f}")

print("\nAbsolute errors:", np.round(absolute_errors, 4).tolist())
print("Sum of absolute errors:", round(absolute_errors.sum(), 4))
hand_mae = absolute_errors.sum() / 5
print(f"MAE = {absolute_errors.sum():.4f} / 5 = {hand_mae:.4f}")
print("\nSquared errors:", np.round(squared_errors, 4).tolist())
print("Sum of squared errors:", round(squared_errors.sum(), 4))
hand_rmse = np.sqrt(squared_errors.sum() / 5)
print(f"RMSE = sqrt({squared_errors.sum():.4f} / 5) = sqrt({squared_errors.mean():.4f}) = {hand_rmse:.4f}")

sklearn_mae = mean_absolute_error(five_true, five_predicted)
sklearn_rmse = root_mean_squared_error(five_true, five_predicted)
print(f"\nsklearn mean_absolute_error:     {sklearn_mae:.4f}")
print(f"sklearn root_mean_squared_error: {sklearn_rmse:.4f}")
print("Hand MAE matches sklearn:", bool(np.isclose(hand_mae, sklearn_mae)))
print("Hand RMSE matches sklearn:", bool(np.isclose(hand_rmse, sklearn_rmse)))

# --------------------------------
# 7) Keep predictions on the 2.5-10 scale
# --------------------------------
print("\n=== 7) CLIP MODEL 3 PREDICTIONS TO THE 2.5-10 SCALE ===")
print("Lowest raw test prediction: ", round(ridge_predictions.min(), 4))
print("Highest raw test prediction:", round(ridge_predictions.max(), 4))
print("Predictions below 2.5:", int((ridge_predictions < LOWEST_SCORE).sum()))
print("Predictions above 10: ", int((ridge_predictions > HIGHEST_SCORE).sum()))

clipped_predictions = np.clip(ridge_predictions, LOWEST_SCORE, HIGHEST_SCORE)
print(f"\nBefore clipping: MAE = {mean_absolute_error(y_test, ridge_predictions):.4f}"
      f" | RMSE = {root_mean_squared_error(y_test, ridge_predictions):.4f}"
      f" | R2 = {r2_score(y_test, ridge_predictions):.4f}")
print(f"After clipping:  MAE = {mean_absolute_error(y_test, clipped_predictions):.4f}"
      f" | RMSE = {root_mean_squared_error(y_test, clipped_predictions):.4f}"
      f" | R2 = {r2_score(y_test, clipped_predictions):.4f}")
within_one = (np.abs(clipped_predictions - y_test.to_numpy()) <= 1).mean()
print(f"Clipped predictions within 1 point of the true score: {within_one * 100:.2f}%")

# --------------------------------
# 8) Negation: model 3 (stopwords kept) vs model 5 (stopwords removed)
# --------------------------------
print("\n=== 8) NEGATION: MODEL 3 vs MODEL 5 ===")
negated_reviews = [
    "the breakfast was not good",
    "the room was not clean and the bathroom was not nice",
    "the staff were not helpful and the wifi did not work",
]
for review in negated_reviews:
    kept = ridge_model.predict([review])[0]
    removed = stopword_model.predict([review])[0]
    print(f"Review: {review}")
    print(f"  Model 3 (stopwords kept):    {kept:.4f}")
    print(f"  Model 5 (stopwords removed): {removed:.4f}")
    print(f"  Difference (model 5 - model 3): {removed - kept:+.4f}")
print("\nThe English stopword list contains 'not', 'no', 'did' and 'was', so")
print("model 5 reads 'not good' as 'good' and loses the words that flip polarity.")

# --------------------------------
# 9) What model 3 learned
# --------------------------------
print("\n=== 9) WHAT MODEL 3 LEARNED ===")
feature_names = ridge_model.named_steps["tfidf"].get_feature_names_out()
weights = ridge_model.named_steps["model"].coef_
single_words = np.array([" " not in term for term in feature_names])
phrases = ~single_words


def print_top_terms(mask, label, count):
    """Print the strongest negative and positive weights for a feature subset."""
    indices = np.flatnonzero(mask)
    ordered = indices[np.argsort(weights[indices])]
    print(f"\n{label} - {count} most negative weights:")
    for index in ordered[:count]:
        print(f"  {feature_names[index]:25s} {weights[index]:+.4f}")
    print(f"{label} - {count} largest positive weights:")
    for index in ordered[-count:][::-1]:
        print(f"  {feature_names[index]:25s} {weights[index]:+.4f}")


print_top_terms(single_words, "Single words", 10)
print_top_terms(phrases, "Two-word phrases", 5)

# A word whose weight looks wrong until its context is inspected.
surprising_word = "fault"
print(f"\nSurprising word: '{surprising_word}'")
word_pattern = re.compile(rf"\b{re.escape(surprising_word)}\b", re.IGNORECASE)
matches = [(index, text) for index, text in X_train.items() if word_pattern.search(str(text))]
print("Training reviews containing it:", len(matches))
print("Mean score of those reviews:",
      round(float(np.mean([y_train.loc[index] for index, _ in matches])), 4),
      "| overall training mean:", round(y_train.mean(), 4))
for index, text in matches[:3]:
    print(f"  - score {y_train.loc[index]}: {short(text)}")
print("The word is usually part of 'couldn't fault ...' or 'nothing to fault',")
print("so the model associates it with very high scores, not with complaints.")

# --------------------------------
# 10) Error analysis with clipped model 3 predictions
# --------------------------------
print("\n=== 10) ERROR ANALYSIS (MODEL 3, CLIPPED) ===")
analysis = pd.DataFrame({
    "text": X_test.to_numpy(),
    "true": y_test.to_numpy(),
    "predicted": clipped_predictions,
})
analysis["error"] = analysis["predicted"] - analysis["true"]
analysis["score_band"] = analysis["true"].round()

bands = analysis.groupby("score_band").agg(
    reviews=("true", "size"),
    mean_true=("true", "mean"),
    mean_predicted=("predicted", "mean"),
    mean_error=("error", "mean"),
).round(3)
print("Average clipped prediction for each true score band (true score rounded):")
print(bands.to_string())

print("\nFive biggest overestimates (predicted much higher than the true score):")
for _, row in analysis.sort_values("error", ascending=False).head(5).iterrows():
    print(f"  true {row['true']:4.1f} | predicted {row['predicted']:5.2f} "
          f"| error {row['error']:+5.2f} | {short(row['text'])}")

print("\nFive biggest underestimates (predicted much lower than the true score):")
for _, row in analysis.sort_values("error").head(5).iterrows():
    print(f"  true {row['true']:4.1f} | predicted {row['predicted']:5.2f} "
          f"| error {row['error']:+5.2f} | {short(row['text'])}")

print("\nMean absolute error for low scores (true <= 5):",
      round(analysis.loc[analysis["true"] <= 5, "error"].abs().mean(), 4))
print("Mean absolute error for high scores (true >= 9):",
      round(analysis.loc[analysis["true"] >= 9, "error"].abs().mean(), 4))

# --------------------------------
# 11) Five new reviews of my own
# --------------------------------
print("\n=== 11) NEW REVIEWS (MODEL 3, CLIPPED) ===")
new_reviews = [
    ("positive", "The room was spacious and quiet, the bed was extremely comfortable "
                 "and the staff went out of their way to help us with our luggage."),
    ("positive", "Excellent location right next to the metro, a delicious breakfast "
                 "and spotless rooms. I would definitely stay here again."),
    ("negative", "The bathroom was filthy, the air conditioning was broken and nobody "
                 "at reception apologized for the noise that went on all night."),
    ("negative", "A tiny dark room with a stained carpet and a terrible smell. "
                 "The wifi never worked and the breakfast was cold."),
    ("mixed", "The staff were friendly and the location was perfect, but the room "
              "was small and the street noise kept me awake most of the night."),
]
for kind, review in new_reviews:
    raw_prediction = ridge_model.predict([review])[0]
    clipped_prediction = float(np.clip(raw_prediction, LOWEST_SCORE, HIGHEST_SCORE))
    print(f"\n[{kind}] {review}")
    print(f"  raw prediction {raw_prediction:.4f} -> clipped prediction {clipped_prediction:.4f}")

print("\nDone. All results come from this script and data_processing_practice.py.")
