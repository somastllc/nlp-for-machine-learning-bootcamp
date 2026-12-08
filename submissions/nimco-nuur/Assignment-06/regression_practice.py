# Assignment 6 — Sentiment Analysis
# Project: Predict a hotel review's score (2.5-10) from its text using TF-IDF + Regression.
#


import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATA_PATH = "dataset/clean_hotel_reviews_practice.csv"
RANDOM_STATE = 7
LOWEST_SCORE = 2.5
HIGHEST_SCORE = 10


# --------------------------------
# 1) Load the clean dataset
# One row = one hotel review with a score between 2.5 and 10.
# --------------------------------

df = pd.read_csv(DATA_PATH)

print("\n=== 1) LOAD THE CLEAN DATASET ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Missing scores:", df["score"].isna().sum())
print("Duplicate reviews:", df["text"].duplicated().sum())
print("Median words per review:", df["text"].str.split().str.len().median())


# --------------------------------
# 2) Train/test split
# 80% training data and 20% test data.
# random_state=7 makes the split reproducible.
# No stratify: the target is a numerical score, not a class.
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["score"],
    test_size=0.2,
    random_state=RANDOM_STATE
)

print("\n=== 2) TRAIN/TEST SPLIT ===")
print("Total reviews:", len(df))
print("Training reviews:", len(X_train), "| Mean score:", round(y_train.mean(), 2))
print("Test reviews:", len(X_test), "| Mean score:", round(y_test.mean(), 2))
print("Training size:", len(X_train))
print("Test size:", len(X_test))


# --------------------------------
# 3) Baseline models
# Baseline Mean: always predicts the training mean.
# Baseline Median: always predicts the training median.
#
# MAE = Mean Absolute Error.
# RMSE = Root Mean Squared Error.
# Lower values mean better predictions.
# --------------------------------

mean_predictions = np.full(len(y_test), y_train.mean())
median_predictions = np.full(len(y_test), y_train.median())

mean_mae = mean_absolute_error(y_test, mean_predictions)
mean_rmse = np.sqrt(mean_squared_error(y_test, mean_predictions))

median_mae = mean_absolute_error(y_test, median_predictions)
median_rmse = np.sqrt(mean_squared_error(y_test, median_predictions))

print("\n=== 3) BASELINE: MEAN AND MEDIAN ===")

print("Mean baseline prediction:", round(y_train.mean(), 2))
print("  MAE :", round(mean_mae, 3))
print("  RMSE:", round(mean_rmse, 3))

print("\nMedian baseline prediction:", round(y_train.median(), 2))
print("  MAE :", round(median_mae, 3))
print("  RMSE:", round(median_rmse, 3))

if mean_mae < median_mae:
    print("\nMean baseline has the lower MAE.")
else:
    print("\nMedian baseline has the lower MAE.")


# --------------------------------
# 4) TF-IDF + Regression Models
#
# TF-IDF converts review text into numerical features.
# ngram_range=(1, 2): single words and two-word phrases.
# min_df=2: ignore words appearing in only one document.
#
# Model 1: Linear Regression
# Model 2: Ridge alpha=0.1
# Model 3: Ridge alpha=1
# Model 4: Ridge alpha=10
# Model 5: Ridge alpha=1 with English stopwords
# --------------------------------

models = {
    "Linear Regression": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("model", LinearRegression())
    ]),

    "Ridge alpha=0.1": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("model", Ridge(alpha=0.1))
    ]),

    "Ridge alpha=1": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("model", Ridge(alpha=1))
    ]),

    "Ridge alpha=10": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("model", Ridge(alpha=10))
    ]),

    "Ridge alpha=1 + Stopwords": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english"
        )),
        ("model", Ridge(alpha=1))
    ])
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_mae = mean_absolute_error(y_train, train_predictions)
    test_mae = mean_absolute_error(y_test, test_predictions)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
    test_r2 = r2_score(y_test, test_predictions)

    results.append({
        "Model": name,
        "Train MAE": train_mae,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test R2": test_r2
    })

    print(f"\n=== 4) {name} ===")
    print("Training MAE:", round(train_mae, 3))
    print("Test MAE    :", round(test_mae, 3))
    print("Test RMSE   :", round(test_rmse, 3))
    print("Test R²     :", round(test_r2, 3))


# --------------------------------
# 5) Compare the models
# Compare training and test errors.
# A large difference may indicate overfitting.
# --------------------------------

results_df = pd.DataFrame(results)

print("\n=== 5) MODEL COMPARISON ===")
print(results_df.round(3).to_string(index=False))

best_model_name = results_df.loc[results_df["Test MAE"].idxmin(), "Model"]

print("\nModel with the lowest Test MAE:", best_model_name)

results_df["Overfit Gap"] = results_df["Test MAE"] - results_df["Train MAE"]

print("\nOverfit Gap (Test MAE - Train MAE):")
print(results_df[["Model", "Overfit Gap"]].round(3).to_string(index=False))

print("""
Note:
Choosing alpha using the test set can cause data leakage in model selection.
A better approach is to use a validation set or cross-validation.
""")


# --------------------------------
# 6) Manual MAE and RMSE calculation
# Use Model 3: Ridge alpha=1.
# Calculate errors for the first five test reviews.
# --------------------------------

model3 = models["Ridge alpha=1"]

model3_predictions = model3.predict(X_test)

y_test_array = y_test.to_numpy()

print("\n=== 6) MANUAL MAE AND RMSE CALCULATION ===")

manual_errors = []
manual_squared_errors = []

for i in range(5):

    actual = y_test_array[i]
    predicted = model3_predictions[i]

    absolute_error = abs(actual - predicted)
    squared_error = (actual - predicted) ** 2

    manual_errors.append(absolute_error)
    manual_squared_errors.append(squared_error)

    print(f"\nReview {i + 1}")
    print("Actual score:", round(actual, 2))
    print("Predicted score:", round(predicted, 2))
    print("Absolute error:", round(absolute_error, 3))
    print("Squared error:", round(squared_error, 3))

manual_mae = np.mean(manual_errors)
manual_rmse = np.sqrt(np.mean(manual_squared_errors))

print("\nManual MAE:", round(manual_mae, 3))
print("Manual RMSE:", round(manual_rmse, 3))

print("\nMAE using sklearn:",
      round(mean_absolute_error(y_test_array[:5], model3_predictions[:5]), 3))

print("RMSE using sklearn:",
      round(np.sqrt(mean_squared_error(
          y_test_array[:5], model3_predictions[:5]
      )), 3))


# --------------------------------
# 7) Keep predictions on the score scale
# Regression predictions may be outside the 2.5-10 range.
# np.clip keeps them within the valid score range.
# --------------------------------

clipped_predictions = np.clip(
    model3_predictions,
    LOWEST_SCORE,
    HIGHEST_SCORE
)

clipped_mae = mean_absolute_error(y_test, clipped_predictions)
clipped_rmse = np.sqrt(mean_squared_error(y_test, clipped_predictions))
clipped_r2 = r2_score(y_test, clipped_predictions)

within_one_point = (
    abs(clipped_predictions - y_test_array) <= 1
).mean() * 100

print("\n=== 7) CLIPPING PREDICTIONS TO 2.5-10 ===")

print("Lowest raw prediction:", round(model3_predictions.min(), 2))
print("Highest raw prediction:", round(model3_predictions.max(), 2))

print("Clipped MAE :", round(clipped_mae, 3))
print("Clipped RMSE:", round(clipped_rmse, 3))
print("Clipped R²  :", round(clipped_r2, 3))

print("Predictions within 1 point of the true score:",
      round(within_one_point, 1), "%")


# --------------------------------
# 8) Negation: stopwords vs keeping stopwords
# English stopwords may remove words such as "not" and "no".
# Negation can change the sentiment of a review.
# Compare Model 3 and Model 5.
# --------------------------------

model5 = models["Ridge alpha=1 + Stopwords"]

model5_predictions = np.clip(
    model5.predict(X_test),
    LOWEST_SCORE,
    HIGHEST_SCORE
)

print("\n=== 8) NEGATION AND STOPWORDS ===")

print("Stopwords kept:")
print("  MAE :", round(clipped_mae, 3))
print("  RMSE:", round(clipped_rmse, 3))

print("\nStopwords removed:")
print("  MAE :", round(mean_absolute_error(y_test, model5_predictions), 3))
print("  RMSE:", round(np.sqrt(mean_squared_error(
    y_test, model5_predictions
)), 3))

negated_reviews = [
    "The breakfast was not good.",
    "The room was not clean.",
    "The staff were not friendly."
]

for review in negated_reviews:

    prediction_model3 = np.clip(
        model3.predict([review])[0],
        LOWEST_SCORE,
        HIGHEST_SCORE
    )

    prediction_model5 = np.clip(
        model5.predict([review])[0],
        LOWEST_SCORE,
        HIGHEST_SCORE
    )

    print("\nReview:", review)
    print("Model 3 (stopwords kept):", round(prediction_model3, 2))
    print("Model 5 (stopwords removed):", round(prediction_model5, 2))


# --------------------------------
# 9) What the model learned
# Ridge assigns coefficients to words and phrases.
# Negative coefficients lower the predicted score.
# Positive coefficients raise the predicted score.
# --------------------------------

feature_names = model3.named_steps["tfidf"].get_feature_names_out()
coefficients = model3.named_steps["model"].coef_

coefficient_order = coefficients.argsort()

top_negative = feature_names[coefficient_order[:10]]
top_positive = feature_names[coefficient_order[-10:][::-1]]

print("\n=== 9) WHAT THE MODEL LEARNED ===")

print("\nTop 10 words/phrases that lower the score:")
print(top_negative.tolist())

print("\nTop 10 words/phrases that raise the score:")
print(top_positive.tolist())


# --------------------------------
# Choose a surprising word and show training reviews containing it.
# This helps understand how the word is used in context.
# --------------------------------

surprising_word = "small"

if surprising_word in model3.named_steps["tfidf"].vocabulary_:

    matching_reviews = X_train[
        X_train.str.contains(surprising_word, case=False, regex=False)
    ]

    print(f"\nTraining reviews containing '{surprising_word}':")

    for review in matching_reviews.head(3):
        print("-", review)

else:
    print("\nThe selected surprising word was not found in the vocabulary.")


# --------------------------------
# 10) Error analysis
# Compare predicted scores with true scores.
# Positive error = overestimate.
# Negative error = underestimate.
# --------------------------------

error_results = pd.DataFrame({
    "text": X_test.to_numpy(),
    "true_score": y_test_array,
    "predicted_score": clipped_predictions
})

error_results["error"] = (
    error_results["predicted_score"] - error_results["true_score"]
)

error_results["score_band"] = error_results["true_score"].round()

print("\n=== 10) ERROR ANALYSIS ===")

print("\nAverage prediction for each rounded true score:")
print(
    error_results.groupby("score_band")["predicted_score"]
    .mean()
    .round(2)
)

print("\nFive biggest overestimates:")

for _, row in error_results.sort_values(
    "error", ascending=False
).head(5).iterrows():

    print(
        "\nTrue score:", round(row["true_score"], 2),
        "| Predicted:", round(row["predicted_score"], 2),
        "| Error:", round(row["error"], 2)
    )

    print("Review:", row["text"][:300])


print("\nFive biggest underestimates:")

for _, row in error_results.sort_values(
    "error", ascending=True
).head(5).iterrows():

    print(
        "\nTrue score:", round(row["true_score"], 2),
        "| Predicted:", round(row["predicted_score"], 2),
        "| Error:", round(row["error"], 2)
    )

    print("Review:", row["text"][:300])


# --------------------------------
# 11) Predict new reviews
# Create five new reviews:
# 2 positive, 2 negative, and 1 mixed review.
# Model 3 predictions are clipped to the 2.5-10 scale.
# --------------------------------

new_reviews = [
    # Positive reviews
    "The hotel was wonderful, the room was clean and the staff were friendly.",
    "Excellent location, comfortable bed and delicious breakfast.",

    # Negative reviews
    "The room was dirty, the staff were rude and the service was terrible.",
    "The hotel was noisy, the bed was uncomfortable and the breakfast was bad.",

    # Mixed review
    "The location was excellent but the room was small and the wifi was poor."
]

print("\n=== 11) NEW REVIEWS ===")

for review in new_reviews:

    predicted_score = np.clip(
        model3.predict([review])[0],
        LOWEST_SCORE,
        HIGHEST_SCORE
    )

    print("\nPredicted score:", round(predicted_score, 2))
    print("Review:", review)


# --------------------------------
# END OF ASSIGNMENT 6
# --------------------------------

print("\n=== ASSIGNMENT 6 COMPLETED ===")