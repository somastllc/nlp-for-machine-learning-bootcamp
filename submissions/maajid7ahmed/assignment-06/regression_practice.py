
# Assignment 6 - Sentiment Analysis
# Regression Practice

import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = "dataset/clean_hotel_reviews_practice.csv"

print("=" * 75)
print("ASSIGNMENT 6 - SENTIMENT ANALYSIS USING REGRESSION")
print("=" * 75)

# ---------------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------------

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["text", "score"]).copy()
df["text"] = df["text"].astype(str)
df["score"] = pd.to_numeric(df["score"], errors="coerce")
df = df.dropna(subset=["score"])

X = df["text"]
y = df["score"]

print("\n1. DATASET INFORMATION")
print("-" * 75)
print("Total reviews:", len(df))
print("Average review score:", round(y.mean(), 4))
print("Median review score:", round(y.median(), 4))
print("Minimum score:", y.min())
print("Maximum score:", y.max())

# ---------------------------------------------------------
# 2. TRAIN AND TEST SPLIT
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7
)

print("\n2. TRAINING AND TEST DATA")
print("-" * 75)
print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))
print("Test size: 20%")
print("Random state: 7")

# ---------------------------------------------------------
# 3. BASELINE MODELS
# ---------------------------------------------------------

mean_prediction = np.full(len(y_test), y_train.mean())
median_prediction = np.full(len(y_test), y_train.median())

mean_baseline_mae = mean_absolute_error(
    y_test, mean_prediction
)

median_baseline_mae = mean_absolute_error(
    y_test, median_prediction
)

print("\n3. BASELINE MODELS")
print("-" * 75)
print("Mean baseline prediction:", round(y_train.mean(), 4))
print("Mean baseline MAE:", round(mean_baseline_mae, 4))
print("Median baseline prediction:", round(y_train.median(), 4))
print("Median baseline MAE:", round(median_baseline_mae, 4))

# ---------------------------------------------------------
# 4. CREATE FIVE TF-IDF REGRESSION MODELS
# ---------------------------------------------------------

models = {
    "Model 1 - Linear Regression": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regressor", LinearRegression())
    ]),

    "Model 2 - Ridge Alpha 0.1": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regressor", Ridge(alpha=0.1))
    ]),

    "Model 3 - Ridge Alpha 1": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regressor", Ridge(alpha=1))
    ]),

    "Model 4 - Ridge Alpha 10": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regressor", Ridge(alpha=10))
    ]),

    "Model 5 - Ridge Alpha 1 Without Stop Words": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english"
        )),
        ("regressor", Ridge(alpha=1))
    ])
}

# ---------------------------------------------------------
# 5. TRAIN AND EVALUATE MODELS
# ---------------------------------------------------------

results = {}

print("\n4. MODEL TRAINING AND EVALUATION")
print("-" * 75)

for name, model in models.items():

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_mae = mean_absolute_error(
        y_train, train_predictions
    )

    test_mae = mean_absolute_error(
        y_test, test_predictions
    )

    test_rmse = np.sqrt(
        mean_squared_error(y_test, test_predictions)
    )

    test_r2 = r2_score(
        y_test, test_predictions
    )

    results[name] = {
        "Train MAE": train_mae,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test R2": test_r2
    }

    print(f"\n{name}")
    print("Training MAE:", round(train_mae, 4))
    print("Testing MAE:", round(test_mae, 4))
    print("Testing RMSE:", round(test_rmse, 4))
    print("Testing R2:", round(test_r2, 4))

# ---------------------------------------------------------
# 6. COMPARE ALL MODELS
# ---------------------------------------------------------

results_df = pd.DataFrame(results).T

print("\n5. MODEL COMPARISON TABLE")
print("-" * 75)
print(results_df.round(4).to_string())

print("\nBaseline MAE comparison:")
print("Mean baseline:", round(mean_baseline_mae, 4))
print("Median baseline:", round(median_baseline_mae, 4))

best_model_name = results_df["Test MAE"].idxmin()

print("\nBest model based on test MAE:")
print(best_model_name)

# ---------------------------------------------------------
# 7. MANUAL MAE AND RMSE CALCULATION
# ---------------------------------------------------------

model3 = models["Model 3 - Ridge Alpha 1"]

predictions = model3.predict(X_test)

manual_df = pd.DataFrame({
    "Actual": y_test.iloc[:5].values,
    "Predicted": predictions[:5]
})

manual_df["Error"] = (
    manual_df["Actual"] - manual_df["Predicted"]
)

manual_df["Absolute Error"] = manual_df["Error"].abs()
manual_df["Squared Error"] = manual_df["Error"] ** 2

manual_mae = manual_df["Absolute Error"].mean()
manual_rmse = np.sqrt(manual_df["Squared Error"].mean())

print("\n6. MANUAL MAE AND RMSE CALCULATION")
print("-" * 75)
print(manual_df.round(4).to_string(index=False))

print("\nManual MAE:", round(manual_mae, 4))
print("Manual RMSE:", round(manual_rmse, 4))

print(
    "Sklearn MAE for these five:",
    round(mean_absolute_error(
        manual_df["Actual"],
        manual_df["Predicted"]
    ), 4)
)

print(
    "Sklearn RMSE for these five:",
    round(np.sqrt(mean_squared_error(
        manual_df["Actual"],
        manual_df["Predicted"]
    )), 4)
)

# ---------------------------------------------------------
# 8. CLIP PREDICTIONS TO VALID SCORE RANGE
# ---------------------------------------------------------

raw_predictions = model3.predict(X_test)

clipped_predictions = np.clip(
    raw_predictions,
    2.5,
    10
)

print("\n7. PREDICTION CLIPPING")
print("-" * 75)
print("Raw minimum prediction:", round(raw_predictions.min(), 4))
print("Raw maximum prediction:", round(raw_predictions.max(), 4))
print("Clipped minimum:", round(clipped_predictions.min(), 4))
print("Clipped maximum:", round(clipped_predictions.max(), 4))

print(
    "Raw prediction MAE:",
    round(mean_absolute_error(y_test, raw_predictions), 4)
)

print(
    "Clipped prediction MAE:",
    round(mean_absolute_error(y_test, clipped_predictions), 4)
)

print(
    "Raw prediction RMSE:",
    round(np.sqrt(mean_squared_error(y_test, raw_predictions)), 4)
)

print(
    "Clipped prediction RMSE:",
    round(np.sqrt(mean_squared_error(y_test, clipped_predictions)), 4)
)

within_one = (
    np.abs(y_test.values - clipped_predictions) <= 1
).mean() * 100

print(
    "Predictions within one point of actual score:",
    round(within_one, 2),
    "%"
)

# ---------------------------------------------------------
# 9. NEGATION ANALYSIS
# ---------------------------------------------------------

negation_reviews = [
    "The breakfast was not good and the coffee was cold.",
    "The room was not clean and the bathroom smelled bad.",
    "The staff were not helpful, but the hotel location was excellent."
]

print("\n8. NEGATION ANALYSIS")
print("-" * 75)

model5 = models["Model 5 - Ridge Alpha 1 Without Stop Words"]

for review in negation_reviews:

    prediction_model3 = model3.predict([review])[0]
    prediction_model5 = model5.predict([review])[0]

    print("\nReview:", review)
    print(
        "Model 3 prediction:",
        round(np.clip(prediction_model3, 2.5, 10), 4)
    )
    print(
        "Model 5 prediction:",
        round(np.clip(prediction_model5, 2.5, 10), 4)
    )

# ---------------------------------------------------------
# 10. COEFFICIENT ANALYSIS
# ---------------------------------------------------------

vectorizer = model3.named_steps["tfidf"]
regressor = model3.named_steps["regressor"]

feature_names = vectorizer.get_feature_names_out()
coefficients = regressor.coef_

coefficient_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

coefficient_df = coefficient_df.sort_values(
    "Coefficient"
)

print("\n9. MOST NEGATIVE FEATURES")
print("-" * 75)
print(
    coefficient_df.head(10).round(4).to_string(index=False)
)

print("\n10. MOST POSITIVE FEATURES")
print("-" * 75)
print(
    coefficient_df.tail(10).sort_values(
        "Coefficient",
        ascending=False
    ).round(4).to_string(index=False)
)

# ---------------------------------------------------------
# 11. INSPECT A SURPRISING FEATURE
# ---------------------------------------------------------

print("\n11. INSPECTING A SURPRISING FEATURE")
print("-" * 75)

training_text = X_train.reset_index(drop=True)

# Select the strongest negative and positive features
candidate_features = pd.concat([
    coefficient_df.head(30),
    coefficient_df.tail(30)
]).drop_duplicates(subset=["Feature"])

inspected = False

for _, row in candidate_features.iterrows():

    feature = row["Feature"]

    # Inspect only single-word features
    if " " in feature:
        continue

    pattern = re.compile(
        r"\b" + re.escape(feature) + r"\b",
        flags=re.IGNORECASE
    )

    matching_reviews = training_text[
        training_text.str.contains(pattern, na=False)
    ]

    if len(matching_reviews) >= 3:

        print("Selected feature:", feature)
        print("Coefficient:", round(row["Coefficient"], 4))
        print("Training review count:", len(matching_reviews))
        print("\nExample training reviews:")

        for review in matching_reviews.head(3):
            print("-", review[:300])

        inspected = True
        break

if not inspected:
    print("No suitable feature with three matching training reviews found.")

# ---------------------------------------------------------
# 12. SCORE BAND ERROR ANALYSIS
# ---------------------------------------------------------

error_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": clipped_predictions
})

error_df["Error"] = (
    error_df["Predicted"] - error_df["Actual"]
)

error_df["Absolute Error"] = error_df["Error"].abs()

error_df["Score Band"] = pd.cut(
    error_df["Actual"],
    bins=[0, 5, 7, 8.5, 10.01],
    labels=[
        "Low (up to 5)",
        "Medium (5 to 7)",
        "Good (7 to 8.5)",
        "High (8.5 to 10)"
    ],
    include_lowest=True
)

print("\n12. ERROR BY ACTUAL SCORE BAND")
print("-" * 75)

band_summary = error_df.groupby(
    "Score Band",
    observed=False
).agg(
    Review_Count=("Actual", "count"),
    MAE=("Absolute Error", "mean")
)

print(band_summary.round(4).to_string())

# ---------------------------------------------------------
# 13. FIVE BIGGEST OVER-ESTIMATES
# ---------------------------------------------------------

print("\n13. FIVE BIGGEST OVER-ESTIMATES")
print("-" * 75)

overestimates = error_df.sort_values(
    "Error",
    ascending=False
).head(5)

print(overestimates.round(4).to_string(index=False))

# ---------------------------------------------------------
# 14. FIVE BIGGEST UNDER-ESTIMATES
# ---------------------------------------------------------

print("\n14. FIVE BIGGEST UNDER-ESTIMATES")
print("-" * 75)

underestimates = error_df.sort_values(
    "Error",
    ascending=True
).head(5)

print(underestimates.round(4).to_string(index=False))

# ---------------------------------------------------------
# 15. PREDICT FIVE NEW REVIEWS
# ---------------------------------------------------------

new_reviews = [
    "The hotel was excellent, the staff were friendly and the room was very clean.",
    "I enjoyed my stay because the breakfast was delicious and the location was perfect.",
    "The room was dirty, the bed was uncomfortable and the staff were unfriendly.",
    "The internet was terrible, the bathroom was not clean and the service was disappointing.",
    "The hotel location was excellent, but the room was small and the breakfast was expensive."
]

new_predictions = model3.predict(new_reviews)
new_predictions = np.clip(new_predictions, 2.5, 10)

new_results = pd.DataFrame({
    "Review": new_reviews,
    "Predicted Score": new_predictions
})

print("\n15. FIVE NEW REVIEW PREDICTIONS")
print("-" * 75)

for _, row in new_results.iterrows():
    print("\nReview:", row["Review"])
    print(
        "Predicted score:",
        round(row["Predicted Score"], 4)
    )

# ---------------------------------------------------------
# 16. FINISH
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("ASSIGNMENT 6 REGRESSION PRACTICE COMPLETED")
print("=" * 75)
