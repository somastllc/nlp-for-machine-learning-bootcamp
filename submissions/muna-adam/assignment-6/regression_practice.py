
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LinearRegression, Ridge

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

from sklearn.pipeline import Pipeline

print("\n========== REGRESSION PRACTICE ==========")


print("\n1. LOADING CLEANED DATASET")

df = pd.read_csv(
    "dataset/clean_hotel_reviews_practice.csv"
)

print("Dataset shape:", df.shape)
print(df.head())


print("\n2. SEPARATING FEATURES AND TARGET")

X = df["Review"]
y = df["Reviewer_Score"]

print("Number of reviews:", len(X))
print("Number of scores:", len(y))


print("\n3. TRAIN TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7
)

print("Training size:", len(X_train))
print("Testing size:", len(X_test))

print("Training mean score:", y_train.mean())
print("Testing mean score:", y_test.mean())


print("\n========== TASK 3: BASELINES ==========")

# Calculate training mean and median
train_mean = y_train.mean()
train_median = y_train.median()

print("Training Mean:", train_mean)
print("Training Median:", train_median)


# Mean baseline predictions
mean_predictions = np.full(len(y_test), train_mean)

mean_mae = mean_absolute_error(y_test, mean_predictions)
mean_rmse = root_mean_squared_error(y_test, mean_predictions)

print("\nMean Baseline")
print("MAE:", mean_mae)
print("RMSE:", mean_rmse)


# Median baseline predictions
median_predictions = np.full(len(y_test), train_median)

median_mae = mean_absolute_error(y_test, median_predictions)
median_rmse = root_mean_squared_error(y_test, median_predictions)

print("\nMedian Baseline")
print("MAE:", median_mae)
print("RMSE:", median_rmse)


print("\nBaseline Comparison")

print("Mean Baseline MAE:", mean_mae)
print("Median Baseline MAE:", median_mae)

if mean_mae < median_mae:
    print("Mean baseline has lower MAE.")
elif median_mae < mean_mae:
    print("Median baseline has lower MAE.")
else:
    print("Both baselines have equal MAE.")


print("\n========== TASK 4: FIVE PIPELINES ==========")

models = {
    "Model 1 - Linear Regression": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("regression", LinearRegression())
    ]),
    "Model 2 - Ridge alpha=0.1": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("regression", Ridge(alpha=0.1))
    ]),
    "Model 3 - Ridge alpha=1": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("regression", Ridge(alpha=1))
    ]),
    "Model 4 - Ridge alpha=10": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("regression", Ridge(alpha=10))
    ]),
    "Model 5 - Ridge with stop words": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english"
        )),
        ("regression", Ridge(alpha=1))
    ])
}


print("\n========== MODEL RESULTS ==========")

results = []

for name, model in models.items():

    # Train the model
    model.fit(X_train, y_train)

    # Predictions
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    # Training MAE
    train_mae = mean_absolute_error(
        y_train, train_predictions
    )

    # Testing metrics
    test_mae = mean_absolute_error(
        y_test, test_predictions
    )

    test_rmse = root_mean_squared_error(
        y_test, test_predictions
    )

    test_r2 = r2_score(
        y_test, test_predictions
    )

    results.append({
        "Model": name,
        "Training MAE": train_mae,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test R2": test_r2
    })

    print(f"\n{name}")
    print("Training MAE:", train_mae)
    print("Test MAE:", test_mae)
    print("Test RMSE:", test_rmse)
    print("Test R2:", test_r2)


print("\n========== COMPARISON TABLE ==========")

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))


print("\n========== TASK 6: METRICS BY HAND ==========")

# Get model 3
model_3 = models["Model 3 - Ridge alpha=1"]

# Predict test scores
predictions_3 = model_3.predict(X_test)

# First five actual and predicted values
actual = y_test.iloc[:5].to_numpy()
predicted = predictions_3[:5]

# Calculate errors
errors = actual - predicted

# Calculate absolute errors
absolute_errors = np.abs(errors)

# Calculate squared errors
squared_errors = errors ** 2

print("\nFirst five predictions:")

for i in range(5):
    print(f"\nReview {i + 1}")
    print("Actual:", actual[i])
    print("Predicted:", predicted[i])
    print("Error:", errors[i])
    print("Absolute Error:", absolute_errors[i])
    print("Squared Error:", squared_errors[i])

# Manual MAE and RMSE
manual_mae = np.mean(absolute_errors)
manual_rmse = np.sqrt(np.mean(squared_errors))

print("\nManual MAE:", manual_mae)
print("Manual RMSE:", manual_rmse)

# Verify with sklearn
print("\nSklearn MAE:",
      mean_absolute_error(actual, predicted))

print("Sklearn RMSE:",
      root_mean_squared_error(actual, predicted))



print("\n========== TASK 7: CLIP PREDICTIONS ==========")

# Original predictions from Model 3
predictions_3 = model_3.predict(X_test)

print("Original minimum prediction:", predictions_3.min())
print("Original maximum prediction:", predictions_3.max())

# Clip predictions between 2.5 and 10
clipped_predictions = np.clip(predictions_3, 2.5, 10)

print("Clipped minimum prediction:", clipped_predictions.min())
print("Clipped maximum prediction:", clipped_predictions.max())

# Evaluate original predictions
original_mae = mean_absolute_error(y_test, predictions_3)
original_rmse = root_mean_squared_error(y_test, predictions_3)
original_r2 = r2_score(y_test, predictions_3)

# Evaluate clipped predictions
clipped_mae = mean_absolute_error(y_test, clipped_predictions)
clipped_rmse = root_mean_squared_error(y_test, clipped_predictions)
clipped_r2 = r2_score(y_test, clipped_predictions)

print("\nOriginal Metrics:")
print("MAE:", original_mae)
print("RMSE:", original_rmse)
print("R2:", original_r2)

print("\nClipped Metrics:")
print("MAE:", clipped_mae)
print("RMSE:", clipped_rmse)
print("R2:", clipped_r2)

# Find predictions within 1 point of actual scores
results = pd.DataFrame({
    "Actual Score": y_test.to_numpy(),
    "Predicted Score": clipped_predictions
})

results["Absolute Error"] = abs(
    results["Actual Score"] - results["Predicted Score"]
)

within_one_point = results[results["Absolute Error"] <= 1]

print("\nPredictions within 1 point:")
print("Count:", len(within_one_point))
print(within_one_point.head(10).to_string(index=False))

print("\n========== TASK 8: NEGATION TEST ==========")

test_reviews = [
    "The hotel was good and the room was clean.",
    "The hotel was not good and the room was not clean.",
    "The hotel was excellent but the service was not good."
]

model_3 = models["Model 3 - Ridge alpha=1"]
model_5 = models["Model 5 - Ridge with stop words"]

predictions_model_3 = model_3.predict(test_reviews)
predictions_model_5 = model_5.predict(test_reviews)

for i, review in enumerate(test_reviews):
    print("\nReview:", review)
    print("Model 3 Prediction:", predictions_model_3[i])
    print("Model 5 Prediction:", predictions_model_5[i])


print("\n========== TASK 9: FEATURE COEFFICIENTS ==========")

# Get TF-IDF and Ridge model from Model 3
tfidf = model_3.named_steps["tfidf"]
ridge = model_3.named_steps["regression"]

# Get feature names and coefficients
feature_names = tfidf.get_feature_names_out()
coefficients = ridge.coef_

# Create a DataFrame
coef_df = pd.DataFrame({
    "Word": feature_names,
    "Coefficient": coefficients
})

# 10 most negative words
most_negative = coef_df.sort_values(
    by="Coefficient"
).head(10)

# 10 most positive words
most_positive = coef_df.sort_values(
    by="Coefficient",
    ascending=False
).head(10)

print("\n10 Most Negative Words:")
print(most_negative.to_string(index=False))

print("\n10 Most Positive Words:")
print(most_positive.to_string(index=False))

# Choose one surprising word
chosen_word = "clean"

print(f"\nReviews containing '{chosen_word}':")

matching_reviews = df[
    df["Review"].str.contains(
        chosen_word,
        case=False,
        na=False
    )
]

print(matching_reviews["Review"].head(3).to_string(index=False))

print("\nCoefficient for clean:")

print(
    coef_df[coef_df["Word"] == "clean"].to_string(index=False)
)

print("\n========== TASK 10: PREDICTION ERRORS ==========")

# Create a DataFrame
error_df = pd.DataFrame({
    "Review": X_test.values,
    "Actual Score": y_test.values,
    "Predicted Score": np.clip(
        model_3.predict(X_test), 2.5, 10
    )
})

# Calculate prediction error
error_df["Error"] = (
    error_df["Predicted Score"] - error_df["Actual Score"]
)

# Round actual scores into rating bands
error_df["Rating Band"] = error_df["Actual Score"].round()

# Average prediction by rating band
print("\nAverage Prediction by Rating Band:")

print(
    error_df.groupby("Rating Band")[
        ["Actual Score", "Predicted Score"]
    ].mean().to_string()
)

# 5 biggest overestimates
print("\n5 Biggest Overestimates:")

print(
    error_df.sort_values(
        by="Error", ascending=False
    )[["Actual Score", "Predicted Score", "Error", "Review"]]
    .head(5).to_string(index=False)
)

# 5 biggest underestimates
print("\n5 Biggest Underestimates:")

print(
    error_df.sort_values(
        by="Error", ascending=True
    )[["Actual Score", "Predicted Score", "Error", "Review"]]
    .head(5).to_string(index=False)
)

print("\n========== TASK 11: NEW REVIEWS ==========")

new_reviews = [
    "The hotel was wonderful, the staff were friendly and the room was very clean.",
    "Excellent location, comfortable beds and amazing breakfast.",
    "The room was dirty, the staff were rude and the service was terrible.",
    "The hotel was noisy, the bathroom was dirty and the food was disappointing.",
    "The location was excellent and the staff were friendly, but the room was small and noisy."
]

new_predictions = model_3.predict(new_reviews)

clipped_predictions = np.clip(new_predictions, 2.5, 10)

for i, review in enumerate(new_reviews):
    print(f"\nReview {i + 1}: {review}")
    print(f"Predicted Score: {clipped_predictions[i]:.2f}")             