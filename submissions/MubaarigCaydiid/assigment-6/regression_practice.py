
import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)


# ==========================================
# STEP 1: LOAD CLEANED DATASET
# ==========================================

print("\n========== STEP 1: LOAD CLEANED DATASET ==========")

df = pd.read_csv("dataset/clean_hotel_reviews_practice.csv")

print("Dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

X = df["Review"].fillna("")
y = df["Reviewer_Score"]


# ==========================================
# STEP 2: SPLIT DATA
# ==========================================

print("\n========== STEP 2: TRAIN-TEST SPLIT ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training mean score:", y_train.mean())
print("Testing mean score:", y_test.mean())

print("\nStratify is not used because Reviewer_Score is a "
      "continuous numerical regression target.")


# ==========================================
# STEP 3: BASELINE MODELS
# ==========================================

print("\n========== STEP 3: BASELINE MODELS ==========")

mean_prediction = np.full(len(y_test), y_train.mean())
median_prediction = np.full(len(y_test), y_train.median())

print("\nMean Baseline:")
print("MAE:", mean_absolute_error(y_test, mean_prediction))
print("RMSE:", root_mean_squared_error(y_test, mean_prediction))

print("\nMedian Baseline:")
print("MAE:", mean_absolute_error(y_test, median_prediction))
print("RMSE:", root_mean_squared_error(y_test, median_prediction))


# ==========================================
# STEP 4: BUILD FIVE MODELS
# ==========================================

print("\n========== STEP 4: TRAIN FIVE MODELS ==========")

models = {
    "Model 1 - Linear Regression": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regressor", LinearRegression())
    ]),

    "Model 2 - Ridge alpha=0.1": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regressor", Ridge(alpha=0.1))
    ]),

    "Model 3 - Ridge alpha=1": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regressor", Ridge(alpha=1))
    ]),

    "Model 4 - Ridge alpha=10": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2
        )),
        ("regressor", Ridge(alpha=10))
    ]),

    "Model 5 - Ridge alpha=1 + Stopwords": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english"
        )),
        ("regressor", Ridge(alpha=1))
    ])
}

results = []
predictions = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    predictions[name] = test_pred

    train_mae = mean_absolute_error(y_train, train_pred)
    test_mae = mean_absolute_error(y_test, test_pred)
    test_rmse = root_mean_squared_error(y_test, test_pred)
    test_r2 = r2_score(y_test, test_pred)

    results.append({
        "Model": name,
        "Training MAE": train_mae,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test R2": test_r2
    })

    print("Training MAE:", train_mae)
    print("Test MAE:", test_mae)
    print("Test RMSE:", test_rmse)
    print("Test R2:", test_r2)


# ==========================================
# STEP 5: MODEL COMPARISON
# ==========================================

print("\n========== STEP 5: MODEL COMPARISON ==========")

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

results_df["MAE Gap"] = (
    results_df["Test MAE"] - results_df["Training MAE"]
)

print("\nMAE gaps:")
print(results_df[["Model", "MAE Gap"]].to_string(index=False))

print("\nLargest training-test MAE gap:")
print(results_df.loc[results_df["MAE Gap"].idxmax()])


# ==========================================
# STEP 6: METRICS BY HAND
# ==========================================

print("\n========== STEP 6: METRICS BY HAND ==========")

model3 = models["Model 3 - Ridge alpha=1"]

first_five_actual = y_test.iloc[:5].to_numpy()
first_five_pred = model3.predict(X_test.iloc[:5])

errors = first_five_pred - first_five_actual
absolute_errors = np.abs(errors)

print("\nFirst five predictions:")

for i in range(5):

    print(
        f"Review {i+1}: "
        f"Actual={first_five_actual[i]:.4f}, "
        f"Predicted={first_five_pred[i]:.4f}, "
        f"Error={errors[i]:.4f}, "
        f"Absolute Error={absolute_errors[i]:.4f}"
    )

hand_mae = np.mean(absolute_errors)
hand_rmse = np.sqrt(np.mean(errors ** 2))

print("\nHand Calculated MAE:", hand_mae)
print("Hand Calculated RMSE:", hand_rmse)

print("\nSklearn MAE:",
      mean_absolute_error(first_five_actual, first_five_pred))

print("Sklearn RMSE:",
      root_mean_squared_error(first_five_actual, first_five_pred))


# ==========================================
# STEP 7: CLIP PREDICTIONS
# ==========================================

print("\n========== STEP 7: CLIP PREDICTIONS ==========")

model3_predictions = predictions["Model 3 - Ridge alpha=1"]

print("Lowest prediction:", model3_predictions.min())
print("Highest prediction:", model3_predictions.max())

clipped_predictions = np.clip(
    model3_predictions,
    2.5,
    10
)

print("\nMetrics after clipping:")

print("MAE:", mean_absolute_error(y_test, clipped_predictions))
print("RMSE:", root_mean_squared_error(y_test, clipped_predictions))
print("R2:", r2_score(y_test, clipped_predictions))

within_one = np.mean(
    np.abs(clipped_predictions - y_test.to_numpy()) <= 1
)

print("Share within 1 point:", within_one)


# ==========================================
# STEP 8: NEGATION ANALYSIS
# ==========================================

print("\n========== STEP 8: NEGATION ANALYSIS ==========")

negated_reviews = [
    "The breakfast was not good.",
    "The room was not clean and the staff were not friendly.",
    "The hotel was not bad but the service was not excellent."
]

model5 = models["Model 5 - Ridge alpha=1 + Stopwords"]

for review in negated_reviews:

    pred3 = model3.predict([review])[0]
    pred5 = model5.predict([review])[0]

    print("\nReview:", review)
    print("Model 3 prediction:", pred3)
    print("Model 5 prediction:", pred5)


# ==========================================
# STEP 9: WHAT THE MODEL LEARNED
# ==========================================

print("\n========== STEP 9: FEATURE WEIGHTS ==========")

vectorizer = model3.named_steps["tfidf"]
ridge = model3.named_steps["regressor"]

feature_names = vectorizer.get_feature_names_out()
weights = ridge.coef_

feature_weights = pd.DataFrame({
    "Word": feature_names,
    "Weight": weights
})

print("\n10 Most Negative Features:")

print(
    feature_weights.nsmallest(
        10,
        "Weight"
    ).to_string(index=False)
)

print("\n10 Most Positive Features:")

print(
    feature_weights.nlargest(
        10,
        "Weight"
    ).to_string(index=False)
)


# Investigate a surprising word

surprising_word = "small"

if surprising_word not in vectorizer.vocabulary_:

    surprising_word = feature_weights.nsmallest(
        1,
        "Weight"
    )["Word"].iloc[0]

print("\nSurprising word:", surprising_word)

matching_reviews = X_train[
    X_train.str.contains(
        rf"\b{re.escape(surprising_word)}\b",
        case=False,
        regex=True
    )
]

print("\nThree training reviews containing this word:")

for review in matching_reviews.head(3):
    print("-", review)


# ==========================================
# STEP 10: ERROR ANALYSIS
# ==========================================

print("\n========== STEP 10: ERROR ANALYSIS ==========")

error_df = pd.DataFrame({
    "Review": X_test.to_numpy(),
    "Actual Score": y_test.to_numpy(),
    "Predicted Score": clipped_predictions
})

error_df["Rounded Score"] = error_df["Actual Score"].round()

error_df["Error"] = (
    error_df["Predicted Score"] - error_df["Actual Score"]
)

print("\nAverage prediction for each true score band:")

print(
    error_df.groupby("Rounded Score")["Predicted Score"]
    .mean()
    .to_string()
)

print("\nFive Biggest Overestimates:")

print(
    error_df.nlargest(5, "Error")[
        ["Actual Score", "Predicted Score", "Error", "Review"]
    ].to_string(index=False)
)

print("\nFive Biggest Underestimates:")

print(
    error_df.nsmallest(5, "Error")[
        ["Actual Score", "Predicted Score", "Error", "Review"]
    ].to_string(index=False)
)


# ==========================================
# STEP 11: NEW REVIEWS
# ==========================================

print("\n========== STEP 11: NEW REVIEWS ==========")

new_reviews = [
    "The hotel was wonderful, the staff were friendly and the room was very clean.",
    "Excellent location, delicious breakfast and comfortable beds.",
    "The room was dirty, the bathroom was terrible and the staff were rude.",
    "The service was very poor and the hotel was noisy and uncomfortable.",
    "The location was excellent and the staff were friendly, but the room was small and breakfast was disappointing."
]

new_predictions = model3.predict(new_reviews)
new_clipped = np.clip(new_predictions, 2.5, 10)

for i, review in enumerate(new_reviews):

    print("\nReview:", review)
    print("Clipped predicted score:", round(new_clipped[i], 2))


print("\n========== REGRESSION PRACTICE COMPLETED ==========")
