
# Lesson 6 - Sentiment Analysis
# Project 3: Hotel Review Score Prediction using Regression

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# --------------------------------
# SETTINGS
# --------------------------------

DATA_PATH = "dataset/clean_hotel_reviews_practice.csv"
RANDOM_STATE = 7
TEST_SIZE = 0.2

LOWEST_SCORE = 2.5
HIGHEST_SCORE = 10


def calculate_rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


# --------------------------------
# 1. LOAD AND EXPLORE DATA
# --------------------------------

df = pd.read_csv(DATA_PATH)

print("\n" + "=" * 65)
print("LESSON 6 - HOTEL REVIEW REGRESSION")
print("=" * 65)

print("\n=== 1. DATASET EXPLORATION ===")
print("Total reviews:", len(df))
print("Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Missing scores:", df["score"].isna().sum())
print("Duplicate reviews:", df["text"].duplicated().sum())
print("Different score values:", df["score"].nunique())

print("\nScore summary:")
print(df["score"].describe().round(2))

print("Mean score:", round(df["score"].mean(), 2))

df = df.dropna(subset=["text", "score"]).copy()
df["text"] = df["text"].astype(str)


# --------------------------------
# 2. TRAIN / TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["score"],
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

print("\n=== 2. TRAIN / TEST SPLIT ===")
print("Training reviews:", len(X_train))
print("Test reviews:", len(X_test))
print("Training mean score:", round(y_train.mean(), 3))
print("Test mean score:", round(y_test.mean(), 3))
print("Stratify was not used because this is a regression task.")


# --------------------------------
# 3. BASELINE MODELS
# --------------------------------

mean_prediction = np.full(len(y_test), y_train.mean())
median_prediction = np.full(len(y_test), y_train.median())

mean_mae = mean_absolute_error(y_test, mean_prediction)
mean_rmse = calculate_rmse(y_test, mean_prediction)

median_mae = mean_absolute_error(y_test, median_prediction)
median_rmse = calculate_rmse(y_test, median_prediction)

print("\n=== 3. BASELINE MODELS ===")

print("Mean baseline:")
print("MAE:", round(mean_mae, 3))
print("RMSE:", round(mean_rmse, 3))

print("\nMedian baseline:")
print("MAE:", round(median_mae, 3))
print("RMSE:", round(median_rmse, 3))

if mean_mae < median_mae:
    print("Lower MAE: Mean baseline")
elif median_mae < mean_mae:
    print("Lower MAE: Median baseline")
else:
    print("Both baselines have equal MAE.")


# --------------------------------
# 4. FIVE REGRESSION PIPELINES
# --------------------------------

def make_pipeline(regressor, remove_stopwords=False):

    tfidf_options = {
        "ngram_range": (1, 2),
        "min_df": 2
    }

    if remove_stopwords:
        tfidf_options["stop_words"] = "english"

    return Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_options)),
        ("model", regressor)
    ])


models = {
    "Model 1 - Linear Regression":
        make_pipeline(LinearRegression()),

    "Model 2 - Ridge alpha=0.1":
        make_pipeline(Ridge(alpha=0.1)),

    "Model 3 - Ridge alpha=1":
        make_pipeline(Ridge(alpha=1)),

    "Model 4 - Ridge alpha=10":
        make_pipeline(Ridge(alpha=10)),

    "Model 5 - Ridge alpha=1, no stopwords":
        make_pipeline(Ridge(alpha=1), remove_stopwords=True)
}


model_results = {}
model_predictions = {}

print("\n=== 4. MODEL PERFORMANCE ===")

for name, model in models.items():

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_mae = mean_absolute_error(y_train, train_pred)
    test_mae = mean_absolute_error(y_test, test_pred)
    test_rmse = calculate_rmse(y_test, test_pred)
    test_r2 = r2_score(y_test, test_pred)

    model_results[name] = {
        "Training MAE": train_mae,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test R2": test_r2
    }

    model_predictions[name] = test_pred

    print("\n", name)
    print("Training MAE:", round(train_mae, 3))
    print("Test MAE:", round(test_mae, 3))
    print("Test RMSE:", round(test_rmse, 3))
    print("Test R2:", round(test_r2, 3))


# --------------------------------
# 5. MODEL COMPARISON
# --------------------------------

comparison = pd.DataFrame(model_results).T

comparison["MAE Gap"] = (
    comparison["Test MAE"] - comparison["Training MAE"]
)

print("\n=== 5. MODEL COMPARISON TABLE ===")
print(comparison.round(3).to_string())

print("\nLargest train-test MAE gap:")
print(comparison["MAE Gap"].idxmax())

print("\nRidge alpha comparison:")

for name in [
    "Model 2 - Ridge alpha=0.1",
    "Model 3 - Ridge alpha=1",
    "Model 4 - Ridge alpha=10"
]:
    print(
        name,
        "| Training MAE:",
        round(comparison.loc[name, "Training MAE"], 3),
        "| Test MAE:",
        round(comparison.loc[name, "Test MAE"], 3),
        "| Gap:",
        round(comparison.loc[name, "MAE Gap"], 3)
    )

print("\nAlpha should be selected using validation or cross-validation")
print("on training data, not by repeatedly checking the final test set.")


# --------------------------------
# 6. CALCULATE MAE AND RMSE BY HAND
# --------------------------------

model3_name = "Model 3 - Ridge alpha=1"
model3 = models[model3_name]

model3_predictions = model_predictions[model3_name]

number_of_reviews = min(5, len(X_test))

actual = y_test.iloc[:number_of_reviews].to_numpy()
predicted = model3_predictions[:number_of_reviews]

errors = predicted - actual
absolute_errors = np.abs(errors)
squared_errors = errors ** 2

manual_mae = np.sum(absolute_errors) / number_of_reviews
manual_rmse = np.sqrt(np.sum(squared_errors) / number_of_reviews)

print("\n=== 6. MANUAL METRIC CALCULATIONS ===")

for i in range(number_of_reviews):

    print("\nReview:", i + 1)
    print("Text:", X_test.iloc[i][:150])
    print("Actual score:", round(actual[i], 3))
    print("Predicted score:", round(predicted[i], 3))
    print("Error:", round(errors[i], 3))
    print("Absolute error:", round(absolute_errors[i], 3))
    print("Squared error:", round(squared_errors[i], 3))

print("\nManual MAE:", round(manual_mae, 4))
print("Manual RMSE:", round(manual_rmse, 4))

print("Sklearn MAE:", round(
    mean_absolute_error(actual, predicted), 4
))

print("Sklearn RMSE:", round(
    calculate_rmse(actual, predicted), 4
))


# --------------------------------
# 7. CLIP PREDICTIONS TO SCORE RANGE
# --------------------------------

clipped_predictions = np.clip(
    model3_predictions,
    LOWEST_SCORE,
    HIGHEST_SCORE
)

print("\n=== 7. CLIPPED PREDICTIONS ===")

print("Minimum raw prediction:",
      round(model3_predictions.min(), 3))

print("Maximum raw prediction:",
      round(model3_predictions.max(), 3))

print("Raw MAE:",
      round(mean_absolute_error(y_test, model3_predictions), 3))

print("Raw RMSE:",
      round(calculate_rmse(y_test, model3_predictions), 3))

print("Raw R2:",
      round(r2_score(y_test, model3_predictions), 3))

print("Clipped MAE:",
      round(mean_absolute_error(y_test, clipped_predictions), 3))

print("Clipped RMSE:",
      round(calculate_rmse(y_test, clipped_predictions), 3))

print("Clipped R2:",
      round(r2_score(y_test, clipped_predictions), 3))

within_one = (
    np.abs(clipped_predictions - y_test.to_numpy()) <= 1
).mean() * 100

print("Predictions within 1 point:",
      round(within_one, 2), "%")


# --------------------------------
# 8. NEGATION: MODEL 3 VS MODEL 5
# --------------------------------

model5 = models["Model 5 - Ridge alpha=1, no stopwords"]

negated_reviews = [
    "The breakfast was not good and the coffee was not fresh.",
    "The room was not clean and the bathroom was not comfortable.",
    "The staff were not friendly and the service was not helpful."
]

print("\n=== 8. NEGATION COMPARISON ===")

for review in negated_reviews:

    prediction3 = np.clip(
        model3.predict([review])[0],
        LOWEST_SCORE,
        HIGHEST_SCORE
    )

    prediction5 = np.clip(
        model5.predict([review])[0],
        LOWEST_SCORE,
        HIGHEST_SCORE
    )

    print("\nReview:", review)
    print("Model 3 - stopwords kept:", round(prediction3, 2))
    print("Model 5 - stopwords removed:", round(prediction5, 2))

print("\nRemoving English stopwords can remove words such as 'not' and 'no'.")
print("This may weaken the meaning of negative phrases.")


# --------------------------------
# 9. FEATURE WEIGHTS
# --------------------------------

feature_names = model3.named_steps["tfidf"].get_feature_names_out()
weights = model3.named_steps["model"].coef_

weight_order = np.argsort(weights)

print("\n=== 9. MODEL 3 FEATURE WEIGHTS ===")

print("\n10 most negative features:")

for index in weight_order[:10]:
    print(feature_names[index], ":", round(weights[index], 4))

print("\n10 most positive features:")

for index in weight_order[-10:][::-1]:
    print(feature_names[index], ":", round(weights[index], 4))


# Find a potentially surprising positive feature.
positive_features = [
    i for i in weight_order[::-1]
    if " " not in feature_names[i]
]

surprising_index = None

for i in positive_features:
    if feature_names[i] == "fault":
        surprising_index = i
        break

if surprising_index is None and positive_features:
    surprising_index = positive_features[0]

if surprising_index is not None:

    surprising_word = feature_names[surprising_index]

    print("\nSelected feature:", surprising_word)

    examples = X_train[
        X_train.str.contains(
            r"\b" + surprising_word + r"\b",
            case=False,
            regex=True,
            na=False
        )
    ].head(3)

    print("\nThree training reviews containing this feature:")

    for review in examples:
        print("-", review[:250])

    print("\nFeature weights depend on how words appear in training reviews.")
    print("For example, 'fault' can occur in positive phrases such as")
    print("'couldn't fault anything'.")


# --------------------------------
# 10. ERROR ANALYSIS
# --------------------------------

results = pd.DataFrame({
    "text": X_test.to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": clipped_predictions
})

results["error"] = results["predicted"] - results["actual"]
results["score_band"] = results["actual"].round()

print("\n=== 10. ERROR ANALYSIS ===")

print("\nAverage prediction by actual score band:")

print(
    results.groupby("score_band")["predicted"]
    .mean().round(2).to_string()
)

print("\nFive biggest overestimates:")

overestimates = results.sort_values(
    "error", ascending=False
).head(5)

for _, row in overestimates.iterrows():

    print("\nActual:", round(row["actual"], 2))
    print("Predicted:", round(row["predicted"], 2))
    print("Error:", round(row["error"], 2))
    print("Review:", row["text"][:250])


print("\nFive biggest underestimates:")

underestimates = results.sort_values(
    "error", ascending=True
).head(5)

for _, row in underestimates.iterrows():

    print("\nActual:", round(row["actual"], 2))
    print("Predicted:", round(row["predicted"], 2))
    print("Error:", round(row["error"], 2))
    print("Review:", row["text"][:250])

print("\nReview text and numeric scores may not always agree.")
print("A guest's score may reflect experiences not fully described in the text.")


# --------------------------------
# 11. PREDICT FIVE NEW REVIEWS
# --------------------------------

new_reviews = [
    "The hotel was excellent, the room was spotless and the staff were very friendly.",
    "Wonderful breakfast, comfortable bed and a perfect location near the city centre.",
    "The room was dirty, the bathroom smelled bad and the staff were rude.",
    "The bed was uncomfortable, the heating did not work and breakfast was disappointing.",
    "The location was excellent and the staff were kind, but the room was noisy and the Wi-Fi was unreliable."
]

print("\n=== 11. FIVE NEW HOTEL REVIEWS ===")

for number, review in enumerate(new_reviews, start=1):

    prediction = np.clip(
        model3.predict([review])[0],
        LOWEST_SCORE,
        HIGHEST_SCORE
    )

    print("\nReview", number)
    print("Predicted score:", round(prediction, 2))
    print("Text:", review)


print("\n=== REGRESSION PRACTICE COMPLETED ===")
