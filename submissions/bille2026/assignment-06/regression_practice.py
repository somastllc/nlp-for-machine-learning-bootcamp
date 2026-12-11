
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score


# ==================================================
# TASK 2: LOAD DATA AND SPLIT
# ==================================================

print("\n" + "=" * 60)
print("TASK 2: LOAD CLEANED DATA AND SPLIT")
print("=" * 60)

df = pd.read_csv("dataset/clean_hotel_reviews_practice.csv")

X = df["Review"]
y = df["Reviewer_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7
)

print("Total reviews:", len(df))
print("Training reviews:", len(X_train))
print("Test reviews:", len(X_test))

print("\nTraining mean score:", y_train.mean())
print("Test mean score:", y_test.mean())


# ==================================================
# TASK 3: BASELINE MODELS
# ==================================================

print("\n" + "=" * 60)
print("TASK 3: BASELINE MODELS")
print("=" * 60)

# Baseline 1: Always predict the training mean
mean_prediction = y_train.mean()

mean_predictions = np.full(
    shape=len(y_test),
    fill_value=mean_prediction
)

mean_mae = mean_absolute_error(y_test, mean_predictions)
mean_rmse = root_mean_squared_error(y_test, mean_predictions)

print("\nTraining Mean Baseline")
print("Prediction value:", mean_prediction)
print("MAE:", mean_mae)
print("RMSE:", mean_rmse)


# Baseline 2: Always predict the training median
median_prediction = y_train.median()

median_predictions = np.full(
    shape=len(y_test),
    fill_value=median_prediction
)

median_mae = mean_absolute_error(y_test, median_predictions)
median_rmse = root_mean_squared_error(y_test, median_predictions)

print("\nTraining Median Baseline")
print("Prediction value:", median_prediction)
print("MAE:", median_mae)
print("RMSE:", median_rmse)




# ==================================================
# TASK 4: TRAIN FIVE REGRESSION MODELS
# ==================================================

print("\n" + "=" * 60)
print("TASK 4: TRAIN FIVE REGRESSION MODELS")
print("=" * 60)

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

    "Model 5 - Ridge alpha=1 + Stop Words": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english"
        )),
        ("regression", Ridge(alpha=1))
    ])
}

results = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_mae = mean_absolute_error(y_train, train_predictions)
    test_mae = mean_absolute_error(y_test, test_predictions)
    test_rmse = root_mean_squared_error(y_test, test_predictions)
    test_r2 = r2_score(y_test, test_predictions)

    results[name] = {
        "Training MAE": train_mae,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test R2": test_r2
    }

    print("Training MAE:", train_mae)
    print("Test MAE:", test_mae)
    print("Test RMSE:", test_rmse)
    print("Test R2:", test_r2)


# Save Model 3 for the remaining tasks
model_3 = models["Model 3 - Ridge alpha=1"]

print("\nAll five models trained successfully.")





# ==================================================
# TASK 5: MODEL COMPARISON TABLE
# ==================================================

print("\n" + "=" * 60)
print("TASK 5: MODEL COMPARISON TABLE")
print("=" * 60)

comparison_table = pd.DataFrame(results).T
print(comparison_table.to_string())


# ==================================================
# TASK 6: CALCULATE METRICS BY HAND
# ==================================================

print("\n" + "=" * 60)
print("TASK 6: METRICS BY HAND")
print("=" * 60)

model_3_predictions = model_3.predict(X_test)

actual_five = y_test.iloc[:5].to_numpy()
predicted_five = model_3_predictions[:5]

errors = predicted_five - actual_five
absolute_errors = np.abs(errors)
squared_errors = errors ** 2

print("\nFirst five actual scores:", actual_five)
print("First five predictions:", predicted_five)
print("Errors:", errors)
print("Absolute errors:", absolute_errors)
print("Squared errors:", squared_errors)

manual_mae = np.mean(absolute_errors)
manual_rmse = np.sqrt(np.mean(squared_errors))

sklearn_mae = mean_absolute_error(actual_five, predicted_five)
sklearn_rmse = root_mean_squared_error(actual_five, predicted_five)

print("\nManual MAE:", manual_mae)
print("Sklearn MAE:", sklearn_mae)
print("Manual RMSE:", manual_rmse)
print("Sklearn RMSE:", sklearn_rmse)

print("\nMAE matches:", np.isclose(manual_mae, sklearn_mae))
print("RMSE matches:", np.isclose(manual_rmse, sklearn_rmse))


# ==================================================
# TASK 7: CLIP PREDICTIONS TO VALID SCORE RANGE
# ==================================================

print("\n" + "=" * 60)
print("TASK 7: CLIP PREDICTIONS")
print("=" * 60)

print("Lowest original prediction:", model_3_predictions.min())
print("Highest original prediction:", model_3_predictions.max())

clipped_predictions = np.clip(
    model_3_predictions,
    2.5,
    10
)

clipped_mae = mean_absolute_error(y_test, clipped_predictions)
clipped_rmse = root_mean_squared_error(y_test, clipped_predictions)
clipped_r2 = r2_score(y_test, clipped_predictions)

within_one_point = np.mean(
    np.abs(y_test.to_numpy() - clipped_predictions) <= 1
)

print("\nAfter clipping to 2.5–10:")
print("MAE:", clipped_mae)
print("RMSE:", clipped_rmse)
print("R2:", clipped_r2)
print("Share within 1 point:", within_one_point)
print("Percentage within 1 point:", within_one_point * 100, "%")


# ==================================================
# TASK 8: NEGATION
# ==================================================

print("\n" + "=" * 60)
print("TASK 8: NEGATION")
print("=" * 60)

negated_reviews = [
    "The breakfast was not good and the service was disappointing.",
    "The room was not clean and the bed was not comfortable.",
    "The staff were not rude and the location was not bad."
]

model_5 = models["Model 5 - Ridge alpha=1 + Stop Words"]

for review in negated_reviews:
    prediction_3 = model_3.predict([review])[0]
    prediction_5 = model_5.predict([review])[0]

    print("\nReview:", review)
    print("Model 3 prediction:", prediction_3)
    print("Model 5 prediction:", prediction_5)


# ==================================================
# TASK 9: WHAT THE MODEL LEARNED
# ==================================================

print("\n" + "=" * 60)
print("TASK 9: WHAT THE MODEL LEARNED")
print("=" * 60)

tfidf = model_3.named_steps["tfidf"]
ridge = model_3.named_steps["regression"]

feature_names = tfidf.get_feature_names_out()
coefficients = ridge.coef_

weights = pd.DataFrame({
    "Word": feature_names,
    "Weight": coefficients
})

print("\n10 most negative words:")
print(
    weights.nsmallest(10, "Weight").to_string(index=False)
)

print("\n10 most positive words:")
print(
    weights.nlargest(10, "Weight").to_string(index=False)
)

# Select a word after inspecting the weights above.
# Change this value to one surprising word from your output.
surprising_word = "small"

print("\nSelected word:", surprising_word)

if surprising_word in feature_names:
    selected_weight = weights.loc[
        weights["Word"] == surprising_word, "Weight"
    ].iloc[0]

    print("Selected word weight:", selected_weight)

    matching_reviews = df.loc[
        df["Review"].str.contains(
            rf"\b{surprising_word}\b",
            case=False,
            regex=True
        ),
        ["Review", "Reviewer_Score"]
    ]

    print("\nThree training reviews containing the selected word:")

    training_indices = X_train.index
    training_reviews = df.loc[training_indices]

    selected_training_reviews = training_reviews[
        training_reviews["Review"].str.contains(
            rf"\b{surprising_word}\b",
            case=False,
            regex=True
        )
    ]

    print(
        selected_training_reviews.head(3).to_string(index=False)
    )
else:
    print("Selected word is not in the TF-IDF vocabulary.")


# ==================================================
# TASK 10: ERROR ANALYSIS
# ==================================================

print("\n" + "=" * 60)
print("TASK 10: ERROR ANALYSIS")
print("=" * 60)

error_analysis = pd.DataFrame({
    "Review": X_test.to_numpy(),
    "Actual": y_test.to_numpy(),
    "Predicted": clipped_predictions
})

error_analysis["Rounded Score"] = (
    error_analysis["Actual"].round()
)

error_analysis["Error"] = (
    error_analysis["Predicted"] - error_analysis["Actual"]
)

print("\nAverage prediction for each rounded true score:")
print(
    error_analysis.groupby("Rounded Score")["Predicted"]
    .mean()
    .to_string()
)

print("\nFive biggest overestimates:")
print(
    error_analysis.nlargest(5, "Error")[
        ["Actual", "Predicted", "Error", "Review"]
    ].to_string(index=False)
)

print("\nFive biggest underestimates:")
print(
    error_analysis.nsmallest(5, "Error")[
        ["Actual", "Predicted", "Error", "Review"]
    ].to_string(index=False)
)


# ==================================================
# TASK 11: PREDICT NEW REVIEWS
# ==================================================

print("\n" + "=" * 60)
print("TASK 11: PREDICT NEW HOTEL REVIEWS")
print("=" * 60)

new_reviews = [
    "The hotel was wonderful, the room was spotless and the staff were extremely friendly.",
    "Excellent location, comfortable bed and delicious breakfast. I would definitely return.",
    "The room was dirty, the bathroom smelled bad and the staff were unhelpful.",
    "The food was terrible and the room was noisy. I would never stay here again.",
    "The location was excellent and the staff were friendly, but the room was small and breakfast was disappointing."
]

new_predictions = model_3.predict(new_reviews)
new_clipped_predictions = np.clip(new_predictions, 2.5, 10)

for review, prediction in zip(
    new_reviews,
    new_clipped_predictions
):
    print("\nReview:", review)
    print("Clipped predicted score:", prediction)


print("\n" + "=" * 60)
print("ALL REGRESSION TASKS COMPLETED")
print("=" * 60)
