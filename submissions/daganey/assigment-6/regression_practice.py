
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error
)
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge


# 1. LOAD CLEANED DATA
# ==========================================

print("\n========== 1. LOAD CLEANED DATA ==========")

df = pd.read_csv(
    "dataset/clean_hotel_reviews_practice.csv"
)

df["Review"] = df["Review"].fillna("")

print("Total cleaned rows:", len(df))
print("Missing values:")
print(df.isnull().sum())


# 2. TRAIN TEST SPLIT
# ==========================================

print("\n========== 2. TRAIN TEST SPLIT ==========")

X = df["Review"]
y = df["Reviewer_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=7
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print("Training mean score:", y_train.mean())
print("Testing mean score:", y_test.mean())


# 3. BASELINE MODELS
# ==========================================

print("\n========== 3. BASELINE MODELS ==========")

# Mean baseline
mean_prediction = np.full(
    len(y_test), y_train.mean()
)

mean_mae = mean_absolute_error(
    y_test, mean_prediction
)

mean_rmse = root_mean_squared_error(
    y_test, mean_prediction
)

print("\nMean Baseline")
print("MAE:", mean_mae)
print("RMSE:", mean_rmse)


# Median baseline
median_prediction = np.full(
    len(y_test), y_train.median()
)

median_mae = mean_absolute_error(
    y_test, median_prediction
)

median_rmse = root_mean_squared_error(
    y_test, median_prediction
)

print("\nMedian Baseline")
print("MAE:", median_mae)
print("RMSE:", median_rmse)

print("\n========== BASELINES COMPLETED ==========")


# 4. TF-IDF + RIDGE REGRESSION
# ==========================================

print("\n========== 4. TF-IDF + RIDGE REGRESSION ==========")

model_1 = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2
    )),
    ("regression", Ridge(alpha=1))
])

print("Training Model 1...")

model_1.fit(X_train, y_train)

train_predictions = model_1.predict(X_train)
test_predictions = model_1.predict(X_test)

print("\nRidge Regression Results")

print(
    "Train MAE:",
    mean_absolute_error(y_train, train_predictions)
)

print(
    "Test MAE:",
    mean_absolute_error(y_test, test_predictions)
)

print(
    "Test RMSE:",
    root_mean_squared_error(y_test, test_predictions)
)

print(
    "Test R2:",
    model_1.score(X_test, y_test)
)

print("\n========== MODEL 1 COMPLETED ==========")


# ==========================================
# 5. MODEL 2 - RIDGE (ALPHA=0.1)
# ==========================================

print("\n========== 5. MODEL 2 - RIDGE ALPHA=0.1 ==========")

model_2 = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2
    )),
    ("regression", Ridge(alpha=0.1))
])

print("Training Model 2...")

model_2.fit(X_train, y_train)

train_predictions_2 = model_2.predict(X_train)
test_predictions_2 = model_2.predict(X_test)

print("\nModel 2 Results")

print(
    "Train MAE:",
    mean_absolute_error(y_train, train_predictions_2)
)

print(
    "Test MAE:",
    mean_absolute_error(y_test, test_predictions_2)
)

print(
    "Test RMSE:",
    root_mean_squared_error(y_test, test_predictions_2)
)

print(
    "Test R2:",
    model_2.score(X_test, y_test)
)

print("\n========== MODEL 2 COMPLETED ==========")


# ==========================================
# 6. MODEL 3 - RIDGE (ALPHA=10)
# ==========================================

print("\n========== 6. MODEL 3 - RIDGE ALPHA=10 ==========")

model_3 = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2
    )),
    ("regression", Ridge(alpha=10))
])

print("Training Model 3...")
model_3.fit(X_train, y_train)

train_predictions_3 = model_3.predict(X_train)
test_predictions_3 = model_3.predict(X_test)

print("Train MAE:", mean_absolute_error(y_train, train_predictions_3))
print("Test MAE:", mean_absolute_error(y_test, test_predictions_3))
print("Test RMSE:", root_mean_squared_error(y_test, test_predictions_3))
print("Test R2:", model_3.score(X_test, y_test))

print("\n========== MODEL 3 COMPLETED ==========")


# ==========================================
# 7. MODEL 4 - LINEAR REGRESSION
# ==========================================

print("\n========== 7. MODEL 4 - LINEAR REGRESSION ==========")

model_4 = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2
    )),
    ("regression", LinearRegression())
])

print("Training Model 4...")
print("This model may take a long time on a large dataset.")

model_4.fit(X_train, y_train)

train_predictions_4 = model_4.predict(X_train)
test_predictions_4 = model_4.predict(X_test)

print("Train MAE:", mean_absolute_error(y_train, train_predictions_4))
print("Test MAE:", mean_absolute_error(y_test, test_predictions_4))
print("Test RMSE:", root_mean_squared_error(y_test, test_predictions_4))
print("Test R2:", model_4.score(X_test, y_test))

print("\n========== MODEL 4 COMPLETED ==========")


# ==========================================
# 8. MODEL 5 - BIGRAM TF-IDF + RIDGE
# ==========================================

print("\n========== 8. MODEL 5 - BIGRAM RIDGE ==========")

model_5 = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english"
    )),
    ("regression", Ridge(alpha=1))
])

print("Training Model 5...")
model_5.fit(X_train, y_train)

train_predictions_5 = model_5.predict(X_train)
test_predictions_5 = model_5.predict(X_test)

print("Train MAE:", mean_absolute_error(y_train, train_predictions_5))
print("Test MAE:", mean_absolute_error(y_test, test_predictions_5))
print("Test RMSE:", root_mean_squared_error(y_test, test_predictions_5))
print("Test R2:", model_5.score(X_test, y_test))

print("\n========== MODEL 5 COMPLETED ==========")


# ==========================================
# 9. MODEL COMPARISON
# ==========================================

print("\n========== 9. MODEL COMPARISON ==========")

comparison = pd.DataFrame({
    "Model": [
        "Mean Baseline",
        "Median Baseline",
        "Model 1 Ridge alpha=1",
        "Model 2 Ridge alpha=0.1",
        "Model 3 Ridge alpha=10",
        "Model 4 Linear Regression",
        "Model 5 Bigram Ridge"
    ],
    "Test MAE": [
        mean_mae,
        median_mae,
        mean_absolute_error(y_test, test_predictions),
        mean_absolute_error(y_test, test_predictions_2),
        mean_absolute_error(y_test, test_predictions_3),
        mean_absolute_error(y_test, test_predictions_4),
        mean_absolute_error(y_test, test_predictions_5)
    ],
    "Test RMSE": [
        mean_rmse,
        median_rmse,
        root_mean_squared_error(y_test, test_predictions),
        root_mean_squared_error(y_test, test_predictions_2),
        root_mean_squared_error(y_test, test_predictions_3),
        root_mean_squared_error(y_test, test_predictions_4),
        root_mean_squared_error(y_test, test_predictions_5)
    ]
})

print(comparison.to_string(index=False))

print("\nOverfitting check:")
print("Model 1 Train MAE:", mean_absolute_error(y_train, train_predictions))
print("Model 1 Test MAE:", mean_absolute_error(y_test, test_predictions))


# ==========================================
# 10. MANUAL ERROR CALCULATION
# ==========================================

print("\n========== 10. MANUAL ERROR CALCULATION ==========")

first_actual = y_test.iloc[:5].to_numpy()
first_predicted = test_predictions[:5]

manual_errors = np.abs(first_actual - first_predicted)

print("Actual scores:", first_actual)
print("Predicted scores:", first_predicted)
print("Absolute errors:", manual_errors)
print("Manual MAE:", manual_errors.mean())

print("Sklearn MAE for same 5 examples:",
      mean_absolute_error(first_actual, first_predicted))


# ==========================================
# 11. CLIP PREDICTIONS
# ==========================================

print("\n========== 11. CLIPPED PREDICTIONS ==========")

clipped_predictions = np.clip(test_predictions, 2.5, 10)

print("Original minimum:", test_predictions.min())
print("Original maximum:", test_predictions.max())

print("Clipped minimum:", clipped_predictions.min())
print("Clipped maximum:", clipped_predictions.max())

print("Clipped MAE:",
      mean_absolute_error(y_test, clipped_predictions))

print("Clipped RMSE:",
      root_mean_squared_error(y_test, clipped_predictions))

within_one_point = np.mean(
    np.abs(y_test.to_numpy() - clipped_predictions) <= 1
)

print("Predictions within 1 point:", within_one_point * 100, "%")


# ==========================================
# 12. NEGATION TEST
# ==========================================

print("\n========== 12. NEGATION TEST ==========")

negation_reviews = [
    "The hotel was good.",
    "The hotel was not good.",
    "The room was clean.",
    "The room was not clean.",
    "The staff were helpful.",
    "The staff were not helpful."
]

negation_model_1 = np.clip(
    model_1.predict(negation_reviews), 2.5, 10
)

negation_model_5 = np.clip(
    model_5.predict(negation_reviews), 2.5, 10
)

for i, review in enumerate(negation_reviews):
    print("\nReview:", review)
    print("Model 1 prediction:", negation_model_1[i])
    print("Model 5 prediction:", negation_model_5[i])


# ==========================================
# 13. FEATURE WEIGHTS
# ==========================================

print("\n========== 13. FEATURE WEIGHTS ==========")

vectorizer = model_1.named_steps["tfidf"]
regressor = model_1.named_steps["regression"]

feature_names = vectorizer.get_feature_names_out()
feature_weights = regressor.coef_

feature_table = pd.DataFrame({
    "Word": feature_names,
    "Weight": feature_weights
})

print("\nTop 10 negative features:")
print(
    feature_table.sort_values("Weight").head(10).to_string(index=False)
)

print("\nTop 10 positive features:")
print(
    feature_table.sort_values("Weight", ascending=False)
    .head(10).to_string(index=False)
)

surprising_word = (
    feature_table.sort_values("Weight").iloc[0]["Word"]
)

print("\nExample surprising word:", surprising_word)

matching_reviews = X_train[
    X_train.str.contains(surprising_word, case=False, regex=False)
].head(3)

print("\nTraining reviews containing this word:")
for review in matching_reviews:
    print("-", review)


# ==========================================
# 14. ERROR ANALYSIS
# ==========================================

print("\n========== 14. ERROR ANALYSIS ==========")

error_analysis = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": clipped_predictions
})

error_analysis["Error"] = (
    error_analysis["Predicted"] - error_analysis["Actual"]
)

error_analysis["Absolute_Error"] = error_analysis["Error"].abs()

error_analysis["Score_Band"] = (
    error_analysis["Actual"].round().astype(int)
)

print("\nError by actual score:")
print(
    error_analysis.groupby("Score_Band")["Absolute_Error"]
    .mean()
)

print("\nTop 5 overestimates:")
print(
    error_analysis.sort_values("Error", ascending=False)
    .head(5).to_string(index=False)
)

print("\nTop 5 underestimates:")
print(
    error_analysis.sort_values("Error")
    .head(5).to_string(index=False)
)


# ==========================================
# 15. NEW REVIEW PREDICTIONS
# ==========================================

print("\n========== 15. NEW REVIEW PREDICTIONS ==========")

new_reviews = [
    "The hotel was excellent and the staff were very friendly.",
    "Amazing location, comfortable room and delicious breakfast.",
    "The room was dirty and the staff were rude.",
    "Terrible experience, noisy room and very poor service.",
    "The location was excellent but the room was small and breakfast was disappointing."
]

new_predictions = np.clip(
    model_1.predict(new_reviews), 2.5, 10
)

for review, prediction in zip(new_reviews, new_predictions):
    print("\nReview:", review)
    print("Predicted score:", round(prediction, 2))


print("\n========== ASSIGNMENT 6 PRACTICAL COMPLETED ==========")


