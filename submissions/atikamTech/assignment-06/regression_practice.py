"""
Assignment 06 - Sentiment Analysis as Regression
Part B: TF-IDF regression experiments and error analysis.
Run from the repository root after data_processing_practice.py.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = "dataset/clean_hotel_reviews_practice.csv"
df = pd.read_csv(DATA)
X = df["Review"]
y = df["Reviewer_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)
print("========== TRAIN/TEST SPLIT ==========")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training mean score:", y_train.mean())
print("Testing mean score:", y_test.mean())
print("Training median:", y_train.median())

# Baselines
mean_pred = np.full(len(y_test), y_train.mean())
median_pred = np.full(len(y_test), y_train.median())
print("\n========== BASELINE RESULTS ==========")
for label, pred in [("Mean Baseline", mean_pred), ("Median Baseline", median_pred)]:
    print(f"\n{label}")
    print("MAE:", mean_absolute_error(y_test, pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))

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
    "Ridge alpha=1 + stop words": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, stop_words="english"
        )),
        ("model", Ridge(alpha=1))
    ])
}

rows = []
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    row = {
        "Model": name,
        "Train MAE": mean_absolute_error(y_train, train_pred),
        "Test MAE": mean_absolute_error(y_test, test_pred),
        "Test RMSE": np.sqrt(mean_squared_error(y_test, test_pred)),
        "Test R2": r2_score(y_test, test_pred)
    }
    rows.append(row)
    for key, value in row.items():
        if key != "Model":
            print(f"{key}:", value)

results_df = pd.DataFrame(rows)
print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Model 3: Ridge alpha=1
model3 = models["Ridge alpha=1"]
predictions = model3.predict(X_test)
actual = y_test.to_numpy()

print("\n========== FIRST FIVE TEST REVIEWS ==========")
for i in range(5):
    err = abs(actual[i] - predictions[i])
    print(f"\nReview {i+1}:")
    print("Text:", X_test.iloc[i][:300])
    print("Actual score:", actual[i])
    print("Predicted score:", predictions[i])
    print("Absolute error:", err)

manual_mae = np.mean(np.abs(actual - predictions))
manual_rmse = np.sqrt(np.mean((actual - predictions) ** 2))
print("\n========== MANUAL CALCULATIONS ==========")
print("Manual MAE:", manual_mae)
print("Manual RMSE:", manual_rmse)
print("\n========== SKLEARN VERIFICATION ==========")
print("Sklearn MAE:", mean_absolute_error(y_test, predictions))
print("Sklearn RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))

clipped = np.clip(predictions, 2.5, 10)
print("\n========== CLIPPED MODEL 3 ==========")
print("Minimum prediction:", clipped.min())
print("Maximum prediction:", clipped.max())
print("MAE:", mean_absolute_error(y_test, clipped))
print("RMSE:", np.sqrt(mean_squared_error(y_test, clipped)))
print("Predictions within 1 point:", np.mean(np.abs(actual - clipped) <= 1) * 100, "%")

# Negation test
negated_reviews = [
    "The hotel was not good and the room was not clean.",
    "The staff were not friendly and the service was not helpful.",
    "The location was not bad, but the food was not excellent."
]
model5 = models["Ridge alpha=1 + stop words"]
print("\n========== NEGATION EXPERIMENT ==========")
for review in negated_reviews:
    p3 = np.clip(model3.predict([review])[0], 2.5, 10)
    p5 = np.clip(model5.predict([review])[0], 2.5, 10)
    print("\nReview:", review)
    print("Model 3 prediction:", p3)
    print("Model 5 prediction:", p5)

# Coefficient interpretation
vec = model3.named_steps["tfidf"]
ridge = model3.named_steps["model"]
coef_df = pd.DataFrame({
    "Word": vec.get_feature_names_out(),
    "Weight": ridge.coef_
})
print("\n========== TOP 10 NEGATIVE WORDS ==========")
print(coef_df.nsmallest(10, "Weight").to_string(index=False))
print("\n========== TOP 10 POSITIVE WORDS ==========")
print(coef_df.nlargest(10, "Weight").to_string(index=False))

# Error analysis
error_df = pd.DataFrame({
    "Review": X_test.reset_index(drop=True),
    "Actual": y_test.reset_index(drop=True),
    "Predicted": clipped
})
error_df["Error"] = error_df["Predicted"] - error_df["Actual"]
error_df["Rounded_Actual"] = error_df["Actual"].round()
print("\n========== AVERAGE PREDICTION BY SCORE ==========")
print(error_df.groupby("Rounded_Actual").agg(
    Average_Actual=("Actual", "mean"),
    Average_Prediction=("Predicted", "mean"),
    Number_of_Reviews=("Actual", "count")
).to_string())
print("\n========== FIVE BIGGEST OVERESTIMATES ==========")
print(error_df.nlargest(5, "Error")[
    ["Actual", "Predicted", "Error", "Review"]
].to_string(index=False))
print("\n========== FIVE BIGGEST UNDERESTIMATES ==========")
print(error_df.nsmallest(5, "Error")[
    ["Actual", "Predicted", "Error", "Review"]
].to_string(index=False))

# Five user-created examples
my_reviews = [
    "The hotel was wonderful, the staff were friendly and the rooms were clean.",
    "Excellent location, delicious breakfast and amazing customer service.",
    "The room was dirty, the staff were rude and the service was terrible.",
    "Very poor experience, uncomfortable bed and noisy room. I will never return.",
    "The location was excellent and the staff were helpful, but the room was small and the breakfast was disappointing."
]
print("\n========== MY FIVE HOTEL REVIEWS ==========")
for i, review in enumerate(my_reviews, 1):
    raw = model3.predict([review])[0]
    print(f"\nReview {i}: {review}")
    print("Original prediction:", raw)
    print("Clipped prediction:", np.clip(raw, 2.5, 10))
