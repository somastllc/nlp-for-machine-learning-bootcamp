# Assignment 6 - Hotel Review Score Prediction

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = "dataset/clean_hotel_reviews_practice.csv"
RANDOM_STATE = 7
LOWEST_SCORE = 2.5
HIGHEST_SCORE = 10

# --------------------------------
# 1) Load and inspect the cleaned reviews
# --------------------------------
df = pd.read_csv(DATA_PATH)
print("\n=== 1) LOAD THE CLEAN DATASET ===")
print("Shape:", df.shape)
print("Missing values:", df.isna().sum().to_dict())
print("Different scores:", df["score"].nunique())
print("Mean score:", round(df["score"].mean(), 3))
print("Example reviews:")
for review in df["text"].head(3):
    print(" -", review[:180])

# --------------------------------
# 2) One train/test split for every model
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["score"], test_size=0.2, random_state=RANDOM_STATE
)
print("\n=== 2) TRAIN/TEST SPLIT ===")
print("Training reviews:", len(X_train), "| Mean score:", round(y_train.mean(), 3))
print("Test reviews:    ", len(X_test), "| Mean score:", round(y_test.mean(), 3))
print("No stratify: score is a numerical regression target, not a set of classes.")

# --------------------------------
# 3) Mean and median baselines
# --------------------------------
mean_predictions = np.full(len(y_test), y_train.mean())
median_predictions = np.full(len(y_test), y_train.median())
mean_mae = mean_absolute_error(y_test, mean_predictions)
median_mae = mean_absolute_error(y_test, median_predictions)

print("\n=== 3) MEAN AND MEDIAN BASELINES ===")
print("Mean baseline   | value:", round(y_train.mean(), 3),
      "| MAE:", round(mean_mae, 3),
      "| RMSE:", round(root_mean_squared_error(y_test, mean_predictions), 3))
print("Median baseline | value:", round(y_train.median(), 3),
      "| MAE:", round(median_mae, 3),
      "| RMSE:", round(root_mean_squared_error(y_test, median_predictions), 3))
print("Lower baseline MAE:", "Mean" if mean_mae < median_mae else "Median" if median_mae < mean_mae else "Tie")
print("The median minimizes absolute errors on training data; test-set results may vary.")

# --------------------------------
# 4) Train five TF-IDF regression pipelines
# --------------------------------
models = {
    "1) TF-IDF + Linear Regression": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("model", LinearRegression()),
    ]),
    "2) TF-IDF + Ridge (alpha=0.1)": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("model", Ridge(alpha=0.1)),
    ]),
    "3) TF-IDF + Ridge (alpha=1)": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("model", Ridge(alpha=1)),
    ]),
    "4) TF-IDF + Ridge (alpha=10)": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("model", Ridge(alpha=10)),
    ]),
    "5) TF-IDF + stopwords + Ridge (alpha=1)": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("model", Ridge(alpha=1)),
    ]),
}

comparison = []
test_predictions = {}

print("\n=== 4) TRAIN FIVE REGRESSION PIPELINES ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_predictions[name] = test_pred
    comparison.append({
        "Model": name,
        "Train MAE": mean_absolute_error(y_train, train_pred),
        "Test MAE": mean_absolute_error(y_test, test_pred),
        "Test RMSE": root_mean_squared_error(y_test, test_pred),
        "Test R2": r2_score(y_test, test_pred),
    })
    print(name)
    print(" Training MAE:", round(comparison[-1]["Train MAE"], 3))
    print(" Test MAE:    ", round(comparison[-1]["Test MAE"], 3))
    print(" Test RMSE:   ", round(comparison[-1]["Test RMSE"], 3))
    print(" Test R2:     ", round(comparison[-1]["Test R2"], 3))

# --------------------------------
# 5) Compare the training and test errors
# --------------------------------
comparison_df = pd.DataFrame(comparison).set_index("Model")
comparison_df["MAE gap"] = comparison_df["Test MAE"] - comparison_df["Train MAE"]
print("\n=== 5) COMPARISON TABLE ===")
print(comparison_df.round(4).to_string())
print("Largest test-minus-training MAE gap:", comparison_df["MAE gap"].idxmax())
print("Ridge gap as alpha increases:")
for name in list(models)[1:4]:
    print(name, "->", round(comparison_df.loc[name, "MAE gap"], 4))
print("Selecting alpha using final test scores leaks test information into model selection.")
print("Choose alpha using a validation set or cross-validation on training data instead.")

model3_name = "3) TF-IDF + Ridge (alpha=1)"
model5_name = "5) TF-IDF + stopwords + Ridge (alpha=1)"
model3 = models[model3_name]
model5 = models[model5_name]
model3_predictions = test_predictions[model3_name]

# --------------------------------
# 6) Check MAE and RMSE for five test reviews by hand
# --------------------------------
actual_five = y_test.to_numpy()[:5]
predicted_five = model3_predictions[:5]
errors = predicted_five - actual_five
absolute_errors = np.abs(errors)
squared_errors = errors ** 2
manual_mae = absolute_errors.sum() / 5
manual_rmse = np.sqrt(squared_errors.sum() / 5)

print("\n=== 6) MANUAL METRICS ON THE FIRST FIVE TEST REVIEWS ===")
for i in range(5):
    print("Review", i + 1, "| Actual:", round(actual_five[i], 6),
          "| Predicted:", round(predicted_five[i], 6),
          "| Error:", round(errors[i], 6),
          "| Absolute:", round(absolute_errors[i], 6),
          "| Squared:", round(squared_errors[i], 6))
print("Sum of absolute errors:", round(absolute_errors.sum(), 8))
print("Sum of squared errors: ", round(squared_errors.sum(), 8))
print("Manual MAE = sum(abs(error))/5:", round(manual_mae, 8))
print("sklearn MAE:                  ", round(mean_absolute_error(actual_five, predicted_five), 8))
print("Manual RMSE = sqrt(sum(error^2)/5):", round(manual_rmse, 8))
print("sklearn RMSE:                       ", round(root_mean_squared_error(actual_five, predicted_five), 8))
print("MAE matches:", np.isclose(manual_mae, mean_absolute_error(actual_five, predicted_five)))
print("RMSE matches:", np.isclose(manual_rmse, root_mean_squared_error(actual_five, predicted_five)))

# --------------------------------
# 7) Clip the model 3 predictions to the hotel scale
# --------------------------------
clipped = np.clip(model3_predictions, LOWEST_SCORE, HIGHEST_SCORE)
print("\n=== 7) KEEP SCORES BETWEEN 2.5 AND 10 ===")
print("Original minimum:", round(model3_predictions.min(), 4),
      "| Original maximum:", round(model3_predictions.max(), 4))
print("Out-of-range predictions:", np.count_nonzero(clipped != model3_predictions))
print("Before clipping | MAE:", round(mean_absolute_error(y_test, model3_predictions), 4),
      "| RMSE:", round(root_mean_squared_error(y_test, model3_predictions), 4),
      "| R2:", round(r2_score(y_test, model3_predictions), 4))
print("After clipping  | MAE:", round(mean_absolute_error(y_test, clipped), 4),
      "| RMSE:", round(root_mean_squared_error(y_test, clipped), 4),
      "| R2:", round(r2_score(y_test, clipped), 4))
print("Within 1 point:", round((np.abs(clipped - y_test.to_numpy()) <= 1).mean() * 100, 2), "%")

# --------------------------------
# 8) Compare negated reviews with and without stopwords
# --------------------------------
negated_reviews = [
    "The breakfast was not fresh and the coffee was cold.",
    "The hotel was not quiet and nobody helped us sleep.",
    "The room was never properly cleaned and the towels were not replaced.",
]
print("\n=== 8) NEGATION: STOPWORDS KEPT VS REMOVED ===")
for review in negated_reviews:
    kept_score = model3.predict([review])[0]
    removed_score = model5.predict([review])[0]
    print("Review:", review)
    print(" Stopwords kept:   ", round(kept_score, 4))
    print(" Stopwords removed:", round(removed_score, 4))
print("English stopword removal can remove negations such as 'not' and 'no'.")
print("Changing these features can change predictions; compare measured errors too.")

# --------------------------------
# 9) Inspect the weights of model 3
# --------------------------------
features = model3.named_steps["tfidf"].get_feature_names_out()
weights = model3.named_steps["model"].coef_
order = np.argsort(weights)
negative_top = [(features[i], float(weights[i])) for i in order[:10]]
positive_top = [(features[i], float(weights[i])) for i in order[-10:][::-1]]

print("\n=== 9) WHAT RIDGE LEARNED ===")
print("Most negative features (word/phrase | weight):")
for word, weight in negative_top:
    print(" ", word, "|", round(weight, 4))
print("Most positive features (word/phrase | weight):")
for word, weight in positive_top:
    print(" ", word, "|", round(weight, 4))

# Prefer a surprising positive expression if one is present in the top features.
candidates = ["fault", "nothing", "couldn fault", "no complaints", "problem", "complaints", "negative", "but"]
top_features = [word for word, _ in positive_top + negative_top]
surprising_word = next((word for word in candidates if word in top_features), top_features[0])
matching_reviews = X_train[X_train.str.contains(r"\b" + re.escape(surprising_word) + r"\b", case=False, regex=True)]
print("Interesting feature:", surprising_word)
print("Its weight:", round(weights[np.where(features == surprising_word)[0][0]], 4))
print("Training examples containing the feature (up to three):")
for review in matching_reviews.head(3):
    print(" -", review[:350])
print("Interpret feature weights alongside the actual context; correlation is not causation.")

# --------------------------------
# 10) Inspect score bands and the largest errors
# --------------------------------
results = pd.DataFrame({"text": X_test.values, "true": y_test.values, "predicted": clipped})
results["error"] = results["predicted"] - results["true"]
results["score band"] = results["true"].round()

print("\n=== 10) ERROR ANALYSIS ===")
print("Average prediction for each true score band:")
print(results.groupby("score band")["predicted"].mean().round(3).to_string())
print("Five biggest overestimates:")
for _, row in results.sort_values("error", ascending=False).head(5).iterrows():
    print(" True:", row["true"], "| Predicted:", round(row["predicted"], 3),
          "| Error:", round(row["error"], 3), "| Review:", row["text"])
print("Five biggest underestimates:")
for _, row in results.sort_values("error").head(5).iterrows():
    print(" True:", row["true"], "| Predicted:", round(row["predicted"], 3),
          "| Error:", round(row["error"], 3), "| Review:", row["text"])
print("Ratings and review text can disagree; mixed reviews and short text are especially difficult.")

# --------------------------------
# 11) Predict five original hotel reviews with model 3
# --------------------------------
new_reviews = [
    "The room was spotless, the staff welcomed us warmly, and the ocean view was amazing.",
    "Excellent breakfast and comfortable beds made this a wonderful family holiday.",
    "The bathroom smelled terrible, the heating was broken, and no one fixed it.",
    "We could not sleep because of loud noise, and the room was dirty.",
    "The location was convenient and the staff friendly, but the wifi kept disconnecting.",
]
print("\n=== 11) NEW HOTEL REVIEWS ===")
for review in new_reviews:
    score = np.clip(model3.predict([review])[0], LOWEST_SCORE, HIGHEST_SCORE)
    print(" Predicted:", round(float(score), 4), "|", review)
