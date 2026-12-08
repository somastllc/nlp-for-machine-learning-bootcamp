# Hotel Sentiment Analysis
# Project 3: predict a hotel review score (2.5-10) from its text.
# Run the processing script first:
#   python code/hotel-data-processing.py
# Then run:
#   python code/hotel-sentiment-analysis.py

import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATA_PATH = "clean_hotel_review.csv"
RANDOM_STATE =7
TEST_SIZE = 0.20
LOWEST_SCORE = 2.5
HIGHEST_SCORE = 10.0


# --------------------------------
# 1) Load and explore the clean data
# --------------------------------
df = pd.read_csv(DATA_PATH)

print("\n=== 1) CLEAN DATASET ===")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("\nScore summary:")
print(df["score"].describe().round(2))
print("Different score values:", df["score"].nunique())


# --------------------------------
# 2) Train/test split
# --------------------------------
X = df["text"].fillna("")
y = df["score"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

print("\n=== 2) TRAIN/TEST SPLIT ===")
print("Training reviews:", len(X_train), "| mean score:", round(y_train.mean(), 3))
print("Test reviews:    ", len(X_test), "| mean score:", round(y_test.mean(), 3))



# --------------------------------
# 3) Baselines: training mean and median
# --------------------------------
mean_value = y_train.mean()
median_value = y_train.median()

mean_baseline = np.full(len(y_test), mean_value)
median_baseline = np.full(len(y_test), median_value)

print("\n=== 3) BASELINES ===")
print("Mean baseline prediction:", round(mean_value, 3))
print("  MAE :", round(mean_absolute_error(y_test, mean_baseline), 3))
print("  RMSE:", round(root_mean_squared_error(y_test, mean_baseline), 3))

print("Median baseline prediction:", round(median_value, 3))
print("  MAE :", round(mean_absolute_error(y_test, median_baseline), 3))
print("  RMSE:", round(root_mean_squared_error(y_test, median_baseline), 3))

if mean_absolute_error(y_test, mean_baseline) < mean_absolute_error(y_test, median_baseline):
    print("Lower MAE: mean baseline on this test split.")
elif mean_absolute_error(y_test, mean_baseline) > mean_absolute_error(y_test, median_baseline):
    print("Lower MAE: median baseline on this test split.")
else:
    print("Both baselines have the same MAE on this test split.")


# --------------------------------
# 4) Five TF-IDF regression pipelines
# --------------------------------
def make_pipeline(model, stop_words=None):
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                min_df=2,
                stop_words=stop_words,
            ),
        ),
        ("model", model),
    ])


models = {
    "1. LinearRegression": make_pipeline(LinearRegression()),
    "2. Ridge alpha=0.1": make_pipeline(Ridge(alpha=0.1)),
    "3. Ridge alpha=1": make_pipeline(Ridge(alpha=1)),
    "4. Ridge alpha=10": make_pipeline(Ridge(alpha=10)),
    "5. Ridge alpha=1 + stopwords": make_pipeline(
        Ridge(alpha=1), stop_words="english"
    ),
}

fitted_models = {}
predictions = {}
rows = []

print("\n=== 4) FIVE MODEL PIPELINES ===")
for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)

    train_predictions = pipeline.predict(X_train)
    test_predictions = pipeline.predict(X_test)

    train_mae = mean_absolute_error(y_train, train_predictions)
    test_mae = mean_absolute_error(y_test, test_predictions)
    test_rmse = root_mean_squared_error(y_test, test_predictions)
    test_r2 = r2_score(y_test, test_predictions)

    fitted_models[name] = pipeline
    predictions[name] = test_predictions

    rows.append({
        "Model": name,
        "Training MAE": train_mae,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test R2": test_r2,
    })

    print(f"\n{name}")
    print("  Training MAE:", round(train_mae, 4))
    print("  Test MAE:    ", round(test_mae, 4))
    print("  Test RMSE:   ", round(test_rmse, 4))
    print("  Test R2:     ", round(test_r2, 4))


# --------------------------------
# 5) Comparison table and overfitting
# --------------------------------
comparison = pd.DataFrame(rows).set_index("Model")
comparison["MAE gap (test - train)"] = (
    comparison["Test MAE"] - comparison["Training MAE"]
)

print("\n=== 5) MODEL COMPARISON ===")
print(comparison.round(4).to_string())




# --------------------------------
# 6) Calculate metrics by hand for first five test reviews
# --------------------------------
model3_name = "3. Ridge alpha=1"
model3 = fitted_models[model3_name]
model3_predictions = predictions[model3_name]

first_five_true = y_test.iloc[:5].to_numpy()
first_five_pred = model3_predictions[:5]
errors = first_five_pred - first_five_true

print("\n=== 6) MANUAL MAE AND RMSE: FIRST FIVE TEST REVIEWS ===")
for i, (actual, predicted, error) in enumerate(
    zip(first_five_true, first_five_pred, errors), start=1
):
    print(
        f"{i}. True={actual:.3f}, Predicted={predicted:.3f}, "
        f"Error=Predicted-True={error:.3f}, Absolute error={abs(error):.3f}"
    )

manual_mae = np.mean(np.abs(errors))
manual_rmse = np.sqrt(np.mean(errors ** 2))

library_mae = mean_absolute_error(first_five_true, first_five_pred)
library_rmse = root_mean_squared_error(first_five_true, first_five_pred)

print("Manual MAE  = (sum of absolute errors) / 5 =", round(manual_mae, 5))
print("Manual RMSE = sqrt(sum of squared errors / 5) =", round(manual_rmse, 5))
print("sklearn MAE:", round(library_mae, 5))
print("sklearn RMSE:", round(library_rmse, 5))
print("MAE matches:", np.isclose(manual_mae, library_mae))
print("RMSE matches:", np.isclose(manual_rmse, library_rmse))


# --------------------------------
# 7) Clip model 3 predictions to the valid score range
# --------------------------------
clipped_predictions = np.clip(
    model3_predictions, LOWEST_SCORE, HIGHEST_SCORE
)

print("\n=== 7) CLIPPING MODEL 3 PREDICTIONS ===")
print(
    "Lowest raw prediction:", round(model3_predictions.min(), 3),
    "| Highest raw prediction:", round(model3_predictions.max(), 3)
)
print("Raw MAE :", round(mean_absolute_error(y_test, model3_predictions), 4))
print("Raw RMSE:", round(root_mean_squared_error(y_test, model3_predictions), 4))
print("Raw R2  :", round(r2_score(y_test, model3_predictions), 4))
print("Clipped MAE :", round(mean_absolute_error(y_test, clipped_predictions), 4))
print("Clipped RMSE:", round(root_mean_squared_error(y_test, clipped_predictions), 4))
print("Clipped R2  :", round(r2_score(y_test, clipped_predictions), 4))
within_one = np.mean(np.abs(clipped_predictions - y_test.to_numpy()) <= 1) * 100
print("Predictions within 1 point of true score:", round(within_one, 2), "%")



# --------------------------------
# 8) Negation: model 3 vs model 5
# --------------------------------
model5_name = "5. Ridge alpha=1 + stopwords"
model5 = fitted_models[model5_name]

negated_reviews = [
    "The breakfast was not good and the coffee was cold.",
    "The room was not clean and the bathroom smelled bad.",
    "The staff were not rude; they were helpful and polite.",
]

print("\n=== 8) NEGATION: MODEL 3 VS MODEL 5 ===")
for review in negated_reviews:
    pred3 = np.clip(model3.predict([review])[0], LOWEST_SCORE, HIGHEST_SCORE)
    pred5 = np.clip(model5.predict([review])[0], LOWEST_SCORE, HIGHEST_SCORE)
    print("\nReview:", review)
    print("  Model 3 (keeps stopwords):", round(pred3, 3))
    print("  Model 5 (removes English stopwords):", round(pred5, 3))

print(
    'The English stop-word list removes words such as "not", "no" and '
    '"nothing". Removing "not" can turn the important phrase "not good" '
    'into a representation closer to "good", so negation can be lost.'
)


# --------------------------------
# 9) Inspect the words/features learned by model 3
# --------------------------------
vectorizer3 = model3.named_steps["tfidf"]
ridge3 = model3.named_steps["model"]
feature_names = vectorizer3.get_feature_names_out()
weights = ridge3.coef_
order = np.argsort(weights)

print("\n=== 9) WHAT MODEL 3 LEARNED ===")
print("10 features with the most negative weights:")
for index in order[:10]:
    print(f"  {feature_names[index]:<25} {weights[index]: .5f}")

print("\n10 features with the largest positive weights:")
for index in order[-10:][::-1]:
    print(f"  {feature_names[index]:<25} {weights[index]: .5f}")

# "fault" can be surprising because guests may write "couldn't fault anything".
# If it is not available, choose the strongest positive feature that appears
# in at least three training reviews.
surprising_word = "fault"
training_text = X_train.astype(str)

def reviews_containing(term):
    pattern = re.compile(r"\b" + re.escape(term) + r"\b", flags=re.IGNORECASE)
    return training_text[training_text.apply(lambda text: bool(pattern.search(text)))]

matching_reviews = reviews_containing(surprising_word)

if len(matching_reviews) < 3:
    for index in order[-10:][::-1]:
        candidate = feature_names[index].split()[0]
        candidate_reviews = reviews_containing(candidate)
        if len(candidate_reviews) >= 3:
            surprising_word = candidate
            matching_reviews = candidate_reviews
            break

print(f"\nThree training reviews containing '{surprising_word}':")
for review in matching_reviews.head(3):
    print(" -", review[:350])




# --------------------------------
# 10) Error analysis with clipped model 3 predictions
# --------------------------------
results = pd.DataFrame({
    "text": X_test,
    "true": y_test,
    "predicted": clipped_predictions,
})
results["error"] = results["predicted"] - results["true"]
results["score band"] = results["true"].round()

print("\n=== 10) ERROR ANALYSIS ===")
print("Average prediction for each rounded true-score band:")
print(results.groupby("score band")["predicted"].mean().round(3).to_string())

print("\nFive biggest overestimates (prediction is higher than true score):")
overestimates = results.sort_values("error", ascending=False).head(5)
for _, row in overestimates.iterrows():
    print(
        f"True={row['true']:.2f} | Predicted={row['predicted']:.2f} "
        f"| Error={row['error']:.2f} | Review={row['text'][:250]}"
    )

print("\nFive biggest underestimates (prediction is lower than true score):")
underestimates = results.sort_values("error", ascending=True).head(5)
for _, row in underestimates.iterrows():
    print(
        f"True={row['true']:.2f} | Predicted={row['predicted']:.2f} "
        f"| Error={row['error']:.2f} | Review={row['text'][:250]}"
    )



# --------------------------------
# 11) Predict five completely new reviews
# --------------------------------
new_reviews = [
    # Positive 1
    "The hotel was beautiful, the room was spotless, and every staff member was kind.",
    # Positive 2
    "Excellent breakfast, comfortable bed, quiet location, and wonderful service.",
    # Negative 1
    "The room was dirty, the shower was broken, and the staff ignored our complaints.",
    # Negative 2
    "Very noisy at night, uncomfortable mattress, cold food, and poor customer service.",
    # Mixed
    "The location was perfect and the staff were friendly, but the room was small and the Wi-Fi was unreliable.",
]

print("\n=== 11) FIVE NEW HOTEL REVIEWS ===")
for review in new_reviews:
    prediction = np.clip(
        model3.predict([review])[0], LOWEST_SCORE, HIGHEST_SCORE
    )
    print(f"Predicted score: {prediction:.2f} | Review: {review}")


