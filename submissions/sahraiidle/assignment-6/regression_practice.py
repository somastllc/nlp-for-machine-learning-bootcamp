import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATA_PATH = "dataset/clean_hotel_reviews_practice.csv"

RANDOM_STATE = 7
LOWEST_SCORE = 2.5
HIGHEST_SCORE = 10


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_mae = mean_absolute_error(y_train, train_predictions)
    test_mae = mean_absolute_error(y_test, test_predictions)
    test_rmse = rmse(y_test, test_predictions)
    test_r2 = r2_score(y_test, test_predictions)

    print(f"\n{name}")
    print("-" * len(name))
    print("Training MAE:", round(train_mae, 4))
    print("Test MAE:", round(test_mae, 4))
    print("Test RMSE:", round(test_rmse, 4))
    print("Test R2:", round(test_r2, 4))

    return {
        "name": name,
        "model": model,
        "train_mae": train_mae,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "test_predictions": test_predictions,
    }


print("=" * 70)
print("ASSIGNMENT 6: HOTEL REVIEW SCORE PREDICTION")
print("=" * 70)


# 1. Load the clean dataset
print("\n1. LOAD CLEAN DATASET")
print("-" * 40)

df = pd.read_csv(DATA_PATH)

print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Median words per review:", df["text"].str.split().str.len().median())
print("Different score values:", df["score"].nunique())
print("Mean score:", round(df["score"].mean(), 2))

long_reviews = df[df["text"].str.split().str.len() >= 20]

if len(long_reviews) > 0:
    high_score_reviews = long_reviews[long_reviews["score"] == 10]
    low_score_reviews = long_reviews[long_reviews["score"] <= 3]

    if len(high_score_reviews) > 0:
        print("\nExample high-score review:")
        print(high_score_reviews["text"].iloc[0])

    if len(low_score_reviews) > 0:
        print("\nExample low-score review:")
        print(low_score_reviews["text"].iloc[0])


# 2. Classification or regression
print("\n2. TARGET: CLASSIFICATION OR REGRESSION")
print("-" * 40)

print("Minimum score:", df["score"].min())
print("Maximum score:", df["score"].max())
print("Number of different scores:", df["score"].nunique())

print(
    "\nThe target is a numerical review score, so this project treats "
    "sentiment prediction as a regression problem."
)


# 3. Train/test split
print("\n3. TRAIN/TEST SPLIT")
print("-" * 40)

X = df["text"].astype(str)
y = df["score"].astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
)

print("Training reviews:", len(X_train))
print("Training mean score:", round(y_train.mean(), 3))
print("Training median score:", round(y_train.median(), 3))

print("Test reviews:", len(X_test))
print("Test mean score:", round(y_test.mean(), 3))
print("Test median score:", round(y_test.median(), 3))

print(
    "\nStratification is not used because the target is continuous numerical data "
    "rather than a class label."
)


# 4. Baselines
print("\n4. BASELINES")
print("-" * 40)

mean_prediction = np.full(len(y_test), y_train.mean())
median_prediction = np.full(len(y_test), y_train.median())

mean_mae = mean_absolute_error(y_test, mean_prediction)
mean_rmse = rmse(y_test, mean_prediction)

median_mae = mean_absolute_error(y_test, median_prediction)
median_rmse = rmse(y_test, median_prediction)

print("Mean baseline")
print("Prediction:", round(y_train.mean(), 3))
print("MAE:", round(mean_mae, 4))
print("RMSE:", round(mean_rmse, 4))

print("\nMedian baseline")
print("Prediction:", round(y_train.median(), 3))
print("MAE:", round(median_mae, 4))
print("RMSE:", round(median_rmse, 4))

if mean_mae < median_mae:
    print("\nLower MAE baseline: mean")
elif median_mae < mean_mae:
    print("\nLower MAE baseline: median")
else:
    print("\nBoth baselines have the same MAE.")


# Common TF-IDF settings
tfidf_settings = {
    "ngram_range": (1, 2),
    "min_df": 2,
}


# 5. Five models
print("\n5. FIVE REGRESSION PIPELINES")
print("-" * 40)

models = [
    (
        "Model 1: TF-IDF + Linear Regression",
        Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_settings)),
            ("model", LinearRegression()),
        ]),
    ),
    (
        "Model 2: TF-IDF + Ridge alpha=0.1",
        Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_settings)),
            ("model", Ridge(alpha=0.1)),
        ]),
    ),
    (
        "Model 3: TF-IDF + Ridge alpha=1",
        Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_settings)),
            ("model", Ridge(alpha=1)),
        ]),
    ),
    (
        "Model 4: TF-IDF + Ridge alpha=10",
        Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_settings)),
            ("model", Ridge(alpha=10)),
        ]),
    ),
    (
        "Model 5: TF-IDF + Ridge alpha=1 + English stopwords",
        Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    stop_words="english",
                ),
            ),
            ("model", Ridge(alpha=1)),
        ]),
    ),
]

model_results = []

for name, model in models:
    result = evaluate_model(
        name,
        model,
        X_train,
        X_test,
        y_train,
        y_test,
    )
    model_results.append(result)


# 6. Comparison table
print("\n6. MODEL COMPARISON")
print("-" * 40)

comparison = pd.DataFrame([
    {
        "Model": result["name"],
        "Train MAE": result["train_mae"],
        "Test MAE": result["test_mae"],
        "Test RMSE": result["test_rmse"],
        "Test R2": result["test_r2"],
    }
    for result in model_results
])

print(comparison.to_string(
    index=False,
    formatters={
        "Train MAE": "{:.4f}".format,
        "Test MAE": "{:.4f}".format,
        "Test RMSE": "{:.4f}".format,
        "Test R2": "{:.4f}".format,
    },
))

print(
    "\nThe largest training-to-test MAE gap indicates stronger overfitting."
)

for result in model_results[:4]:
    gap = result["test_mae"] - result["train_mae"]
    print(
        f"{result['name']} | train-test MAE gap: {gap:.4f}"
    )

print(
    "\nChoosing alpha from the test set is a form of test-set overfitting. "
    "A better approach is to use a validation set or cross-validation on the "
    "training data, then evaluate the selected model once on the untouched test set."
)


# 7. Metrics by hand using first five test reviews
print("\n7. METRICS BY HAND")
print("-" * 40)

model_3 = model_results[2]["model"]
model_3_predictions = model_results[2]["test_predictions"]

first_five_true = y_test.iloc[:5].to_numpy()
first_five_pred = model_3_predictions[:5]

errors = first_five_pred - first_five_true
absolute_errors = np.abs(errors)
squared_errors = errors ** 2

print("First five test reviews:")

for i in range(5):
    print(
        f"{i + 1}. True={first_five_true[i]:.2f}, "
        f"Predicted={first_five_pred[i]:.4f}, "
        f"Error={errors[i]:.4f}, "
        f"Absolute error={absolute_errors[i]:.4f}, "
        f"Squared error={squared_errors[i]:.4f}"
    )

hand_mae = absolute_errors.mean()
hand_rmse = np.sqrt(squared_errors.mean())

sklearn_mae = mean_absolute_error(first_five_true, first_five_pred)
sklearn_rmse = rmse(first_five_true, first_five_pred)

print("\nHand calculation:")
print("MAE:", round(hand_mae, 6))
print("RMSE:", round(hand_rmse, 6))

print("\nScikit-learn:")
print("MAE:", round(sklearn_mae, 6))
print("RMSE:", round(sklearn_rmse, 6))

print("\nMAE matches:", np.isclose(hand_mae, sklearn_mae))
print("RMSE matches:", np.isclose(hand_rmse, sklearn_rmse))


# 8. Keep predictions on the score scale
print("\n8. KEEP PREDICTIONS ON THE 2.5-10 SCALE")
print("-" * 40)

raw_model_3_predictions = model_3_predictions

print(
    "Lowest raw prediction:",
    round(raw_model_3_predictions.min(), 4),
)

print(
    "Highest raw prediction:",
    round(raw_model_3_predictions.max(), 4),
)

clipped_predictions = np.clip(
    raw_model_3_predictions,
    LOWEST_SCORE,
    HIGHEST_SCORE,
)

raw_mae = mean_absolute_error(y_test, raw_model_3_predictions)
raw_rmse = rmse(y_test, raw_model_3_predictions)
raw_r2 = r2_score(y_test, raw_model_3_predictions)

clipped_mae = mean_absolute_error(y_test, clipped_predictions)
clipped_rmse = rmse(y_test, clipped_predictions)
clipped_r2 = r2_score(y_test, clipped_predictions)

within_one = (
    np.abs(clipped_predictions - y_test.to_numpy()) <= 1
).mean() * 100

print("\nBefore clipping:")
print("MAE:", round(raw_mae, 4))
print("RMSE:", round(raw_rmse, 4))
print("R2:", round(raw_r2, 4))

print("\nAfter clipping:")
print("MAE:", round(clipped_mae, 4))
print("RMSE:", round(clipped_rmse, 4))
print("R2:", round(clipped_r2, 4))
print("Predictions within 1 point:", round(within_one, 2), "%")

if clipped_mae < raw_mae:
    print("\nClipping improved MAE.")
elif clipped_mae > raw_mae:
    print("\nClipping increased MAE.")
else:
    print("\nClipping did not change MAE.")


# 9. Negation
print("\n9. NEGATION")
print("-" * 40)

model_5 = model_results[4]["model"]

negated_reviews = [
    "The breakfast was not good.",
    "The room was not clean and the bed was not comfortable.",
    "The staff were not helpful and the location was not convenient.",
]

for review in negated_reviews:
    prediction_3 = model_3.predict([review])[0]
    prediction_5 = model_5.predict([review])[0]

    print("\nReview:", review)
    print("Model 3, stopwords kept:", round(prediction_3, 3))
    print("Model 5, stopwords removed:", round(prediction_5, 3))

print(
    "\nEnglish stopword removal can remove words such as 'not', 'no' and "
    "'nothing'. This can weaken the model's ability to distinguish 'good' "
    "from 'not good'."
)


# 10. What the model learned
print("\n10. WHAT MODEL 3 LEARNED")
print("-" * 40)

model_3_tfidf = model_3.named_steps["tfidf"]
model_3_ridge = model_3.named_steps["model"]

feature_names = model_3_tfidf.get_feature_names_out()
weights = model_3_ridge.coef_

order = weights.argsort()

negative_features = feature_names[order[:10]]
positive_features = feature_names[order[-10:][::-1]]

print("Top 10 features that lower the score:")
print(negative_features.tolist())

print("\nTop 10 features that raise the score:")
print(positive_features.tolist())

# Look for a potentially interesting context-dependent word.
candidate_words = [
    "fault",
    "problem",
    "issue",
    "nothing",
    "hotel",
    "stay",
    "location",
    "room",
]

surprising_word = None

for word in candidate_words:
    if word in feature_names:
        surprising_word = word
        break

if surprising_word is not None:
    word_index = np.where(feature_names == surprising_word)[0][0]
    word_weight = weights[word_index]

    print("\nSelected word for investigation:", surprising_word)
    print("Weight:", round(word_weight, 6))

    matching_reviews = X_train[
        X_train.str.lower().str.contains(
            rf"\b{surprising_word}\b",
            regex=True,
            na=False,
        )
    ]

    print("\nThree training reviews containing the word:")

    for review in matching_reviews.head(3):
        print("-", review)

    print(
        "\nThe weight should be interpreted together with the contexts "
        "in which the word appears, rather than treating the word as "
        "always positive or always negative."
    )
else:
    print("\nNo selected candidate word was found in the vocabulary.")


# 11. Error analysis
print("\n11. ERROR ANALYSIS")
print("-" * 40)

results = pd.DataFrame({
    "text": X_test.to_numpy(),
    "true": y_test.to_numpy(),
    "predicted": clipped_predictions,
})

results["error"] = results["predicted"] - results["true"]
results["score_band"] = results["true"].round()

print("Average prediction for each true score band:")

band_predictions = (
    results.groupby("score_band")["predicted"]
    .mean()
    .round(2)
)

print(band_predictions)

print("\nFive biggest overestimates:")

overestimates = results.sort_values(
    "error",
    ascending=False,
).head(5)

for _, row in overestimates.iterrows():
    print(
        "True:",
        row["true"],
        "| Predicted:",
        round(row["predicted"], 2),
        "| Error:",
        round(row["error"], 2),
        "|",
        row["text"][:250],
    )

print("\nFive biggest underestimates:")

underestimates = results.sort_values(
    "error",
    ascending=True,
).head(5)

for _, row in underestimates.iterrows():
    print(
        "True:",
        row["true"],
        "| Predicted:",
        round(row["predicted"], 2),
        "| Error:",
        round(row["error"], 2),
        "|",
        row["text"][:250],
    )


# 12. New reviews
print("\n12. NEW HOTEL REVIEWS")
print("-" * 40)

new_reviews = [
    "The hotel was excellent, the room was spotless and the staff were extremely friendly.",
    "Beautiful location, comfortable room and very helpful staff. I would definitely stay here again.",
    "The room was dirty, the bed was uncomfortable and the staff were rude.",
    "Terrible experience. The hotel was noisy, the room was not clean and the service was poor.",
    "The location was excellent and the staff were friendly, but the room was small and the breakfast was disappointing.",
]

for review in new_reviews:
    prediction = model_3.predict([review])[0]
    prediction = np.clip(
        prediction,
        LOWEST_SCORE,
        HIGHEST_SCORE,
    )

    print("\nPredicted score:", round(prediction, 2))
    print("Review:", review)


print("\n" + "=" * 70)
print("END OF ASSIGNMENT 6 PRACTICAL OUTPUT")
print("=" * 70)