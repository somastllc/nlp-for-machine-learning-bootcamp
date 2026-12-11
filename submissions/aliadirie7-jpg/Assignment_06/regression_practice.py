
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n========== STEP 1: LOAD CLEAN DATA ==========")
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE_DIR / "dataset" / "clean_hotel_reviews_practice.csv"
)

# Use 50,000 reviews for faster training
df = df.sample(n=50000, random_state=7)

print("Sampled dataset shape:", df.shape)

X = df["Review"]
y = df["Reviewer_Score"]

print("Dataset shape:", df.shape)

print("\n========== STEP 2: TRAIN TEST SPLIT ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\n========== STEP 3: TF-IDF ==========")

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    dtype=np.float32
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("Training TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape:", X_test_tfidf.shape)

print("\n========== STEP 4: BASELINE MODELS ==========")

mean_prediction = np.full(len(y_test), y_train.mean())
median_prediction = np.full(len(y_test), y_train.median())

for name, prediction in [
    ("Mean Baseline", mean_prediction),
    ("Median Baseline", median_prediction)
]:
    print(f"\n{name}")
    print("MAE:", mean_absolute_error(y_test, prediction))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, prediction)))
    print("R2:", r2_score(y_test, prediction))

print("\n========== STEP 5: TRAIN REGRESSION MODELS ==========")

models = {
    "Linear Regression": LinearRegression(),
    "Ridge alpha=0.1": Ridge(alpha=0.1),
    "Ridge alpha=1": Ridge(alpha=1.0),
    "Ridge alpha=10": Ridge(alpha=10.0)
}

results = {}
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train_tfidf, y_train)

    train_pred = np.clip(model.predict(X_train_tfidf), 2.5, 10)
    test_pred = np.clip(model.predict(X_test_tfidf), 2.5, 10)

    results[name] = {
        "Train MAE": mean_absolute_error(y_train, train_pred),
        "Test MAE": mean_absolute_error(y_test, test_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, test_pred)),
        "R2": r2_score(y_test, test_pred)
    }

    trained_models[name] = model

# Fifth model: Ridge with English stop words
print("\nTraining Ridge alpha=1 with English stop words...")

tfidf_stop = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    stop_words="english",
    dtype=np.float32
)

X_train_stop = tfidf_stop.fit_transform(X_train)
X_test_stop = tfidf_stop.transform(X_test)

stop_model = Ridge(alpha=1.0)
stop_model.fit(X_train_stop, y_train)

stop_train_pred = np.clip(stop_model.predict(X_train_stop), 2.5, 10)
stop_test_pred = np.clip(stop_model.predict(X_test_stop), 2.5, 10)

results["Ridge alpha=1 + stop words"] = {
    "Train MAE": mean_absolute_error(y_train, stop_train_pred),
    "Test MAE": mean_absolute_error(y_test, stop_test_pred),
    "RMSE": np.sqrt(mean_squared_error(y_test, stop_test_pred)),
    "R2": r2_score(y_test, stop_test_pred)
}

trained_models["Ridge alpha=1 + stop words"] = stop_model

print("\n========== STEP 6: MODEL COMPARISON ==========")

results_df = pd.DataFrame(results).T
print(results_df)

best_name = results_df["Test MAE"].idxmin()
best_model = trained_models[best_name]

print("\nBest model:", best_name)

if best_name == "Ridge alpha=1 + stop words":
    best_vectorizer = tfidf_stop
else:
    best_vectorizer = tfidf

print("\n========== STEP 7: FIRST FIVE PREDICTIONS ==========")

first_predictions = np.clip(
    best_model.predict(
        best_vectorizer.transform(X_test.iloc[:5])
    ), 2.5, 10
)

for i in range(5):
    actual = y_test.iloc[i]
    predicted = first_predictions[i]
    error = abs(actual - predicted)

    print(f"\nReview {i+1}")
    print("Actual rating:", actual)
    print("Predicted rating:", round(predicted, 2))
    print("Absolute error:", round(error, 2))

print("\n========== STEP 8: NEGATION EXAMPLES ==========")

examples = [
    "The hotel was good",
    "The hotel was not good",
    "The room was clean",
    "The room was not clean"
]

for review in examples:
    vector = best_vectorizer.transform([review])
    prediction = np.clip(best_model.predict(vector)[0], 2.5, 10)
    print(review, "=>", round(prediction, 2))

print("\n========== STEP 9: FEATURE WEIGHTS ==========")

if hasattr(best_model, "coef_"):
    feature_names = best_vectorizer.get_feature_names_out()
    coefficients = best_model.coef_

    top_positive = np.argsort(coefficients)[-10:][::-1]
    top_negative = np.argsort(coefficients)[:10]

    print("\nTop positive features:")
    for index in top_positive:
        print(feature_names[index], round(coefficients[index], 4))

    print("\nTop negative features:")
    for index in top_negative:
        print(feature_names[index], round(coefficients[index], 4))

print("\n========== STEP 10: ERROR ANALYSIS ==========")

errors = pd.DataFrame({
    "Review": X_test.iloc[:len(y_test)].values,
    "Actual": y_test.values,
    "Predicted": np.clip(
        best_model.predict(best_vectorizer.transform(X_test)),
        2.5, 10
    )
})

errors["Absolute_Error"] = abs(errors["Actual"] - errors["Predicted"])

print("Average absolute error:", round(errors["Absolute_Error"].mean(), 4))
print("\nFive largest prediction errors:")
print(errors.nlargest(5, "Absolute_Error")[["Actual", "Predicted", "Absolute_Error"]])

print("\n========== STEP 11: NEW REVIEW PREDICTIONS ==========")

new_reviews = [
    "The hotel was excellent and the staff were friendly",
    "The room was dirty and the service was terrible",
    "The location was perfect and breakfast was delicious",
    "The hotel was not good and the room was uncomfortable",
    "The staff were helpful but the room was noisy"
]

new_vectors = best_vectorizer.transform(new_reviews)
new_predictions = np.clip(best_model.predict(new_vectors), 2.5, 10)

for review, prediction in zip(new_reviews, new_predictions):
    print("\nReview:", review)
    print("Predicted rating:", round(prediction, 2))

print("\n========== ASSIGNMENT 6 COMPLETE ==========")
