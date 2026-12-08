"""
Assignment 6 - Part B
Train and evaluate hotel review score regression models.
Run:
    python regression_practice.py >> output.txt
"""
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = Path("dataset/clean_hotel_reviews_practice.csv")
TEST_SIZE = 0.2
RANDOM_STATE = 7

def heading(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)

def rmse(y_true, y_pred):
    # Compatible with both newer and older scikit-learn versions.
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

heading("LOAD CLEANED DATA AND TRAIN/TEST SPLIT")
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cleaned file not found: {DATA_PATH.resolve()}\n"
        "Run data_processing_practice.py first."
    )

data = pd.read_csv(DATA_PATH)
X = data["Review"].fillna("").astype(str)
y = pd.to_numeric(data["Reviewer_Score"], errors="coerce")
valid = y.notna()
X, y = X.loc[valid], y.loc[valid]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print(f"Training rows: {len(X_train):,} | mean score: {y_train.mean():.4f}")
print(f"Test rows:     {len(X_test):,} | mean score: {y_test.mean():.4f}")
print("stratify: not used because this is a continuous regression target, not class labels.")

heading("3) BASELINES")
baseline_predictions = {
    "Training mean": np.full(len(y_test), y_train.mean()),
    "Training median": np.full(len(y_test), y_train.median()),
}
for name, pred in baseline_predictions.items():
    print(
        f"{name:16s} | MAE: {mean_absolute_error(y_test, pred):.4f} "
        f"| RMSE: {rmse(y_test, pred):.4f}"
    )

heading("4) FIVE TF-IDF REGRESSION PIPELINES")
def make_vectorizer(remove_stopwords=False):
    kwargs = {"ngram_range": (1, 2), "min_df": 2}
    if remove_stopwords:
        kwargs["stop_words"] = "english"
    return TfidfVectorizer(**kwargs)

models = {
    "Model 1 - TF-IDF + LinearRegression": Pipeline([
        ("tfidf", make_vectorizer()),
        ("regressor", LinearRegression()),
    ]),
    "Model 2 - TF-IDF + Ridge(alpha=0.1)": Pipeline([
        ("tfidf", make_vectorizer()),
        ("regressor", Ridge(alpha=0.1)),
    ]),
    "Model 3 - TF-IDF + Ridge(alpha=1)": Pipeline([
        ("tfidf", make_vectorizer()),
        ("regressor", Ridge(alpha=1)),
    ]),
    "Model 4 - TF-IDF + Ridge(alpha=10)": Pipeline([
        ("tfidf", make_vectorizer()),
        ("regressor", Ridge(alpha=10)),
    ]),
    "Model 5 - TF-IDF stopwords + Ridge(alpha=1)": Pipeline([
        ("tfidf", make_vectorizer(remove_stopwords=True)),
        ("regressor", Ridge(alpha=1)),
    ]),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    results[name] = {
        "train_mae": mean_absolute_error(y_train, train_pred),
        "test_mae": mean_absolute_error(y_test, test_pred),
        "test_rmse": rmse(y_test, test_pred),
        "test_r2": r2_score(y_test, test_pred),
    }
    print(
        f"\n{name}\n"
        f"  Training MAE: {results[name]['train_mae']:.4f}\n"
        f"  Test MAE:     {results[name]['test_mae']:.4f}\n"
        f"  Test RMSE:    {results[name]['test_rmse']:.4f}\n"
        f"  Test R2:      {results[name]['test_r2']:.4f}"
    )

heading("5) MODEL COMPARISON TABLE")
comparison = pd.DataFrame(results).T
comparison.index.name = "Model"
print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))
comparison.to_csv("model_comparison_practice.csv")

heading("6) MANUAL METRICS FOR FIRST FIVE TEST REVIEWS - MODEL 3")
model3 = models["Model 3 - TF-IDF + Ridge(alpha=1)"]
first_five_text = X_test.iloc[:5]
first_five_true = y_test.iloc[:5].to_numpy()
first_five_pred = model3.predict(first_five_text)
errors = first_five_true - first_five_pred
absolute_errors = np.abs(errors)
squared_errors = errors ** 2
for i, (actual, predicted, error, absolute_error, squared_error) in enumerate(
    zip(first_five_true, first_five_pred, errors, absolute_errors, squared_errors), start=1
):
    print(
        f"{i}. actual={actual:.4f}, predicted={predicted:.4f}, "
        f"error(actual-predicted)={error:.4f}, "
        f"|error|={absolute_error:.4f}, error^2={squared_error:.4f}"
    )
manual_mae = absolute_errors.mean()
manual_rmse = np.sqrt(squared_errors.mean())
library_mae = mean_absolute_error(first_five_true, first_five_pred)
library_rmse = rmse(first_five_true, first_five_pred)
print(f"Manual MAE = ({' + '.join(f'{v:.4f}' for v in absolute_errors)}) / 5 = {manual_mae:.4f}")
print(f"Manual RMSE = sqrt(({' + '.join(f'{v:.4f}' for v in squared_errors)}) / 5) = {manual_rmse:.4f}")
print(f"sklearn MAE: {library_mae:.4f} | sklearn RMSE: {library_rmse:.4f}")
print(f"Manual/library match: {np.isclose(manual_mae, library_mae) and np.isclose(manual_rmse, library_rmse)}")

heading("7) CLIP MODEL 3 PREDICTIONS TO THE SCORE SCALE")
raw_pred = model3.predict(X_test)
print(f"Lowest raw prediction:  {raw_pred.min():.4f}")
print(f"Highest raw prediction: {raw_pred.max():.4f}")
clipped_pred = np.clip(raw_pred, 2.5, 10)
print(
    f"Clipped | MAE: {mean_absolute_error(y_test, clipped_pred):.4f} "
    f"| RMSE: {rmse(y_test, clipped_pred):.4f} "
    f"| R2: {r2_score(y_test, clipped_pred):.4f}"
)
within_one = np.mean(np.abs(y_test.to_numpy() - clipped_pred) <= 1.0)
print(f"Share within 1 score point: {within_one:.2%}")

heading("8) NEGATION: MODEL 3 VS MODEL 5")
negated_reviews = [
    "The breakfast was not good and the coffee was disappointing.",
    "The room was not clean and the bathroom was not comfortable.",
    "The staff were not helpful, but the location was not bad.",
]
model5 = models["Model 5 - TF-IDF stopwords + Ridge(alpha=1)"]
for review in negated_reviews:
    p3 = model3.predict([review])[0]
    p5 = model5.predict([review])[0]
    print(f"\nReview: {review}\n  Model 3 (stopwords kept): {p3:.4f}\n  Model 5 (stopwords removed): {p5:.4f}")

heading("9) WHAT MODEL 3 LEARNED: FEATURE COEFFICIENTS")
vectorizer3 = model3.named_steps["tfidf"]
ridge3 = model3.named_steps["regressor"]
terms = vectorizer3.get_feature_names_out()
weights = ridge3.coef_
coef_table = pd.DataFrame({"term": terms, "weight": weights})
print("\n10 most negative terms:")
print(coef_table.nsmallest(10, "weight").to_string(index=False))
print("\n10 most positive terms:")
print(coef_table.nlargest(10, "weight").sort_values("weight", ascending=False).to_string(index=False))

# Select the most extreme feature that appears in at least three training reviews.
candidate_terms = pd.concat([
    coef_table.nsmallest(30, "weight"),
    coef_table.nlargest(30, "weight")
]).drop_duplicates("term")
surprise_term = None
surprise_rows = None
for term in candidate_terms["term"]:
    matches = X_train[X_train.str.contains(r"(?i)\b" + __import__("re").escape(term) + r"\b", regex=True)]
    if len(matches) >= 3:
        surprise_term, surprise_rows = term, matches
        break
if surprise_term is not None:
    print(f"\nSelected term for interpretation: '{surprise_term}'")
    for i, review in enumerate(surprise_rows.head(3), start=1):
        print(f"Training review {i}: {review[:500]}")
else:
    print("\nNo top-weight term appeared in at least three training reviews.")

heading("10) ERROR ANALYSIS USING CLIPPED MODEL 3 PREDICTIONS")
error_frame = pd.DataFrame({
    "review": X_test.to_numpy(),
    "actual": y_test.to_numpy(),
    "predicted": clipped_pred,
})
error_frame["rounded_true_score"] = np.rint(error_frame["actual"]).astype(int)
error_frame["error"] = error_frame["predicted"] - error_frame["actual"]
print("Average prediction for each rounded true-score band:")
print(error_frame.groupby("rounded_true_score")["predicted"].mean().to_string())

print("\n5 biggest overestimates (prediction - actual):")
for _, row in error_frame.nlargest(5, "error").iterrows():
    print(f"actual={row.actual:.2f}, predicted={row.predicted:.2f}, error={row.error:+.2f} | {row.review[:350]}")

print("\n5 biggest underestimates (prediction - actual):")
for _, row in error_frame.nsmallest(5, "error").iterrows():
    print(f"actual={row.actual:.2f}, predicted={row.predicted:.2f}, error={row.error:+.2f} | {row.review[:350]}")

heading("11) FIVE NEW HOTEL REVIEWS")
new_reviews = [
    "The room was spotless, the bed was comfortable, and the staff were friendly.",
    "Excellent breakfast, beautiful views, and a very convenient location.",
    "The room was dirty, the shower did not work, and nobody helped us.",
    "The staff were rude and the noise from the street made it difficult to sleep.",
    "The location was excellent and the staff were kind, but the room was small and breakfast was disappointing.",
]
new_predictions = np.clip(model3.predict(new_reviews), 2.5, 10)
for i, (review, prediction) in enumerate(zip(new_reviews, new_predictions), start=1):
    print(f"{i}. Predicted score: {prediction:.2f} | {review}")


