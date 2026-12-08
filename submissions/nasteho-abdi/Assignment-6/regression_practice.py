import re
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==================================================
# FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).parent
DATASET_FILE = BASE_DIR / "dataset" / "clean_hotel_reviews_practice.csv"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "output.txt"


# ==================================================
# SAVE OUTPUT TO TERMINAL AND output.txt
# ==================================================

class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def heading(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def calculate_metrics(y_true, predictions):
    mae = mean_absolute_error(y_true, predictions)
    rmse = np.sqrt(mean_squared_error(y_true, predictions))
    r2 = r2_score(y_true, predictions)

    return mae, rmse, r2


# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    # Load dataset
    heading("STEP 1: LOAD CLEANED HOTEL REVIEWS DATASET")

    df = pd.read_csv(DATASET_FILE)

    df["Review"] = df["Review"].fillna("").astype(str)
    df["Reviewer_Score"] = pd.to_numeric(
        df["Reviewer_Score"], errors="coerce"
    )

    df = df.dropna(subset=["Reviewer_Score"])

    X = df["Review"]
    y = df["Reviewer_Score"]

    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nScore statistics:")
    print(y.describe())

    # ==================================================
    # STEP 2: TRAIN TEST SPLIT
    # ==================================================

    heading("STEP 2: TRAIN TEST SPLIT")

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

    # ==================================================
    # STEP 3: BASELINE MODELS
    # ==================================================

    heading("STEP 3: MEAN AND MEDIAN BASELINES")

    mean_prediction = np.full(len(y_test), y_train.mean())
    median_prediction = np.full(len(y_test), y_train.median())

    baselines = {
        "Mean Baseline": mean_prediction,
        "Median Baseline": median_prediction
    }

    for name, predictions in baselines.items():
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        print(f"\n{name}")
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))

    # ==================================================
    # STEP 4: FIVE REGRESSION MODELS
    # ==================================================

    heading("STEP 4: TRAIN FIVE REGRESSION MODELS")

    models = {
        "Model 1 - Linear Regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2
            )),
            ("model", LinearRegression())
        ]),

        "Model 2 - Ridge alpha 0.1": Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2
            )),
            ("model", Ridge(alpha=0.1))
        ]),

        "Model 3 - Ridge alpha 1": Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2
            )),
            ("model", Ridge(alpha=1.0))
        ]),

        "Model 4 - Ridge alpha 10": Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2
            )),
            ("model", Ridge(alpha=10.0))
        ]),

        "Model 5 - Ridge alpha 1 English Stopwords": Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                stop_words="english"
            )),
            ("model", Ridge(alpha=1.0))
        ])
    }

    results = []
    predictions = {}

    for name, pipeline in models.items():

        print(f"\nTraining {name}...")

        pipeline.fit(X_train, y_train)

        train_predictions = pipeline.predict(X_train)
        test_predictions = pipeline.predict(X_test)

        predictions[name] = test_predictions

        train_mae = mean_absolute_error(
            y_train, train_predictions
        )

        test_mae, test_rmse, test_r2 = calculate_metrics(
            y_test, test_predictions
        )

        results.append({
            "Model": name,
            "Train MAE": train_mae,
            "Test MAE": test_mae,
            "Test RMSE": test_rmse,
            "Test R2": test_r2
        })

        print("Train MAE:", round(train_mae, 4))
        print("Test MAE:", round(test_mae, 4))
        print("Test RMSE:", round(test_rmse, 4))
        print("Test R2:", round(test_r2, 4))

    # ==================================================
    # STEP 5: MODEL COMPARISON
    # ==================================================

    heading("STEP 5: MODEL COMPARISON TABLE")

    comparison = pd.DataFrame(results)
    print(comparison.round(4).to_string(index=False))

    # Model 3
    model3_name = "Model 3 - Ridge alpha 1"
    model3_predictions = predictions[model3_name]

    # ==================================================
    # STEP 6: MANUAL ERROR CALCULATION
    # ==================================================

    heading("STEP 6: FIRST FIVE TEST PREDICTIONS")

    first_five = pd.DataFrame({
        "Review": X_test.iloc[:5].values,
        "Actual Score": y_test.iloc[:5].values,
        "Predicted Score": model3_predictions[:5]
    })

    first_five["Error"] = (
        first_five["Actual Score"] -
        first_five["Predicted Score"]
    )

    first_five["Absolute Error"] = first_five["Error"].abs()
    first_five["Squared Error"] = first_five["Error"] ** 2

    print(first_five.to_string(index=False))

    manual_mae = first_five["Absolute Error"].mean()
    manual_rmse = np.sqrt(first_five["Squared Error"].mean())

    print("\nManual MAE:", round(manual_mae, 4))
    print("Manual RMSE:", round(manual_rmse, 4))

    # ==================================================
    # STEP 7: PREDICTION RANGE
    # ==================================================

    heading("STEP 7: PREDICTION RANGE")

    print("Minimum prediction:", round(model3_predictions.min(), 4))
    print("Maximum prediction:", round(model3_predictions.max(), 4))

    # ==================================================
    # STEP 8: CLIPPING PREDICTIONS
    # ==================================================

    heading("STEP 8: CLIP PREDICTIONS BETWEEN 2.5 AND 10")

    clipped_predictions = np.clip(
        model3_predictions,
        2.5,
        10
    )

    clipped_mae = mean_absolute_error(
        y_test, clipped_predictions
    )

    clipped_rmse = np.sqrt(
        mean_squared_error(y_test, clipped_predictions)
    )

    within_one = np.abs(
        y_test.values - clipped_predictions
    ) <= 1

    within_one_share = within_one.mean()

    print("Clipped minimum:", clipped_predictions.min())
    print("Clipped maximum:", clipped_predictions.max())
    print("Clipped MAE:", round(clipped_mae, 4))
    print("Clipped RMSE:", round(clipped_rmse, 4))
    print("Predictions within 1 point:", round(within_one_share, 4))
    print("Percentage within 1 point:", round(within_one_share * 100, 2), "%")

    # ==================================================
    # STEP 9: NEGATION COMPARISON
    # ==================================================

    heading("STEP 9: NEGATION COMPARISON - MODELS 3 AND 5")

    model5_name = "Model 5 - Ridge alpha 1 English Stopwords"

    negation_mask = X_test.str.contains(
        r"\b(not|no|never|neither|nor|nothing|hardly)\b",
        case=False,
        regex=True,
        na=False
    )

    print("Reviews containing negation:", negation_mask.sum())

    if negation_mask.sum() > 0:

        negation_results = pd.DataFrame({
            "Review": X_test[negation_mask].values,
            "Actual Score": y_test[negation_mask].values,
            "Model 3": predictions[model3_name][negation_mask.values],
            "Model 5": predictions[model5_name][negation_mask.values]
        })

        print("\nFirst 10 negation examples:")
        print(negation_results.head(10).to_string(index=False))

        print("\nModel 3 negation MAE:",
              round(mean_absolute_error(
                  y_test[negation_mask],
                  predictions[model3_name][negation_mask.values]
              ), 4))

        print("Model 5 negation MAE:",
              round(mean_absolute_error(
                  y_test[negation_mask],
                  predictions[model5_name][negation_mask.values]
              ), 4))

    else:
        print("No negation reviews found in the test set.")

    # ==================================================
    # STEP 10: MODEL 3 LEARNED WEIGHTS
    # ==================================================

    heading("STEP 10: MODEL 3 LEARNED WORD WEIGHTS")

    vectorizer = models[model3_name].named_steps["tfidf"]
    ridge_model = models[model3_name].named_steps["model"]

    feature_names = vectorizer.get_feature_names_out()
    coefficients = ridge_model.coef_

    weights = pd.DataFrame({
        "Word/Phrase": feature_names,
        "Weight": coefficients
    })

    print("\nTop 20 positive words/phrases:")
    print(
        weights.sort_values("Weight", ascending=False)
        .head(20).to_string(index=False)
    )

    print("\nTop 20 negative words/phrases:")
    print(
        weights.sort_values("Weight", ascending=True)
        .head(20).to_string(index=False)
    )

    # ==================================================
    # STEP 11: EXAMPLE REVIEWS
    # ==================================================

    heading("STEP 11: EXAMPLE REVIEWS")

    example_reviews = pd.DataFrame({
        "Review": X_test.values,
        "Actual Score": y_test.values,
        "Predicted Score": model3_predictions
    })

    print("\nReviews with highest predicted scores:")
    print(
        example_reviews.sort_values(
            "Predicted Score", ascending=False
        ).head(3).to_string(index=False)
    )

    print("\nReviews with lowest predicted scores:")
    print(
        example_reviews.sort_values(
            "Predicted Score", ascending=True
        ).head(3).to_string(index=False)
    )

    # ==================================================
    # STEP 12: CLIPPED ERROR ANALYSIS
    # ==================================================

    heading("STEP 12: CLIPPED ERROR ANALYSIS")

    error_df = pd.DataFrame({
        "Review": X_test.values,
        "Actual Score": y_test.values,
        "Predicted Score": clipped_predictions
    })

    error_df["Rounded Actual Score"] = (
        error_df["Actual Score"].round()
    )

    error_df["Error"] = (
        error_df["Actual Score"] -
        error_df["Predicted Score"]
    )

    error_df["Absolute Error"] = error_df["Error"].abs()

    print("\nMAE by rounded actual score:")
    print(
        error_df.groupby("Rounded Actual Score")[
            "Absolute Error"
        ].mean().round(4).to_string()
    )

    print("\nFive largest overestimates:")
    print(
        error_df.sort_values(
            "Error", ascending=True
        ).head(5).to_string(index=False)
    )

    print("\nFive largest underestimates:")
    print(
        error_df.sort_values(
            "Error", ascending=False
        ).head(5).to_string(index=False)
    )

    # ==================================================
    # STEP 13: FIVE NEW REVIEWS
    # ==================================================

    heading("STEP 13: PREDICT FIVE NEW HOTEL REVIEWS")

    new_reviews = [
        "The hotel was excellent and the staff were very friendly",
        "The room was dirty and the service was terrible",
        "The location was perfect and breakfast was amazing",
        "The staff were rude and the room was very noisy",
        "The hotel was comfortable but the food was expensive"
    ]

    new_predictions = models[model3_name].predict(new_reviews)

    new_results = pd.DataFrame({
        "New Review": new_reviews,
        "Predicted Score": new_predictions,
        "Clipped Score": np.clip(new_predictions, 2.5, 10)
    })

    print(new_results.round(3).to_string(index=False))

    # ==================================================
    # FINAL SUMMARY
    # ==================================================

    heading("FINAL SUMMARY")

    print("Original cleaned dataset:", df.shape)
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Best model by test MAE:",
          comparison.sort_values("Test MAE").iloc[0]["Model"])
    print("Model 3 clipped MAE:", round(clipped_mae, 4))
    print("Model 3 clipped RMSE:", round(clipped_rmse, 4))

    print("\nREGRESSION PRACTICE COMPLETED SUCCESSFULLY!")


# ==================================================
# RUN PROGRAM AND SAVE FULL OUTPUT
# ==================================================

if __name__ == "__main__":

    with open(OUTPUT_FILE, "a", encoding="utf-8") as file:
        import sys

        original_stdout = sys.stdout
        sys.stdout = Tee(original_stdout, file)

        try:
            main()
        finally:
            sys.stdout = original_stdout

    print(f"\nFull output saved to: {OUTPUT_FILE}")