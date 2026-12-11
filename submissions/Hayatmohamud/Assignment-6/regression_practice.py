import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_ASSIGNMENT_DIR = (
    r"c:\Users\Sowda\Downloads\nlp-for-machine-learning-bootcamp\submissions\Hayatmohamud\Assignment-6"
)


def resolve_clean_dataset_path() -> str:
    candidates = [
        os.path.join(BASE_ASSIGNMENT_DIR, "clean data", "clean_hotel_reviews_practice.csv"),
        os.path.join("clean data", "clean_hotel_reviews_practice.csv"),
        os.path.join(BASE_ASSIGNMENT_DIR, "clean_hotel_reviews_practice.csv"),
        "clean_hotel_reviews_practice.csv",
        os.path.join(BASE_ASSIGNMENT_DIR, "dataset", "clean_hotel_reviews_practice.csv"),
        os.path.join("dataset", "clean_hotel_reviews_practice.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Ma la helin clean_hotel_reviews_practice.csv. Marka hore socodsii data_processing_practice.py."
    )


def main() -> None:
    data_path = resolve_clean_dataset_path()
    df = pd.read_csv(data_path)

    print("=" * 70)
    print("TASK 2 (PART 2): TRAIN / TEST SPLIT")
    print("=" * 70)
    print(f"Loaded cleaned dataset from: {data_path}")

    X = df["review_text"].fillna("").astype(str)
    y = df["Reviewer_Score"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7
    )

    print(f"Training set size: {len(X_train)} | Mean score: {y_train.mean():.4f}")
    print(f"Test set size:     {len(X_test)} | Mean score: {y_test.mean():.4f}\n")

    print("=" * 70)
    print("TASK 3: BASELINE MODELS")
    print("=" * 70)

    train_mean = float(y_train.mean())
    train_median = float(y_train.median())

    mean_preds = np.full(shape=len(y_test), fill_value=train_mean)
    median_preds = np.full(shape=len(y_test), fill_value=train_median)

    mean_mae = mean_absolute_error(y_test, mean_preds)
    mean_rmse = root_mean_squared_error(y_test, mean_preds)

    median_mae = mean_absolute_error(y_test, median_preds)
    median_rmse = root_mean_squared_error(y_test, median_preds)

    print(
        f"Mean Baseline   (pred = {train_mean:.4f}) -> "
        f"Test MAE: {mean_mae:.4f} | Test RMSE: {mean_rmse:.4f}"
    )
    print(
        f"Median Baseline (pred = {train_median:.4f}) -> "
        f"Test MAE: {median_mae:.4f} | Test RMSE: {median_rmse:.4f}\n"
    )

    print("=" * 70)
    print("TASK 4 & 5: FIVE REGRESSION PIPELINES")
    print("=" * 70)

    models = {
        "1. TF-IDF + LinearRegression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ("reg", LinearRegression()),
        ]),
        "2. TF-IDF + Ridge(alpha=0.1)": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ("reg", Ridge(alpha=0.1)),
        ]),
        "3. TF-IDF + Ridge(alpha=1)": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ("reg", Ridge(alpha=1.0)),
        ]),
        "4. TF-IDF + Ridge(alpha=10)": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ("reg", Ridge(alpha=10.0)),
        ]),
        "5. TF-IDF (stop_words='english') + Ridge(alpha=1)": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")),
            ("reg", Ridge(alpha=1.0)),
        ]),
    }

    results = []
    fitted_models = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        train_preds = pipe.predict(X_train)
        test_preds = pipe.predict(X_test)

        train_mae = mean_absolute_error(y_train, train_preds)
        test_mae = mean_absolute_error(y_test, test_preds)
        test_rmse = root_mean_squared_error(y_test, test_preds)
        test_r2 = r2_score(y_test, test_preds)

        results.append({
            "Model": name,
            "Train MAE": train_mae,
            "Test MAE": test_mae,
            "Gap (Test - Train)": test_mae - train_mae,
            "Test RMSE": test_rmse,
            "Test R2": test_r2,
        })

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()

    model_3 = fitted_models["3. TF-IDF + Ridge(alpha=1)"]
    model_5 = fitted_models["5. TF-IDF (stop_words='english') + Ridge(alpha=1)"]
    test_preds_m3 = model_3.predict(X_test)

    print("=" * 70)
    print("TASK 6: METRICS BY HAND (FIRST 5 TEST REVIEWS, MODEL 3)")
    print("=" * 70)

    y_true_5 = y_test.iloc[:5].to_numpy()
    y_pred_5 = test_preds_m3[:5]

    abs_errors = []
    sq_errors = []
    for i in range(5):
        err = float(y_pred_5[i] - y_true_5[i])
        abs_err = abs(err)
        sq_err = err ** 2
        abs_errors.append(abs_err)
        sq_errors.append(sq_err)
        print(
            f"Review {i + 1}: True = {y_true_5[i]:.2f}, Pred = {y_pred_5[i]:.4f}, "
            f"Error (Pred - True) = {err:+.4f}, |Error| = {abs_err:.4f}, Error^2 = {sq_err:.4f}"
        )

    hand_mae = sum(abs_errors) / 5.0
    hand_rmse = (sum(sq_errors) / 5.0) ** 0.5

    sk_mae = mean_absolute_error(y_true_5, y_pred_5)
    sk_rmse = root_mean_squared_error(y_true_5, y_pred_5)

    print(f"\nHand-calculated MAE:  {hand_mae:.6f} | sklearn MAE:  {sk_mae:.6f}")
    print(f"Hand-calculated RMSE: {hand_rmse:.6f} | sklearn RMSE: {sk_rmse:.6f}\n")

    print("=" * 70)
    print("TASK 7: CLIPPING PREDICTIONS TO [2.5, 10.0] (MODEL 3)")
    print("=" * 70)

    print(f"Unclipped min prediction: {test_preds_m3.min():.4f}")
    print(f"Unclipped max prediction: {test_preds_m3.max():.4f}")

    clipped_preds_m3 = np.clip(test_preds_m3, 2.5, 10.0)
    clipped_mae = mean_absolute_error(y_test, clipped_preds_m3)
    clipped_rmse = root_mean_squared_error(y_test, clipped_preds_m3)
    clipped_r2 = r2_score(y_test, clipped_preds_m3)
    within_1_point = (np.abs(y_test.to_numpy() - clipped_preds_m3) <= 1.0).mean() * 100

    print(f"Clipped Test MAE:  {clipped_mae:.4f}")
    print(f"Clipped Test RMSE: {clipped_rmse:.4f}")
    print(f"Clipped Test R2:   {clipped_r2:.4f}")
    print(f"Share of clipped predictions within 1.0 point of true score: {within_1_point:.2f}%\n")

    print("=" * 70)
    print("TASK 8: NEGATION COMPARISON (MODEL 3 VS. MODEL 5)")
    print("=" * 70)

    negated_reviews = [
        "The breakfast was not good and the coffee was not hot.",
        "The room was not clean at all and the staff were not helpful.",
        "I would not recommend this hotel, the bed was not comfortable.",
    ]

    preds_m3_neg = model_3.predict(negated_reviews)
    preds_m5_neg = model_5.predict(negated_reviews)

    for rev, p3, p5 in zip(negated_reviews, preds_m3_neg, preds_m5_neg):
        print(f"Review: '{rev}'")
        print(f"  Model 3 (keep stop words):   {p3:.4f}")
        print(f"  Model 5 (remove stop words): {p5:.4f}\n")

    print("=" * 70)
    print("TASK 9: TOP POSITIVE AND NEGATIVE FEATURE WEIGHTS (MODEL 3)")
    print("=" * 70)

    vec = model_3.named_steps["tfidf"]
    reg = model_3.named_steps["reg"]
    feature_names = np.array(vec.get_feature_names_out())
    coefs = reg.coef_

    top_neg_idx = np.argsort(coefs)[:10]
    top_pos_idx = np.argsort(coefs)[-10:][::-1]

    print("10 Most Negative Features:")
    for idx in top_neg_idx:
        print(f"  {feature_names[idx]:<25} {coefs[idx]:+.4f}")

    print("\n10 Most Positive Features:")
    for idx in top_pos_idx:
        print(f"  {feature_names[idx]:<25} {coefs[idx]:+.4f}")

    candidate_words = [
        w
        for w in np.concatenate([feature_names[top_neg_idx], feature_names[top_pos_idx]])
        if " " not in w and w.isalpha()
    ]
    target_word = candidate_words[0] if candidate_words else feature_names[top_neg_idx[0]]
    print(f"\nSample training reviews containing '{target_word}':")
    matching_mask = X_train.str.contains(rf"\b{target_word}\b", case=False, regex=True)
    sample_matches = pd.DataFrame(
        {"Score": y_train[matching_mask], "Review": X_train[matching_mask]}
    ).head(3)
    for _, row in sample_matches.iterrows():
        print(f"  [Score: {row['Score']:.1f}] {row['Review'][:220]}")
    print()

    print("=" * 70)
    print("TASK 10: ERROR ANALYSIS (CLIPPED MODEL 3)")
    print("=" * 70)

    analysis_df = pd.DataFrame({
        "review_text": X_test.to_numpy(),
        "true_score": y_test.to_numpy(),
        "pred_score": clipped_preds_m3,
    })
    analysis_df["error"] = analysis_df["pred_score"] - analysis_df["true_score"]
    analysis_df["true_band"] = analysis_df["true_score"].round().astype(int)

    print("Average clipped prediction by rounded true score band:")
    band_summary = analysis_df.groupby("true_band").agg(
        count=("true_score", "count"),
        mean_true=("true_score", "mean"),
        mean_pred=("pred_score", "mean"),
    )
    print(band_summary.to_string(float_format=lambda x: f"{x:.4f}"))
    print()

    print("5 Biggest Overestimates (Pred >> True):")
    biggest_over = analysis_df.sort_values(by="error", ascending=False).head(5)
    for _, row in biggest_over.iterrows():
        print(
            f"  True: {row['true_score']:.1f} | Pred: {row['pred_score']:.2f} | "
            f"Diff: {row['error']:+.2f}"
        )
        print(f"  Text: {row['review_text'][:220]}\n")

    print("5 Biggest Underestimates (Pred << True):")
    biggest_under = analysis_df.sort_values(by="error", ascending=True).head(5)
    for _, row in biggest_under.iterrows():
        print(
            f"  True: {row['true_score']:.1f} | Pred: {row['pred_score']:.2f} | "
            f"Diff: {row['error']:+.2f}"
        )
        print(f"  Text: {row['review_text'][:220]}\n")

    print("=" * 70)
    print("TASK 11: FIVE NEW HOTEL REVIEWS (CLIPPED MODEL 3)")
    print("=" * 70)

    new_reviews = [
        (
            "Positive 1",
            "Absolutely wonderful stay! The staff were warm and welcoming, "
            "the room was spotless, and the breakfast buffet was delicious.",
        ),
        (
            "Positive 2",
            "Perfect location right next to the train station. Quiet, modern room "
            "with a super comfortable bed and great shower pressure.",
        ),
        (
            "Negative 1",
            "Terrible experience. The air conditioning was broken, the bathroom "
            "smelled like mold, and the receptionist was rude when we asked for help.",
        ),
        (
            "Negative 2",
            "Overpriced and dirty. Stained sheets, noisy street outside all night, "
            "and slow Wi-Fi that kept disconnecting.",
        ),
        (
            "Mixed 1",
            "Great location and very friendly front desk staff, but the room was "
            "tiny, dated, and the Wi-Fi barely worked.",
        ),
    ]

    new_texts = [r[1] for r in new_reviews]
    new_preds = np.clip(model_3.predict(new_texts), 2.5, 10.0)

    for (label, text), pred in zip(new_reviews, new_preds):
        print(f"[{label}] Clipped Pred: {pred:.2f} | Review: {text}")


if __name__ == "__main__":
    main()