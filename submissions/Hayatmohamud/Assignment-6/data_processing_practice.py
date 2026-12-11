import os
import pandas as pd

BASE_ASSIGNMENT_DIR = (
    r"c:\Users\Sowda\Downloads\nlp-for-machine-learning-bootcamp\submissions\Hayatmohamud\Assignment-6"
)


def resolve_raw_dataset_path() -> str:
    candidates = [
        os.path.join(BASE_ASSIGNMENT_DIR, "hotel_reviews.csv"),
        os.path.join(BASE_ASSIGNMENT_DIR, "dataset", "hotel_reviews.csv"),
        os.path.join("dataset", "hotel_reviews.csv"),
        "hotel_reviews.csv",
        os.path.join("..", "dataset", "hotel_reviews.csv"),
        os.path.join("..", "..", "..", "dataset", "hotel_reviews.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Ma la helin hotel_reviews.csv. Fadlan hubi meesha uu yaallo."
    )


def main() -> None:
    input_path = resolve_raw_dataset_path()
    output_dir = os.path.join(BASE_ASSIGNMENT_DIR, "clean data")
    output_path = os.path.join(output_dir, "clean_hotel_reviews_practice.csv")

    print("=" * 70)
    print("TASK 1: EXPLORE RAW DATASET")
    print("=" * 70)

    df = pd.read_csv(input_path)
    print(f"Loaded raw dataset from: {input_path}")
    print(f"Initial number of rows: {len(df)}")
    print(f"Columns: {list(df.columns)}\n")

    print("Missing values per column:")
    print(df.isnull().sum())
    print()

    neg_series = df["Negative_Review"].fillna("").astype(str).str.strip()
    pos_series = df["Positive_Review"].fillna("").astype(str).str.strip()

    no_neg_count = (neg_series.str.lower() == "no negative").sum()
    no_pos_count = (pos_series.str.lower() == "no positive").sum()

    print(f"Count of 'No Negative' placeholders: {no_neg_count}")
    print(f"Count of 'No Positive' placeholders: {no_pos_count}\n")

    scores = df["Reviewer_Score"].dropna()
    print("Summary statistics for Reviewer_Score:")
    print(scores.describe())
    print(f"Number of unique Reviewer_Score values: {scores.nunique()}")
    print(f"Mean Reviewer_Score: {scores.mean():.4f}")
    print(f"Median Reviewer_Score: {scores.median():.4f}\n")

    print("=" * 70)
    print("TASK 2: CLEAN AND SAVE DATASET")
    print("=" * 70)

    clean_df = df[["Negative_Review", "Positive_Review", "Reviewer_Score"]].copy()
    print(f"Step 0 - Starting rows: {len(clean_df)}")

    clean_df = clean_df.dropna(subset=["Reviewer_Score"]).copy()
    print(f"Step 1 - After dropping missing Reviewer_Score: {len(clean_df)}")

    clean_df["Negative_Review"] = (
        clean_df["Negative_Review"]
        .fillna("")
        .astype(str)
        .str.replace(r"(?i)^\s*no negative\s*$", "", regex=True)
    )
    clean_df["Positive_Review"] = (
        clean_df["Positive_Review"]
        .fillna("")
        .astype(str)
        .str.replace(r"(?i)^\s*no positive\s*$", "", regex=True)
    )
    print(f"Step 2 - After removing 'No Negative' / 'No Positive' placeholders: {len(clean_df)}")

    combined = clean_df["Positive_Review"] + " " + clean_df["Negative_Review"]
    clean_df["review_text"] = combined.str.replace(r"\s+", " ", regex=True).str.strip()
    print(f"Step 3 - After joining text and normalizing whitespace: {len(clean_df)}")

    clean_df = clean_df[clean_df["review_text"].str.len() > 0].copy()
    print(f"Step 4 - After removing empty reviews: {len(clean_df)}")

    clean_df = clean_df.drop_duplicates(subset=["review_text", "Reviewer_Score"]).copy()
    print(f"Step 5 - After removing duplicate (review_text, Reviewer_Score) rows: {len(clean_df)}")

    os.makedirs(output_dir, exist_ok=True)
    final_df = clean_df[["review_text", "Reviewer_Score"]].reset_index(drop=True)
    final_df.to_csv(output_path, index=False)
    print(f"\nSaved cleaned dataset to '{output_path}' with {len(final_df)} rows.")


if __name__ == "__main__":
    main()