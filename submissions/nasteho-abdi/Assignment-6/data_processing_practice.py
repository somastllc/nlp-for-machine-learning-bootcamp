import re
from pathlib import Path
import pandas as pd

# File paths
BASE_DIR = Path(__file__).parent

DATASET_DIR = BASE_DIR / "dataset"

INPUT_FILE = DATASET_DIR / "hotel_reviews.csv"

OUTPUT_FILE = DATASET_DIR / "clean_hotel_reviews_practice.csv"


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def normalize_whitespace(text):
    """Remove extra spaces from review text."""
    return re.sub(r"\s+", " ", str(text)).strip()


def main():

    # STEP 1: LOAD DATASET
    heading("STEP 1: LOAD AND EXPLORE HOTEL REVIEWS")

    df = pd.read_csv(INPUT_FILE)

    print("Original dataset shape:", df.shape)
    print("\nDataset columns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    # Count placeholder reviews
    positive_placeholder = (
        df["Positive_Review"]
        .fillna("")
        .str.strip()
        .str.casefold() == "no positive"
    )

    negative_placeholder = (
        df["Negative_Review"]
        .fillna("")
        .str.strip()
        .str.casefold() == "no negative"
    )

    print("\nNo Positive placeholders:", positive_placeholder.sum())
    print("No Negative placeholders:", negative_placeholder.sum())

    # Reviewer score information
    print("\nReviewer Score Statistics:")
    print(df["Reviewer_Score"].describe())

    print(
        "\nDifferent Reviewer Scores:",
        df["Reviewer_Score"].nunique()
    )

    print(
        "Average Reviewer Score:",
        round(df["Reviewer_Score"].mean(), 4)
    )

    # STEP 2: CLEAN DATA
    heading("STEP 2: CLEAN REVIEW TEXT")

    work = df[
        ["Positive_Review", "Negative_Review", "Reviewer_Score"]
    ].copy()

    print("Rows before cleaning:", len(work))

    # Replace placeholder text with empty strings
    work["Positive_Review"] = work["Positive_Review"].replace(
        "No Positive", ""
    )

    work["Negative_Review"] = work["Negative_Review"].replace(
        "No Negative", ""
    )

    # Handle missing values
    work["Positive_Review"] = work["Positive_Review"].fillna("")
    work["Negative_Review"] = work["Negative_Review"].fillna("")

    # Combine positive and negative reviews
    work["Review"] = (
        work["Positive_Review"].astype(str)
        + " "
        + work["Negative_Review"].astype(str)
    )

    # Normalize whitespace
    work["Review"] = work["Review"].apply(normalize_whitespace)

    # Keep only Review and Reviewer_Score
    work = work[["Review", "Reviewer_Score"]]

    print("Rows after joining reviews:", len(work))

    # Remove empty reviews
    work = work[work["Review"].str.len() > 0].copy()

    print("Rows after removing empty reviews:", len(work))

    # Remove duplicate rows
    before_duplicates = len(work)

    work = work.drop_duplicates(
        subset=["Review", "Reviewer_Score"]
    ).reset_index(drop=True)

    print(
        "Duplicate rows removed:",
        before_duplicates - len(work)
    )

    print("Rows after removing duplicates:", len(work))

    # Convert score to numeric
    work["Reviewer_Score"] = pd.to_numeric(
        work["Reviewer_Score"],
        errors="coerce"
    )

    # Remove rows without a valid score
    work = work.dropna(subset=["Reviewer_Score"])

    # STEP 3: SAVE CLEANED DATASET
    heading("STEP 3: SAVE CLEANED DATASET")

    DATASET_DIR.mkdir(exist_ok=True)

    work.to_csv(OUTPUT_FILE, index=False)

    print("Cleaned dataset saved successfully!")
    print("Output file:", OUTPUT_FILE)

    print("\nFinal dataset shape:", work.shape)

    print("\nFinal columns:")
    print(work.columns.tolist())

    print("\nMissing values in cleaned dataset:")
    print(work.isnull().sum())

    print("\nFirst 5 cleaned reviews:")
    print(work.head())


if __name__ == "__main__":
    main()