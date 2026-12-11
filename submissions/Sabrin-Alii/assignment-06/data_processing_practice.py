"""Assignment 6 - Sentiment Analysis: hotel review data exploration and cleaning.

Run from the assignment folder:
    python data_processing_practice.py

Input:  dataset/hotel_reviews.csv
Output: dataset/clean_hotel_reviews_practice.csv
"""

from pathlib import Path
import pandas as pd

DATA_PATH = Path("dataset/hotel_reviews.csv")
CLEAN_PATH = Path("dataset/clean_hotel_reviews_practice.csv")


def main() -> None:
    print("\n=== TASK 1: EXPLORE THE RAW HOTEL REVIEWS ===")
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Run this script from the assignment folder "
            "and make sure dataset/hotel_reviews.csv exists."
        )

    df = pd.read_csv(DATA_PATH)
    required = {"Positive_Review", "Negative_Review", "Reviewer_Score"}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"The input CSV is missing columns: {sorted(missing_columns)}")

    print("Raw rows:", len(df))
    print("Missing values by column:")
    print(df[["Positive_Review", "Negative_Review", "Reviewer_Score"]].isna().sum().to_string())

    positive_text = df["Positive_Review"].fillna("").astype(str).str.strip()
    negative_text = df["Negative_Review"].fillna("").astype(str).str.strip()
    no_positive = int(positive_text.eq("No Positive").sum())
    no_negative = int(negative_text.eq("No Negative").sum())
    print("'No Positive' placeholders:", no_positive)
    print("'No Negative' placeholders:", no_negative)
    print("Reviewer_Score summary:")
    print(df["Reviewer_Score"].describe().round(3).to_string())
    print("Different score values:", int(df["Reviewer_Score"].nunique()))
    print("Mean score:", round(float(df["Reviewer_Score"].mean()), 3))

    # Replace website placeholders; they are not words written by the guest.
    print("\n=== TASK 2: CLEAN, JOIN, AND SAVE THE REVIEWS ===")
    before = len(df)
    df["Positive_Review"] = positive_text.replace("No Positive", "")
    df["Negative_Review"] = negative_text.replace("No Negative", "")
    print("After replacing placeholders:", len(df), "(rows before:", before, ")")

    # Put positive and negative comments into one document.
    df["text"] = df["Positive_Review"] + " " + df["Negative_Review"]
    df["text"] = df["text"].fillna("").astype(str)
    df = df[["text", "Reviewer_Score"]].rename(columns={"Reviewer_Score": "score"})
    print("After joining positive and negative text:", len(df))

    # Normalize all repeated whitespace to one ordinary space.
    df["text"] = df["text"].str.split().str.join(" ")
    print("After whitespace normalization:", len(df))

    before = len(df)
    empty_count = int(df["text"].eq("").sum())
    df = df[df["text"].ne("")].copy()
    print("Empty reviews removed:", empty_count)
    print("After removing empty reviews:", len(df), "(before:", before, ")")

    before = len(df)
    duplicate_count = int(df["text"].duplicated().sum())
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print("Duplicate reviews removed:", duplicate_count)
    print("After removing duplicate reviews:", len(df), "(before:", before, ")")

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print("\n=== FINAL CLEANED DATASET ===")
    print("Saved:", CLEAN_PATH)
    print("Final rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("Missing text:", int(df["text"].isna().sum()))
    print("Duplicate text:", int(df["text"].duplicated().sum()))
    print("Mean score:", round(float(df["score"].mean()), 3))


if __name__ == "__main__":
    main()
