
# Assignment 6 - Sentiment Analysis
# Data Processing Practice

from pathlib import Path
import pandas as pd

RAW_PATH = Path("dataset/hotel_reviews.csv")
CLEAN_PATH = Path("dataset/clean_hotel_reviews_practice.csv")

print("=" * 65)
print("ASSIGNMENT 6 - HOTEL REVIEW DATA PROCESSING")
print("=" * 65)

# 1. Check whether the dataset exists
if not RAW_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {RAW_PATH}\n"
        "Place hotel_reviews.csv inside the dataset folder."
    )

# 2. Load the original dataset
df = pd.read_csv(RAW_PATH)

print("\n1. ORIGINAL DATASET")
print("-" * 65)
print("Number of rows:", len(df))
print("Columns:", df.columns.tolist())
print("\nFirst five rows:")
print(df.head())

# 3. Check required columns
required_columns = [
    "Positive_Review",
    "Negative_Review",
    "Reviewer_Score"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# 4. Check missing values
print("\n2. MISSING VALUES")
print("-" * 65)
print(df[required_columns].isnull().sum())

# 5. Check placeholder review values
positive = df["Positive_Review"].fillna("").astype(str).str.strip()
negative = df["Negative_Review"].fillna("").astype(str).str.strip()

print("\n3. PLACEHOLDER REVIEW COUNTS")
print("-" * 65)
print("No Positive:", (positive == "No Positive").sum())
print("No Negative:", (negative == "No Negative").sum())

# 6. Compare scores for positive-only and negative-only reviews
scores = pd.to_numeric(df["Reviewer_Score"], errors="coerce")

positive_only = (positive != "No Positive") & (negative == "No Negative")
negative_only = (positive == "No Positive") & (negative != "No Negative")

print("\n4. REVIEW SCORE COMPARISON")
print("-" * 65)

if positive_only.any():
    print(
        "Average score for positive-only reviews:",
        round(scores[positive_only].mean(), 3)
    )

if negative_only.any():
    print(
        "Average score for negative-only reviews:",
        round(scores[negative_only].mean(), 3)
    )

# 7. Replace placeholder text with empty strings
df["Positive_Review"] = positive.replace("No Positive", "")
df["Negative_Review"] = negative.replace("No Negative", "")

# 8. Combine positive and negative review text
df["text"] = (
    df["Positive_Review"].fillna("").astype(str)
    + " "
    + df["Negative_Review"].fillna("").astype(str)
)

df["score"] = pd.to_numeric(
    df["Reviewer_Score"],
    errors="coerce"
)

clean_df = df[["text", "score"]].copy()

# 9. Normalize whitespace
before_normalization = clean_df["text"].copy()

clean_df["text"] = (
    clean_df["text"]
    .fillna("")
    .astype(str)
    .str.split()
    .str.join(" ")
)

changed = (
    before_normalization.fillna("").astype(str)
    != clean_df["text"]
).sum()

print("\n5. WHITESPACE NORMALIZATION")
print("-" * 65)
print("Rows with changed whitespace:", changed)

# 10. Remove empty reviews
before = len(clean_df)

clean_df = clean_df[
    clean_df["text"].str.strip() != ""
].copy()

print("\n6. EMPTY REVIEWS")
print("-" * 65)
print("Rows removed:", before - len(clean_df))
print("Rows remaining:", len(clean_df))

# 11. Remove missing or invalid scores
before = len(clean_df)

clean_df = clean_df.dropna(subset=["score"]).copy()

print("\n7. INVALID OR MISSING SCORES")
print("-" * 65)
print("Rows removed:", before - len(clean_df))
print("Rows remaining:", len(clean_df))

# 12. Remove duplicate reviews
before = len(clean_df)

clean_df = clean_df.drop_duplicates(
    subset=["text"]
).copy()

print("\n8. DUPLICATE REVIEWS")
print("-" * 65)
print("Duplicate rows removed:", before - len(clean_df))
print("Rows remaining:", len(clean_df))

# 13. Final dataset information
print("\n9. FINAL CLEAN DATASET")
print("-" * 65)
print("Number of rows:", len(clean_df))
print("Number of columns:", len(clean_df.columns))
print("\nScore statistics:")
print(clean_df["score"].describe())

print("\nFirst five cleaned reviews:")
print(clean_df.head())

# 14. Save cleaned dataset
CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
clean_df.to_csv(CLEAN_PATH, index=False)

print("\n10. SAVING DATASET")
print("-" * 65)
print("Cleaned dataset saved to:", CLEAN_PATH)
print("Data processing completed successfully.")
