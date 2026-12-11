"""
Assignment 6 - Part B
"""
from pathlib import Path
import re
import pandas as pd

DATA_PATH = Path("dataset/hotel_reviews.csv")
OUTPUT_PATH = Path("dataset/clean_hotel_reviews_practice.csv")

def heading(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)

def normalize_whitespace(value):
    return re.sub(r"\s+", " ", str(value)).strip()

heading("1) LOAD AND EXPLORE DATA")
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH.resolve()}\n"
        "Place hotel_reviews.csv inside the dataset/ folder."
    )

df = pd.read_csv(DATA_PATH)
print(f"Original rows: {len(df):,}")
print("\nMissing values by column:")
print(df.isna().sum().to_string())

required = {"Positive_Review", "Negative_Review", "Reviewer_Score"}
missing_columns = required - set(df.columns)
if missing_columns:
    raise ValueError(
        f"Missing required columns: {sorted(missing_columns)}. "
        f"Available columns: {list(df.columns)}"
    )

positive = df["Positive_Review"].fillna("").astype(str).str.strip()
negative = df["Negative_Review"].fillna("").astype(str).str.strip()
print(f"\n'No Positive' placeholders: {(positive.str.casefold() == 'no positive').sum():,}")
print(f"'No Negative' placeholders: {(negative.str.casefold() == 'no negative').sum():,}")

scores = pd.to_numeric(df["Reviewer_Score"], errors="coerce")
print("\nReviewer_Score summary:")
print(scores.describe().to_string())
print(f"Different score values: {scores.nunique(dropna=True)}")
print(f"Mean score: {scores.mean():.4f}")

heading("2) CLEAN REVIEWS")
clean = df[["Positive_Review", "Negative_Review", "Reviewer_Score"]].copy()
clean["Reviewer_Score"] = pd.to_numeric(clean["Reviewer_Score"], errors="coerce")
clean = clean.dropna(subset=["Reviewer_Score"]).copy()
print(f"Rows after removing missing target scores: {len(clean):,}")

for col, placeholder in [
    ("Positive_Review", "No Positive"),
    ("Negative_Review", "No Negative"),
]:
    values = clean[col].fillna("").astype(str).str.strip()
    clean[col] = values.mask(values.str.casefold() == placeholder.casefold(), "")

print(f"Rows after removing placeholder text: {len(clean):,}")

clean["Review"] = (
    clean["Positive_Review"].fillna("").astype(str)
    + " "
    + clean["Negative_Review"].fillna("").astype(str)
).map(normalize_whitespace)

print(f"Rows after joining positive and negative text: {len(clean):,}")
clean = clean.loc[clean["Review"].str.len() > 0].copy()
print(f"Rows after removing empty reviews: {len(clean):,}")

clean = clean[["Review", "Reviewer_Score"]].drop_duplicates(
    subset=["Review", "Reviewer_Score"]
).copy()
print(f"Rows after removing duplicate review/score pairs: {len(clean):,}")

# If the same review text has conflicting scores, retain each labelled example;
# exact duplicate text+score pairs have already been removed.
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
clean.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved cleaned data to: {OUTPUT_PATH}")
print(f"Final rows: {len(clean):,}")
print("\nCleaned data preview:")
print(clean.head(5).to_string(index=False))
