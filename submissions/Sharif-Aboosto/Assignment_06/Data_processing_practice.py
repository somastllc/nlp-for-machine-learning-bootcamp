# Assignment 6 - Part B

from pathlib import Path
import pandas as pd

INPUT_PATH = Path("dataset/hotel_reviews.csv")
OUTPUT_PATH = Path("dataset/clean_hotel_reviews_practice.csv")
PLACEHOLDERS = {"Positive_Review": "No Positive", "Negative_Review": "No Negative"}


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# 1. Explore
heading("DATA PROCESSING PRACTICE - HOTEL REVIEWS")
df = pd.read_csv(INPUT_PATH)
print(f"Loaded file: {INPUT_PATH}")
print(f"Columns: {list(df.columns)}")

heading("TASK 1: EXPLORE THE DATA")
print(f"Number of rows: {len(df)}")
print("\nMissing values per column:")
print(df.isna().sum().to_string())

print("\nPlaceholders (whole field equal to the placeholder, ignoring surrounding spaces):")
for column, placeholder in PLACEHOLDERS.items():
    count = int((df[column].fillna("").str.strip() == placeholder).sum())
    print(f"  {placeholder!r} in {column}: {count} ({count / len(df):.2%})")
both = ((df["Positive_Review"].fillna("").str.strip() == "No Positive")
        & (df["Negative_Review"].fillna("").str.strip() == "No Negative")).sum()
print(f"  Rows with BOTH placeholders: {both}")

print("\nSummary of Reviewer_Score:")
print(df["Reviewer_Score"].describe().round(3).to_string())
print(f"\nNumber of different score values: {df['Reviewer_Score'].nunique()}")
print(f"Mean score:   {df['Reviewer_Score'].mean():.3f}")
print(f"Median score: {df['Reviewer_Score'].median():.3f}")
print("\nMost common scores:")
print(df["Reviewer_Score"].value_counts().head(8).to_string())

# 2. Clean
heading("TASK 2: CLEAN THE DATA")
print(f"Start:                              {len(df)} rows")

# 2a) Remove placeholders: the text "No Positive"/"No Negative" is a website

for column, placeholder in PLACEHOLDERS.items():
    text = df[column].fillna("")
    df[column] = text.where(text.str.strip() != placeholder, "")
print(f"After removing placeholders:        {len(df)} rows (text blanked, no rows dropped)")

# 2b) Join positive and negative text into one review.
df["review"] = df["Positive_Review"] + " " + df["Negative_Review"]
df["score"] = df["Reviewer_Score"]
print(f"After joining into one review:      {len(df)} rows")

# 2c) Normalise whitespace (also strips start/end spaces).
df["review"] = df["review"].str.split().str.join(" ")
print(f"After normalising whitespace:       {len(df)} rows")

# 2d) Remove empty reviews.
before = len(df)
df = df[df["review"].str.len() > 0]
print(f"After removing empty reviews:       {len(df)} rows (removed {before - len(df)})")

# 2e) Remove duplicate reviews (same text), keeping the first.
before = len(df)
df = df.drop_duplicates(subset="review", keep="first")
print(f"After removing duplicate reviews:   {len(df)} rows (removed {before - len(df)})")

clean = df[["review", "score"]].reset_index(drop=True)
print(f"\nMean score after cleaning: {clean['score'].mean():.3f}")
print("Example cleaned review:", clean.loc[0, "review"][:150], "| score:", clean.loc[0, "score"])

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
clean.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved cleaned data to: {OUTPUT_PATH}")
