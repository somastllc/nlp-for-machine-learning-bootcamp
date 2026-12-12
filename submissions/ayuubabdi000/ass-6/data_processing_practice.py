"""
Assignment 6 - Part B, script 1 of 2
Explore and clean the hotel reviews, then save a cleaned CSV.

Input : dataset/hotel_reviews.csv
Output: dataset/clean_hotel_reviews_practice.csv

Run:   python data_processing_practice.py > output.txt
"""

from pathlib import Path

import pandas as pd

INPUT_PATH = Path("dataset") / "hotel_reviews.csv"
OUTPUT_PATH = Path("dataset") / "clean_hotel_reviews_practice.csv"

POS_COL = "Positive_Review"
NEG_COL = "Negative_Review"
SCORE_COL = "Reviewer_Score"

# The dataset writes these phrases when a guest left that box empty.
NO_NEG = "No Negative"
NO_POS = "No Positive"


def heading(title):
    """Print a clear section heading so output.txt is easy to read."""
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ----------------------------------------------------------------------
# Task 1 - Explore
# ----------------------------------------------------------------------
heading("TASK 1: EXPLORE THE RAW DATA")

raw = pd.read_csv(INPUT_PATH)
print(f"File: {INPUT_PATH}")
print(f"Rows: {len(raw):,}")
print(f"Columns: {len(raw.columns)}")
print(f"Column names: {list(raw.columns)}")

print("\nMissing values per column (only columns that have some):")
missing = raw.isna().sum()
missing = missing[missing > 0]
if missing.empty:
    print("  none")
else:
    print(missing.to_string())

# Strip spaces first, so " No Negative" and "No Negative" are both counted.
neg_stripped = raw[NEG_COL].fillna("").astype(str).str.strip()
pos_stripped = raw[POS_COL].fillna("").astype(str).str.strip()
n_no_neg = int((neg_stripped == NO_NEG).sum())
n_no_pos = int((pos_stripped == NO_POS).sum())
print(f"\n'{NO_NEG}' placeholders in {NEG_COL}: {n_no_neg:,} "
      f"({n_no_neg / len(raw):.1%} of rows)")
print(f"'{NO_POS}' placeholders in {POS_COL}: {n_no_pos:,} "
      f"({n_no_pos / len(raw):.1%} of rows)")
print(f"Rows with BOTH placeholders (no text at all): "
      f"{int(((neg_stripped == NO_NEG) & (pos_stripped == NO_POS)).sum()):,}")

print(f"\nSummary of {SCORE_COL}:")
print(raw[SCORE_COL].describe().round(3).to_string())

n_unique = raw[SCORE_COL].nunique()
print(f"\nNumber of different score values: {n_unique}")
print(f"Mean score:   {raw[SCORE_COL].mean():.3f}")
print(f"Median score: {raw[SCORE_COL].median():.3f}")

print("\nTen most common score values (score: count):")
print(raw[SCORE_COL].value_counts().head(10).to_string())

print("\nCount per rounded score band:")
print(raw[SCORE_COL].round().astype(int).value_counts().sort_index().to_string())


# ----------------------------------------------------------------------
# Task 2 - Clean
# ----------------------------------------------------------------------
heading("TASK 2: CLEAN THE DATA")

df = raw[[POS_COL, NEG_COL, SCORE_COL]].copy()
print(f"Start (kept text and score columns):        {len(df):,} rows")

# Step 1: rows without a score cannot be used to train or evaluate.
df = df.dropna(subset=[SCORE_COL])
print(f"After dropping rows with no score:          {len(df):,} rows")

# Step 2: replace placeholders (and missing text) with an empty string.
pos = df[POS_COL].fillna("").astype(str).str.strip()
neg = df[NEG_COL].fillna("").astype(str).str.strip()
pos = pos.where(pos != NO_POS, "")
neg = neg.where(neg != NO_NEG, "")
print(f"After removing placeholders:                {len(df):,} rows "
      f"(text replaced, no rows dropped)")

# Step 3: join positive and negative parts into one review.
df["review"] = pos + " " + neg
print(f"After joining positive + negative text:     {len(df):,} rows")

# Step 4: collapse runs of spaces/newlines/tabs into one space.
df["review"] = df["review"].str.replace(r"\s+", " ", regex=True).str.strip()
print(f"After normalizing whitespace:               {len(df):,} rows")

# Step 5: a review with no words gives the model nothing to learn from.
df = df[df["review"] != ""]
print(f"After removing empty reviews:               {len(df):,} rows")

# Step 6: identical text + identical score is the same example twice.
df = df.drop_duplicates(subset=["review", SCORE_COL])
print(f"After removing duplicate reviews:           {len(df):,} rows")

clean = df[["review", SCORE_COL]].reset_index(drop=True)
clean.to_csv(OUTPUT_PATH, index=False)

print(f"\nRows removed in total: {len(raw) - len(clean):,} "
      f"({(len(raw) - len(clean)) / len(raw):.1%})")
print(f"Mean score after cleaning: {clean[SCORE_COL].mean():.3f}")
lengths = clean["review"].str.split().str.len()
print(f"Review length in words: mean {lengths.mean():.1f}, "
      f"median {lengths.median():.0f}, max {lengths.max()}")
print(f"\nSaved cleaned data to {OUTPUT_PATH}")

print("\nFirst 3 cleaned reviews:")
for i, row in clean.head(3).iterrows():
    print(f"  [{row[SCORE_COL]}] {row['review'][:150]}")
