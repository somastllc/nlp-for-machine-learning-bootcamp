# ============================================================
# Assignment 6 - Sentiment analysis (data processing)
# Student: Abdrihman Hussein
# Explores the raw Booking.com hotel reviews, cleans them and saves
# dataset/clean_hotel_reviews_practice.csv for regression_practice.py.
#
# Run from anywhere:
#   python data_processing_practice.py > output.txt
# ============================================================

import sys
from pathlib import Path

import pandas as pd

# Some reviews contain non-ASCII characters; force UTF-8 output everywhere.
sys.stdout.reconfigure(encoding="utf-8")

# The script lives in submissions/<user>/assignment-06/, so three levels up
# is the repository root, where dataset/ lives.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
RAW_PATH = REPO_ROOT / "dataset" / "hotel_reviews.csv"
CLEAN_PATH = REPO_ROOT / "dataset" / "clean_hotel_reviews_practice.csv"

if not RAW_PATH.exists():
    raise SystemExit(f"Raw data not found: {RAW_PATH}")

# --------------------------------
# 1) Explore the raw reviews
# One row = one guest review. The guest writes what they liked in
# Positive_Review and what they disliked in Negative_Review, and the site
# stores a Reviewer_Score between 2.5 and 10.
# --------------------------------
df = pd.read_csv(RAW_PATH)

print("\n=== 1) EXPLORE THE RAW HOTEL REVIEWS ===")
print("File:", RAW_PATH.relative_to(REPO_ROOT).as_posix())
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("\nMissing values per column:")
print(df.isna().sum().to_string())

# The website writes placeholders when a guest leaves a box empty.
# strip() first, because the raw text has leading/trailing spaces.
df["Positive_Review"] = df["Positive_Review"].fillna("").str.strip()
df["Negative_Review"] = df["Negative_Review"].fillna("").str.strip()

no_positive = (df["Positive_Review"] == "No Positive").sum()
no_negative = (df["Negative_Review"] == "No Negative").sum()
print("\n'No Positive' placeholders:", no_positive)
print("'No Negative' placeholders:", no_negative)
print("Rows with at least one placeholder:",
      ((df["Positive_Review"] == "No Positive") | (df["Negative_Review"] == "No Negative")).sum())

print("\nReviewer_Score summary:")
print(df["Reviewer_Score"].describe().round(3).to_string())
print("\nDifferent score values:", df["Reviewer_Score"].nunique())
print("Mean score:", round(df["Reviewer_Score"].mean(), 4))
print("Median score:", round(df["Reviewer_Score"].median(), 4))
print("Lowest / highest score:", df["Reviewer_Score"].min(), "/", df["Reviewer_Score"].max())
print("\nFive most common scores:")
print(df["Reviewer_Score"].value_counts().head(5).to_string())

# --------------------------------
# 2) Clean the reviews and save them
# Order: placeholders -> join -> whitespace -> empty -> duplicates.
# Duplicates are removed BEFORE the train/test split, so identical text
# cannot appear on both sides and inflate the test score.
# --------------------------------
print("\n=== 2) CLEAN THE REVIEWS AND SAVE THEM ===")
print("Rows at start:", len(df))

# 2a) Remove the placeholders: they are the website's words, not the guest's.
#     "Nothing" written by a guest is kept, because it is real review text.
df["Positive_Review"] = df["Positive_Review"].replace("No Positive", "")
df["Negative_Review"] = df["Negative_Review"].replace("No Negative", "")
print("Rows after removing placeholders:", len(df),
      "(no rows lost, placeholders replaced by empty text)")
print("Placeholder text left:",
      int((df["Positive_Review"] == "No Positive").sum()
          + (df["Negative_Review"] == "No Negative").sum()))

# 2b) Join the two boxes into one review text and keep only text + score.
df["text"] = df["Positive_Review"] + " " + df["Negative_Review"]
df = df.rename(columns={"Reviewer_Score": "score"})[["text", "score"]]
print("Rows after joining positive + negative text:", len(df))
print("Example joined review:", df["text"].iloc[0][:160])

# 2c) Normalize whitespace: split() collapses every run of spaces/tabs,
#     and join() also removes the space left when one box was empty.
rows_before = len(df)
with_extra_space = int((df["text"] != df["text"].str.split().str.join(" ")).sum())
df["text"] = df["text"].str.split().str.join(" ")
print("Rows after normalizing whitespace:", rows_before, "->", len(df))
print("Reviews whose whitespace changed:", with_extra_space)

# 2d) Drop empty reviews: a score with no words gives the model nothing to learn.
rows_before = len(df)
df = df[df["text"].str.len() > 0]
print("Rows after removing empty reviews:", rows_before, "->", len(df))

# 2e) Drop duplicate texts (short reviews such as "Location" repeat a lot).
rows_before = len(df)
df = df.drop_duplicates(subset=["text"])
print("Rows after removing duplicate texts:", rows_before, "->", len(df))

# 2f) Final check and save.
print("\nFinal cleaned data:")
print("Rows:", len(df))
print("Missing text:", int(df["text"].isna().sum()))
print("Duplicate text:", int(df["text"].duplicated().sum()))
print("Different score values:", df["score"].nunique())
print("Mean score:", round(df["score"].mean(), 4))
print("Median words per review:", float(df["text"].str.split().str.len().median()))

df.to_csv(CLEAN_PATH, index=False)
print("\nSaved:", CLEAN_PATH.relative_to(REPO_ROOT).as_posix())
