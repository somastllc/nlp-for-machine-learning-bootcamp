# Hotel Data Processing
# Cleans dataset/hotel_reviews.csv into
# dataset/clean_hotel_reviews_practice.csv
# Assignment 6 - Part B, Task 1

import pandas as pd

RAW_PATH = "dataset/hotel_reviews.csv"
CLEAN_PATH = "dataset/clean_hotel_reviews_practice.csv"


# --------------------------------
# 1) Load + initial exploration
# --------------------------------

df = pd.read_csv(RAW_PATH)

print("\n=== 1) INITIAL DATASET ===")

print("Rows:", len(df))
print("Columns:", df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== SCORE SUMMARY ===")
print(df["Reviewer_Score"].describe().round(2))

print("\n=== UNIQUE SCORES ===")
print(sorted(df["Reviewer_Score"].unique()))

print("\nMean Score:", round(df["Reviewer_Score"].mean(), 2))


# --------------------------------
# 2) Count and replace placeholders
# --------------------------------

df["Positive_Review"] = df["Positive_Review"].fillna("").str.strip()
df["Negative_Review"] = df["Negative_Review"].fillna("").str.strip()

print("\n=== 2) PLACEHOLDER COUNTS ===")

no_positive_count = (
    df["Positive_Review"] == "No Positive"
).sum()

no_negative_count = (
    df["Negative_Review"] == "No Negative"
).sum()

print("No Positive:", no_positive_count)
print("No Negative:", no_negative_count)

df["Positive_Review"] = df["Positive_Review"].replace(
    "No Positive", ""
)

df["Negative_Review"] = df["Negative_Review"].replace(
    "No Negative", ""
)

print("\nRows after replacing placeholders:", len(df))


# --------------------------------
# 3) Combine positive and negative reviews
# --------------------------------

df["text"] = (
    df["Positive_Review"] + " " +
    df["Negative_Review"]
)

df = df.rename(columns={"Reviewer_Score": "score"})

df = df[["text", "score"]]

print("\n=== 3) COMBINE REVIEWS ===")

print("Columns:", df.columns.tolist())
print("Example review:", df["text"].iloc[0])

print("Rows after combining:", len(df))


# --------------------------------
# 4) Normalize whitespace
# --------------------------------

before_whitespace = df["text"].copy()

df["text"] = df["text"].str.split().str.join(" ")

extra_spaces_fixed = (
    before_whitespace != df["text"]
).sum()

print("\n=== 4) NORMALIZE WHITESPACE ===")

print("Reviews with extra spaces fixed:", extra_spaces_fixed)
print("Rows after whitespace normalization:", len(df))


# --------------------------------
# 5) Remove empty reviews
# --------------------------------

before = len(df)

df = df[df["text"] != ""]

print("\n=== 5) REMOVE EMPTY REVIEWS ===")

print("Rows:", before, "->", len(df))
print("Empty reviews remaining:", (df["text"] == "").sum())


# --------------------------------
# 6) Remove duplicate reviews
# --------------------------------

before = len(df)

df = df.drop_duplicates(subset=["text"])

print("\n=== 6) REMOVE DUPLICATES ===")

print("Rows:", before, "->", len(df))
print("Duplicate reviews remaining:", df["text"].duplicated().sum())


# --------------------------------
# 7) Final dataset summary
# --------------------------------

print("\n=== 7) FINAL DATASET ===")

print("Rows:", len(df))
print("Columns:", df.columns.tolist())

print("Missing text:", df["text"].isna().sum())

print(
    "Median words per review:",
    df["text"].str.split().str.len().median()
)

print("Mean score:", round(df["score"].mean(), 2))

print("\nScore distribution:")
print(df["score"].value_counts().sort_index())


# --------------------------------
# 8) Save cleaned dataset
# --------------------------------

df.to_csv(CLEAN_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("Output:", CLEAN_PATH)