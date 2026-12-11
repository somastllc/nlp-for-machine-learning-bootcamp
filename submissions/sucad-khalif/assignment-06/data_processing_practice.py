
# Hotel Data Processing - Practice
# Cleans dataset/hotel_reviews.csv into
# dataset/clean_hotel_reviews_practice.csv
# Run: python data_processing_practice.py

import pandas as pd

RAW_PATH = "dataset/hotel_reviews.csv"
CLEAN_PATH = "dataset/clean_hotel_reviews_practice.csv"

# --------------------------------
# 1) Load + initial snapshot
# --------------------------------
df = pd.read_csv(RAW_PATH)

print("\n=== 1) INITIAL SNAPSHOT ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print(df.head())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== PLACEHOLDERS ===")
print("'No Positive' placeholders:",
      (df["Positive_Review"] == "No Positive").sum())

print("'No Negative' placeholders:",
      (df["Negative_Review"] == "No Negative").sum())

print("\n=== SCORE SUMMARY ===")
print(df["Reviewer_Score"].describe().round(2))

print("Different score values:",
      df["Reviewer_Score"].nunique())

print("Mean score:",
      round(df["Reviewer_Score"].mean(), 2))

print("Rows before cleaning:", len(df))


# --------------------------------
# 2) Remove the placeholders
# --------------------------------
df["Positive_Review"] = df["Positive_Review"].str.strip()
df["Negative_Review"] = df["Negative_Review"].str.strip()

print("\n=== 2) REMOVE THE PLACEHOLDERS ===")

df["Positive_Review"] = df["Positive_Review"].replace(
    "No Positive", ""
)

df["Negative_Review"] = df["Negative_Review"].replace(
    "No Negative", ""
)

print("Rows after removing placeholders:", len(df))

# Compare scores for reviews with and without complaints
no_complaint = df["Negative_Review"] == ""

print("Mean score, no complaint written:",
      round(df[no_complaint]["Reviewer_Score"].mean(), 2))

print("Mean score, complaint written:",
      round(df[~no_complaint]["Reviewer_Score"].mean(), 2))


# --------------------------------
# 3) Join the two parts into one review
# --------------------------------
df["text"] = (
    df["Positive_Review"] + " " + df["Negative_Review"]
)

df = df.rename(columns={"Reviewer_Score": "score"})
df = df[["text", "score"]]

print("\n=== 3) JOIN THE TWO PARTS ===")
print("Columns:", df.columns.tolist())
print("Example:", df["text"].iloc[0])
print("Rows after joining:", len(df))


# --------------------------------
# 4) Normalize whitespace
# --------------------------------
extra_spaces = (
    df["text"] != df["text"].str.split().str.join(" ")
).sum()

df["text"] = df["text"].str.split().str.join(" ")

print("\n=== 4) NORMALIZE WHITESPACE ===")
print("Reviews with extra spaces fixed:", extra_spaces)
print("Rows after whitespace normalization:", len(df))


# --------------------------------
# 5) Drop empty reviews
# --------------------------------
before = len(df)

df = df[df["text"] != ""]

print("\n=== 5) DROP EMPTY REVIEWS ===")
print("Rows:", before, "->", len(df))


# --------------------------------
# 6) Remove duplicates
# --------------------------------
before = len(df)

df = df.drop_duplicates(subset=["text"])

print("\n=== 6) REMOVE DUPLICATES ===")
print("Rows:", before, "->", len(df))


# --------------------------------
# 7) Final snapshot + save
# --------------------------------
print("\n=== 7) FINAL SNAPSHOT ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Median words per review:",
      df["text"].str.split().str.len().median())

print("Mean score:", round(df["score"].mean(), 2))

print("\nFinal preview:")
print(df.head())

df.to_csv(CLEAN_PATH, index=False)

print("\nSaved", CLEAN_PATH)
print("\n=== PROCESSING COMPLETED ===")
