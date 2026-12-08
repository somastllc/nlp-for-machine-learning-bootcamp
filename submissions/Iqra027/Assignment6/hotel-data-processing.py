# Hotel Data Processing
# Cleans dataset/hotel_reviews.csv into dataset/clean_hotel_reviews.csv for Project 3.
# Run this first: python code/hotel-data-processing.py

import pandas as pd

RAW_PATH = "dataset/hotel_reviews.csv"
CLEAN_PATH = "dataset/clean_hotel_reviews.csv"

# --------------------------------
# 1) Load + initial snapshot
# One row = one guest review of a hotel on Booking.com.
# Guests write what they liked (Positive_Review) and what they did not like
# (Negative_Review) in two separate boxes, and the review gets a score from 2.5 to 10.
# --------------------------------
df = pd.read_csv(RAW_PATH)

print("\n=== 1) INITIAL SNAPSHOT ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print(df.head())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== SCORE SUMMARY ===")
print(df["Reviewer_Score"].describe().round(2))

# --------------------------------
# 2) Remove the placeholders
# When a guest leaves a box empty, the website writes "No Negative" or "No Positive".
# These are not the guest's words, so we replace them with an empty string.
# ("Nothing", written by the guest, is kept: those are the guest's own words.)
# strip() first, because the text has spaces at the start and end.
# --------------------------------
df["Positive_Review"] = df["Positive_Review"].str.strip()
df["Negative_Review"] = df["Negative_Review"].str.strip()

print("\n=== 2) REMOVE THE PLACEHOLDERS ===")
print("'No Positive' placeholders:", (df["Positive_Review"] == "No Positive").sum())
print("'No Negative' placeholders:", (df["Negative_Review"] == "No Negative").sum())

df["Positive_Review"] = df["Positive_Review"].replace("No Positive", "")
df["Negative_Review"] = df["Negative_Review"].replace("No Negative", "")

# A first look at a pattern the model will use: guests with no complaint give higher scores.
no_complaint = df["Negative_Review"] == ""
print("Mean score, no complaint written:", round(df[no_complaint]["Reviewer_Score"].mean(), 2))
print("Mean score, complaint written:   ", round(df[~no_complaint]["Reviewer_Score"].mean(), 2))

# --------------------------------
# 3) Join the two parts into one review text
# The model reads one text per review: what the guest liked, then what they did not like.
# We rename the score column to "score".
# --------------------------------
df["text"] = df["Positive_Review"] + " " + df["Negative_Review"]
df = df.rename(columns={"Reviewer_Score": "score"})
df = df[["text", "score"]]

print("\n=== 3) JOIN THE TWO PARTS ===")
print("Columns:", df.columns.tolist())
print("Example:", df["text"].iloc[0])

# --------------------------------
# 4) Normalize whitespace
# split() breaks on any run of spaces; " ".join() puts single spaces back,
# which also removes the space left at the end when one part was empty.
# --------------------------------
extra_spaces = (df["text"] != df["text"].str.split().str.join(" ")).sum()
df["text"] = df["text"].str.split().str.join(" ")

print("\n=== 4) NORMALIZE WHITESPACE ===")
print("Reviews with extra spaces fixed:", extra_spaces)

# --------------------------------
# 5) Drop empty reviews
# A guest who left both boxes empty gave a score but no text to learn from.
# --------------------------------
before = len(df)
df = df[df["text"] != ""]

print("\n=== 5) DROP EMPTY REVIEWS ===")
print("Rows:", before, "->", len(df))

# --------------------------------
# 6) Remove duplicates
# Short reviews such as "Location" or "Everything" are written by many guests.
# Done AFTER cleaning and BEFORE the train/test split, so the same text
# cannot appear in both training and test.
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
print("Median words per review:", df["text"].str.split().str.len().median())
print("Mean score:", round(df["score"].mean(), 2))

df.to_csv(CLEAN_PATH, index=False)
print("\nSaved", CLEAN_PATH)