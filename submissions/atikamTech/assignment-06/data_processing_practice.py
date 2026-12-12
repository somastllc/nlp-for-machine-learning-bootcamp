"""
Assignment 06 - Sentiment Analysis as Regression
Part B: Data exploration and cleaning.
Run from the repository root with dataset/hotel_reviews.csv available.
"""
import re
import pandas as pd

INPUT = "dataset/hotel_reviews.csv"
OUTPUT = "dataset/clean_hotel_reviews_practice.csv"

df = pd.read_csv(INPUT)

print("========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())
print("\nMissing values:")
print(df.isnull().sum())
print("\nNo Positive placeholders:")
print((df["Positive_Review"] == "No Positive").sum())
print("\nNo Negative placeholders:")
print((df["Negative_Review"] == "No Negative").sum())
print("\nReviewer Score summary:")
print(df["Reviewer_Score"].describe())
print("\nDifferent score values:", df["Reviewer_Score"].nunique())
print("Mean score:", df["Reviewer_Score"].mean())

print("\n========== DATA CLEANING ==========")
print("Starting rows:", len(df))

df["Positive_Review"] = df["Positive_Review"].replace("No Positive", "")
df["Negative_Review"] = df["Negative_Review"].replace("No Negative", "")
print("After removing placeholders:", len(df))

df["Review"] = (
    df["Positive_Review"].fillna("") + " " +
    df["Negative_Review"].fillna("")
)
df["Review"] = df["Review"].apply(
    lambda value: re.sub(r"\s+", " ", str(value)).strip()
)

df = df[df["Review"] != ""].copy()
print("After removing empty reviews:", len(df))

df = df.drop_duplicates(subset=["Review"]).copy()
print("After removing duplicates:", len(df))

clean_df = df[["Review", "Reviewer_Score"]].copy()
clean_df.to_csv(OUTPUT, index=False)
print("\nFinal cleaned dataset:", clean_df.shape)
print("\nFirst 5 cleaned reviews:")
print(clean_df.head())
print(f"\nSaved: {OUTPUT}")
