
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset/hotel_reviews.csv")

print("\n========== TASK 1: DATA EXPLORATION ==========")


print("\n1. DATASET SIZE")
print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))


print("\n2. MISSING VALUES")
print(df.isnull().sum())


print("\n3. PLACEHOLDER COUNTS")

print("No Negative:", 
      (df["Negative_Review"] == "No Negative").sum())

print("No Positive:", 
      (df["Positive_Review"] == "No Positive").sum())


print("\n4. REVIEWER SCORE SUMMARY")

print(df["Reviewer_Score"].describe())

print("Different score values:",
      df["Reviewer_Score"].nunique())

print("Mean score:",
      df["Reviewer_Score"].mean())


print("\n========== TASK 2: DATA CLEANING ==========")

# Remove placeholder text
df["Positive_Review"] = df["Positive_Review"].replace(
    "No Positive", ""
)

df["Negative_Review"] = df["Negative_Review"].replace(
    "No Negative", ""
)

print("Rows after removing placeholders:", len(df))


# Combine positive and negative reviews
df["Review"] = (
    df["Positive_Review"].astype(str) + " " +
    df["Negative_Review"].astype(str)
)

print("Rows after combining reviews:", len(df))


# Normalize whitespace
df["Review"] = df["Review"].str.replace(
    r"\s+", " ", regex=True
).str.strip()

print("Rows after normalizing whitespace:", len(df))


# Remove empty reviews
df = df[df["Review"] != ""]

print("Rows after removing empty reviews:", len(df))


# Remove empty reviews
df = df[df["Review"] != ""]

print("Rows after removing empty reviews:", len(df))


# Save cleaned dataset
df[["Review", "Reviewer_Score"]].to_csv(
    "dataset/clean_hotel_reviews_practice.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
print("Final number of rows:", len(df))
