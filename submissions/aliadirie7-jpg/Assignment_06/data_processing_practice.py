
# Assignment 6 - Sentiment Analysis
# Part B: Data Exploration and Cleaning

import pandas as pd
import numpy as np

# Step 1: Load dataset
print("\n========== STEP 1: LOAD DATASET ==========")

df = pd.read_csv("dataset/hotel_reviews.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())


print("\n========== STEP 2: SELECT COLUMNS ==========")

# Select the columns needed for sentiment analysis
df = df[["Positive_Review", "Negative_Review", "Reviewer_Score"]].copy()

print("Selected columns successfully!")
print(df.head())

print("\n========== STEP 3: COMBINE REVIEWS ==========")

# Combine positive and negative reviews
df["Review"] = (
    df["Positive_Review"].fillna("") + " " +
    df["Negative_Review"].fillna("")
)

# Remove unnecessary columns
df = df[["Review", "Reviewer_Score"]]

print("Reviews combined successfully!")

print("\n========== STEP 4: CLEAN DATA ==========")

# Remove empty reviews
df["Review"] = df["Review"].str.strip()
df = df[df["Review"] != ""]

# Remove duplicate rows
df = df.drop_duplicates()

print("Cleaned dataset shape:", df.shape)
print("Missing values:")
print(df.isnull().sum())

print("\n========== STEP 5: SAVE DATASET ==========")

df.to_csv("dataset/clean_hotel_reviews_practice.csv", index=False)

print("Cleaned dataset saved successfully!")
