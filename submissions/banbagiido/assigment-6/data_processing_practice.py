# Assignment 6 - Data processing (practice)
# Explores and cleans dataset/hotel_reviews.csv and saves dataset/clean_hotel_reviews_practice.csv
# Run first: python data_processing_practice.py > output.txt

import pandas as pd

RAW_PATH = "dataset/hotel_reviews.csv"
CLEAN_PATH = "dataset/clean_hotel_reviews_practice.csv"

# --------------------------------
# Task 1) Explore
# One row = one guest review of a hotel on Booking.com. The guest writes what they
# liked (Positive_Review) and did not like (Negative_Review) in two separate boxes,
# and the review gets a score (Reviewer_Score) from 2.5 to 10.
# --------------------------------
df = pd.read_csv(RAW_PATH)

print("\n=== TASK 1) EXPLORE ===")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("\nFirst rows:")
print(df[["Positive_Review", "Negative_Review", "Reviewer_Score"]].head())

print("\nMissing values per column:")
print(df.isnull().sum())

# The text has spaces at the start and end, so strip() before comparing with the placeholders.
# fillna("") protects the code in case a text cell is empty (NaN).
for column in ["Positive_Review", "Negative_Review"]:
    df[column] = df[column].fillna("").astype(str).str.strip()

print("\nPlaceholders written by the website when a box is left empty:")
print("  'No Positive':", (df["Positive_Review"] == "No Positive").sum())
print("  'No Negative':", (df["Negative_Review"] == "No Negative").sum())

print("\nReviewer_Score summary:")
print(df["Reviewer_Score"].describe().round(2))
print("Different score values:", df["Reviewer_Score"].nunique())
print("Mean score:", round(df["Reviewer_Score"].mean(), 3))
print("Median score:", df["Reviewer_Score"].median())

# --------------------------------
# Task 2) Clean (the number of rows is printed after every step)
# --------------------------------
print("\n=== TASK 2) CLEAN ===")
print("Start rows:", len(df))

# Step 1: remove the placeholders. They are website text, not the guest's words,
# so we replace them with an empty string. ("Nothing", written by a guest, is kept.)
df["Positive_Review"] = df["Positive_Review"].replace("No Positive", "")
df["Negative_Review"] = df["Negative_Review"].replace("No Negative", "")
print("Step 1 - placeholders removed (rows do not change):", len(df))

# Step 2: join what the guest liked and did not like into one text, rename the score,
# and keep only the two columns the model needs.
df["text"] = df["Positive_Review"] + " " + df["Negative_Review"]
df = df.rename(columns={"Reviewer_Score": "score"})[["text", "score"]]
print("Step 2 - positive and negative text joined:", len(df))

# Step 3: normalize whitespace. split() breaks on any run of spaces and " ".join()
# puts one space back, which also removes the extra space when one part was empty.
extra_spaces = (df["text"] != df["text"].str.split().str.join(" ")).sum()
df["text"] = df["text"].str.split().str.join(" ")
print("Step 3 - whitespace normalized (reviews fixed:", extra_spaces, "):", len(df))

# Step 4: drop empty reviews. A guest who left both boxes empty gave a score but no text.
df = df[df["text"] != ""]
print("Step 4 - empty reviews dropped:", len(df))

# Step 5: remove duplicate texts. Short reviews such as "Location" are written by many
# guests. We do this BEFORE the train/test split so that the same text cannot be in both.
df = df.drop_duplicates(subset=["text"])
print("Step 5 - duplicates removed:", len(df))

# --------------------------------
# Final check and save
# --------------------------------
print("\nFinal snapshot:")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Median words per review:", df["text"].str.split().str.len().median())
print("Mean score:", round(df["score"].mean(), 3))

df.to_csv(CLEAN_PATH, index=False)
print("\nSaved", CLEAN_PATH)
