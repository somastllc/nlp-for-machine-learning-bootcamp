"""Assignment 6 - Step 1: explore and clean the hotel reviews."""
import pandas as pd

INPUT = "dataset/hotel_reviews.csv"
OUTPUT = "dataset/clean_hotel_reviews_practice.csv"


def heading(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)



heading("TASK 1 - EXPLORE THE RAW DATA")
df = pd.read_csv(INPUT)
print("Number of rows:", len(df))
print("\nMissing values per column:")
print(df.isna().sum())
n_no_pos = (df["Positive_Review"].astype(str).str.strip() == "No Positive").sum()
n_no_neg = (df["Negative_Review"].astype(str).str.strip() == "No Negative").sum()
print("\n'No Positive' placeholders:", n_no_pos)
print("'No Negative' placeholders:", n_no_neg)
print("\nSummary of Reviewer_Score:")
print(df["Reviewer_Score"].describe())
print("\nNumber of different score values:", df["Reviewer_Score"].nunique())
print("Mean score:", round(df["Reviewer_Score"].mean(), 4))

# ---------------------------------------------------------------- Task 2
heading("TASK 2 - CLEAN THE DATA")
print("Rows at start:", len(df))

# 1. Remove placeholders (replace with empty text so the other half survives)
df["Positive_Review"] = df["Positive_Review"].fillna("").astype(str)
df["Negative_Review"] = df["Negative_Review"].fillna("").astype(str)
df.loc[df["Positive_Review"].str.strip() == "No Positive", "Positive_Review"] = ""
df.loc[df["Negative_Review"].str.strip() == "No Negative", "Negative_Review"] = ""
print("Rows after removing placeholders (text blanked, rows kept):", len(df))

# 2. Join positive and negative text into one review
df["Review"] = df["Positive_Review"] + " " + df["Negative_Review"]
print("Rows after joining positive + negative text:", len(df))

# 3. Normalize whitespace
df["Review"] = df["Review"].str.replace(r"\s+", " ", regex=True).str.strip()
print("Rows after normalizing whitespace:", len(df))

# 4. Remove empty reviews
df = df[df["Review"] != ""]
print("Rows after removing empty reviews:", len(df))

# 5. Remove duplicates (same text and same score)
df = df.drop_duplicates(subset=["Review", "Reviewer_Score"])
print("Rows after removing duplicates:", len(df))

clean = df[["Review", "Reviewer_Score"]].reset_index(drop=True)
clean.to_csv(OUTPUT, index=False)
print("\nSaved", len(clean), "cleaned reviews to", OUTPUT)
print(clean.head(3).to_string())
