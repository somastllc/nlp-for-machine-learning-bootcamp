
import pandas as pd
import re

# 1. LOAD DATA


print("\n========== 1. DATA EXPLORATION ==========")

df = pd.read_csv("dataset/hotel_reviews.csv")

print("Total rows:", len(df))
print("\nMissing values:")
print(df.isnull().sum())

# Count placeholders
print("\nNo Negative placeholders:",
      (df["Negative_Review"] == "No Negative").sum())

print("No Positive placeholders:",
      (df["Positive_Review"] == "No Positive").sum())

# Review score summary
print("\nReviewer Score Summary:")
print(df["Reviewer_Score"].describe())

print("\nDifferent score values:",
      df["Reviewer_Score"].nunique())

print("Mean score:", df["Reviewer_Score"].mean())




print("\n========== 2. REMOVE PLACEHOLDERS ==========")

df["Positive_Review"] = df["Positive_Review"].replace(
    "No Positive", ""
)

df["Negative_Review"] = df["Negative_Review"].replace(
    "No Negative", ""
)

print("Rows after removing placeholders:", len(df))



print("\n========== 3. JOIN REVIEW TEXT ==========")

df["Review"] = (
    df["Positive_Review"].fillna("") + " " +
    df["Negative_Review"].fillna("")
)

df["Review"] = df["Review"].fillna("")

print("Rows after joining reviews:", len(df))


# 4. NORMALIZE WHITESPACE


print("\n========== 4. NORMALIZE WHITESPACE ==========")

df["Review"] = df["Review"].apply(
    lambda x: re.sub(r"\s+", " ", str(x)).strip()
)

print("Rows after whitespace normalization:", len(df))


# 5. REMOVE EMPTY REVIEWS


print("\n========== 5. REMOVE EMPTY REVIEWS ==========")

df = df[df["Review"] != ""].copy()

print("Rows after removing empty reviews:", len(df))



# 6. REMOVE DUPLICATES


print("\n========== 6. REMOVE DUPLICATES ==========")

df = df.drop_duplicates(subset=["Review", "Reviewer_Score"])

print("Rows after removing duplicates:", len(df))



# 7. SAVE CLEANED DATA


print("\n========== 7. SAVE CLEANED DATA ==========")

cleaned_df = df[["Review", "Reviewer_Score"]].copy()

cleaned_df.to_csv(
    "dataset/clean_hotel_reviews_practice.csv",
    index=False
)

print("Cleaned dataset saved successfully!")
print("Final rows:", len(cleaned_df))

print("\n========== DATA PROCESSING COMPLETED ==========")
