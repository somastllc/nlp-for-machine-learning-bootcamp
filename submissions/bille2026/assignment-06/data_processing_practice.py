
import pandas as pd
import re

# ==================================================
# TASK 1: EXPLORE THE HOTEL REVIEWS DATASET
# ==================================================

print("\n" + "=" * 60)
print("TASK 1: EXPLORE THE HOTEL REVIEWS DATASET")
print("=" * 60)

df = pd.read_csv("dataset/hotel_reviews.csv")

print("Original number of rows:", len(df))
print("\nMissing values:")
print(df.isnull().sum())

print("\nNo Negative placeholders:",
      (df["Negative_Review"] == "No Negative").sum())

print("No Positive placeholders:",
      (df["Positive_Review"] == "No Positive").sum())

print("\nReviewer Score Summary:")
print(df["Reviewer_Score"].describe())

print("Different score values:", df["Reviewer_Score"].nunique())
print("Mean score:", df["Reviewer_Score"].mean())


# ==================================================
# TASK 2: CLEAN THE REVIEWS
# ==================================================

print("\n" + "=" * 60)
print("TASK 2: CLEAN AND PREPARE THE REVIEWS")
print("=" * 60)

# Step 1: Replace placeholder text with empty strings
df["Positive_Review"] = df["Positive_Review"].replace("No Positive", "")
df["Negative_Review"] = df["Negative_Review"].replace("No Negative", "")

print("Rows after removing placeholders:", len(df))


# Step 2: Combine positive and negative reviews
df["Review"] = (
    df["Positive_Review"].fillna("") + " " +
    df["Negative_Review"].fillna("")
)

print("Rows after combining reviews:", len(df))


# Step 3: Normalize whitespace
df["Review"] = df["Review"].apply(
    lambda text: re.sub(r"\s+", " ", str(text)).strip()
)

print("Rows after whitespace normalization:", len(df))


# Step 4: Remove empty reviews
df = df[df["Review"] != ""].copy()

print("Rows after removing empty reviews:", len(df))


# Step 5: Remove duplicate reviews
df = df.drop_duplicates(
    subset=["Review", "Reviewer_Score"]
).copy()

print("Rows after removing duplicates:", len(df))


# Keep only the required columns
cleaned_df = df[["Review", "Reviewer_Score"]].copy()

# Save the cleaned dataset
cleaned_df.to_csv(
    "dataset/clean_hotel_reviews_practice.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
print("Final dataset shape:", cleaned_df.shape)
print("\nFirst 5 cleaned reviews:")
print(cleaned_df.head().to_string(index=False))
