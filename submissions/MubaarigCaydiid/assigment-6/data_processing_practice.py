
import pandas as pd
import re

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

print("\n========== STEP 1: LOAD DATASET ==========")

df = pd.read_csv("dataset/hotel_reviews.csv")

print("Dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head())


# ==========================================
# STEP 2: EXPLORE DATASET
# ==========================================

print("\n========== STEP 2: EXPLORE DATASET ==========")

print("Number of rows:", len(df))

print("\nMissing values:")
print(df.isnull().sum())

print("\nNo Negative placeholders:",
      (df["Negative_Review"] == "No Negative").sum())

print("No Positive placeholders:",
      (df["Positive_Review"] == "No Positive").sum())

print("\nReviewer Score summary:")
print(df["Reviewer_Score"].describe())

print("\nDifferent score values:",
      df["Reviewer_Score"].nunique())

print("Mean score:", df["Reviewer_Score"].mean())


# ==========================================
# STEP 3: REMOVE PLACEHOLDERS
# ==========================================

print("\n========== STEP 3: REMOVE PLACEHOLDERS ==========")

df["Negative_Review"] = df["Negative_Review"].fillna("")
df["Positive_Review"] = df["Positive_Review"].fillna("")

df["Negative_Review"] = df["Negative_Review"].replace(
    "No Negative", ""
)

df["Positive_Review"] = df["Positive_Review"].replace(
    "No Positive", ""
)

print("Rows after removing placeholders:", len(df))


# ==========================================
# STEP 4: COMBINE REVIEWS
# ==========================================

print("\n========== STEP 4: COMBINE REVIEWS ==========")

df["Review"] = (
    df["Positive_Review"].astype(str) + " " +
    df["Negative_Review"].astype(str)
)

df["Review"] = df["Review"].apply(
    lambda x: re.sub(r"\s+", " ", x).strip()
)

df = df[["Review", "Reviewer_Score"]]

print("Rows after combining reviews:", len(df))

print("\nCombined reviews:")
print(df.head())


# ==========================================
# STEP 5: REMOVE EMPTY REVIEWS
# ==========================================

print("\n========== STEP 5: REMOVE EMPTY REVIEWS ==========")

df = df[df["Review"] != ""]

print("Rows after removing empty reviews:", len(df))


# ==========================================
# STEP 6: REMOVE DUPLICATES
# ==========================================

print("\n========== STEP 6: REMOVE DUPLICATES ==========")

df = df.drop_duplicates(
    subset=["Review", "Reviewer_Score"]
)

print("Rows after removing duplicates:", len(df))


# ==========================================
# STEP 7: CHECK CLEANED DATASET
# ==========================================

print("\n========== STEP 7: CHECK CLEANED DATASET ==========")

print("Final missing values:")
print(df.isnull().sum())

print("\nFinal dataset shape:", df.shape)

print("\nFinal score summary:")
print(df["Reviewer_Score"].describe())


# ==========================================
# STEP 8: SAVE CLEANED DATASET
# ==========================================

print("\n========== STEP 8: SAVE CLEANED DATASET ==========")

df.to_csv(
    "dataset/clean_hotel_reviews_practice.csv",
    index=False
)

print("Cleaned dataset saved successfully!")

print("\nFinal five rows:")
print(df.tail())

print("\n========== DATA PROCESSING COMPLETED ==========")
