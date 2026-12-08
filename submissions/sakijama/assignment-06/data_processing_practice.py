# Assignment 6 


import pandas as pd

RAW_PATH = "dataset/hotel_reviews.csv"
CLEAN_PATH = "dataset/clean_hotel_reviews_practice.csv"

# --------------------------------
# 1) Explore the raw reviews
# --------------------------------
df = pd.read_csv(RAW_PATH)

print("\n=== 1) EXPLORE THE RAW DATA ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing values:")
print(df.isna().sum())
print("No Positive placeholders:", df["Positive_Review"].fillna("").str.strip().eq("No Positive").sum())
print("No Negative placeholders:", df["Negative_Review"].fillna("").str.strip().eq("No Negative").sum())
print("Score summary:")
print(df["Reviewer_Score"].describe().round(2))
print("Different score values:", df["Reviewer_Score"].nunique())
print("Mean score:", round(df["Reviewer_Score"].mean(), 2))

# --------------------------------
# 2) Remove placeholders
# --------------------------------
df["Positive_Review"] = df["Positive_Review"].fillna("").str.strip()
df["Negative_Review"] = df["Negative_Review"].fillna("").str.strip()
df["Positive_Review"] = df["Positive_Review"].replace("No Positive", "")
df["Negative_Review"] = df["Negative_Review"].replace("No Negative", "")

print("\n=== 2) REMOVE PLACEHOLDERS ===")
print("Rows after replacing placeholders:", len(df))

# --------------------------------
# 3) Join the positive and negative reviews
# --------------------------------
df["text"] = df["Positive_Review"] + " " + df["Negative_Review"]
print("\n=== 3) JOIN THE TWO REVIEW PARTS ===")
print("Rows after joining:", len(df))
print("Example review:", df["text"].iloc[0])

# --------------------------------
# 4) Normalize whitespace
# --------------------------------
df["text"] = df["text"].str.split().str.join(" ")
print("\n=== 4) NORMALIZE WHITESPACE ===")
print("Rows after whitespace normalization:", len(df))

# --------------------------------
# 5) Drop empty reviews and invalid scores
# --------------------------------
before = len(df)
df["Reviewer_Score"] = pd.to_numeric(df["Reviewer_Score"], errors="coerce")
df = df[(df["text"] != "") & df["Reviewer_Score"].notna()].copy()
print("\n=== 5) REMOVE EMPTY REVIEWS AND MISSING SCORES ===")
print("Rows:", before, "->", len(df), "| Removed:", before - len(df))

# --------------------------------
# 6) Remove duplicate review texts
# --------------------------------
before = len(df)
df = df.drop_duplicates(subset=["text"])
print("\n=== 6) REMOVE DUPLICATE REVIEWS ===")
print("Rows:", before, "->", len(df), "| Removed:", before - len(df))

# --------------------------------
# 7) Save the clean data
# --------------------------------
df = df.rename(columns={"Reviewer_Score": "score"})
df = df[["text", "score"]]
df.to_csv(CLEAN_PATH, index=False)

print("\n=== 7) SAVE THE CLEAN DATASET ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate review texts:", df["text"].duplicated().sum())
print("Mean score:", round(df["score"].mean(), 2))
print("Saved:", CLEAN_PATH)
