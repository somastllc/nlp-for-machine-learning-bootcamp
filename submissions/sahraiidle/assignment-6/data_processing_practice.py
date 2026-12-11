import pandas as pd

RAW_PATH = "dataset/hotel_reviews.csv"
CLEAN_PATH = "dataset/clean_hotel_reviews_practice.csv"

print("=" * 70)
print("ASSIGNMENT 6: HOTEL REVIEW DATA PROCESSING")
print("=" * 70)

# 1. Explore the raw dataset
print("\n1. INITIAL DATASET")
print("-" * 40)

df = pd.read_csv(RAW_PATH)

print("Rows:", len(df))
print("Columns:", df.columns.tolist())

print("\nMissing values:")
print(df[["Positive_Review", "Negative_Review", "Reviewer_Score"]].isnull().sum())

print("\nScore summary:")
print(df["Reviewer_Score"].describe().round(2))

print("\nDifferent score values:", df["Reviewer_Score"].nunique())
print("Mean score:", round(df["Reviewer_Score"].mean(), 2))

print("\nPlaceholder counts:")
print("'No Positive':", (df["Positive_Review"].str.strip() == "No Positive").sum())
print("'No Negative':", (df["Negative_Review"].str.strip() == "No Negative").sum())


# 2. Remove placeholders
print("\n2. REMOVE PLACEHOLDERS")
print("-" * 40)

df["Positive_Review"] = df["Positive_Review"].fillna("").str.strip()
df["Negative_Review"] = df["Negative_Review"].fillna("").str.strip()

positive_placeholders = (df["Positive_Review"] == "No Positive").sum()
negative_placeholders = (df["Negative_Review"] == "No Negative").sum()

df["Positive_Review"] = df["Positive_Review"].replace("No Positive", "")
df["Negative_Review"] = df["Negative_Review"].replace("No Negative", "")

print("Positive placeholders removed:", positive_placeholders)
print("Negative placeholders removed:", negative_placeholders)
print("Rows after removing placeholders:", len(df))


# 3. Join positive and negative reviews
print("\n3. JOIN REVIEW TEXT")
print("-" * 40)

df["text"] = df["Positive_Review"] + " " + df["Negative_Review"]
df = df.rename(columns={"Reviewer_Score": "score"})

df = df[["text", "score"]]

print("Columns:", df.columns.tolist())
print("Example review:")
print(df["text"].iloc[0])


# 4. Normalize whitespace
print("\n4. NORMALIZE WHITESPACE")
print("-" * 40)

extra_spaces = (
    df["text"] != df["text"].str.split().str.join(" ")
).sum()

df["text"] = df["text"].str.split().str.join(" ")

print("Reviews with whitespace normalized:", extra_spaces)
print("Rows:", len(df))


# 5. Remove empty reviews
print("\n5. REMOVE EMPTY REVIEWS")
print("-" * 40)

before = len(df)

df = df[df["text"] != ""].copy()

print("Rows:", before, "->", len(df))
print("Empty reviews remaining:", (df["text"] == "").sum())


# 6. Remove duplicate review text
print("\n6. REMOVE DUPLICATES")
print("-" * 40)

before = len(df)

duplicates = df["text"].duplicated().sum()
df = df.drop_duplicates(subset=["text"]).copy()

print("Duplicate reviews removed:", duplicates)
print("Rows:", before, "->", len(df))


# 7. Final dataset
print("\n7. FINAL CLEAN DATASET")
print("-" * 40)

print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Median words per review:", df["text"].str.split().str.len().median())
print("Mean score:", round(df["score"].mean(), 2))
print("Different score values:", df["score"].nunique())

print("\nScore range:")
print("Minimum:", df["score"].min())
print("Maximum:", df["score"].max())

df.to_csv(CLEAN_PATH, index=False)

print("\nSaved:", CLEAN_PATH)

print("\n" + "=" * 70)
print("END OF DATA PROCESSING")
print("=" * 70)