import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

RAW_PATH = "dataset/hotel_reviews.csv"
CLEAN_PATH = "dataset/clean_hotel_reviews_practice.csv"
NO_POSITIVE = "No Positive"
NO_NEGATIVE = "No Negative"


def heading(number, title):
    print("\n=== " + str(number) + ") " + title + " ===")


df = pd.read_csv(RAW_PATH)

heading(1, "EXPLORE THE RAW DATA")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing values:")
print(df.isna().sum().to_string())
print("No Positive placeholders:", int((df["Positive_Review"].str.strip() == NO_POSITIVE).sum()))
print("No Negative placeholders:", int((df["Negative_Review"].str.strip() == NO_NEGATIVE).sum()))
print("Reviewer_Score summary:")
print(df["Reviewer_Score"].describe().round(3).to_string())
print("Different score values:", df["Reviewer_Score"].nunique())
print("Mean score:", round(df["Reviewer_Score"].mean(), 3))
print("Lowest and highest score:", df["Reviewer_Score"].min(), df["Reviewer_Score"].max())

heading(2, "CLEAN THE REVIEWS")
print("Rows at the start:", len(df))

df = df.dropna(subset=["Positive_Review", "Negative_Review", "Reviewer_Score"])
print("After dropping rows with missing values:", len(df))

positive = df["Positive_Review"].str.strip().replace(NO_POSITIVE, "")
negative = df["Negative_Review"].str.strip().replace(NO_NEGATIVE, "")
print("Placeholders removed: positive text emptied in", int((positive == "").sum()), "rows, negative text emptied in", int((negative == "").sum()), "rows")

df["review"] = positive + " " + negative
print("After joining positive and negative text into one review:", len(df))

df["review"] = df["review"].str.split().str.join(" ")
print("After normalizing whitespace:", len(df))

before = len(df)
df = df[df["review"] != ""]
print("After removing empty reviews:", len(df), "(removed", before - len(df), ")")

before = len(df)
df = df.drop_duplicates(subset=["review"])
print("After removing duplicate reviews:", len(df), "(removed", before - len(df), ")")

heading(3, "FINAL SNAPSHOT AND SAVE")
clean = df[["review", "Reviewer_Score"]].rename(columns={"Reviewer_Score": "score"})
print("Rows:", len(clean))
print("Mean score:", round(clean["score"].mean(), 3))
print("Median score:", clean["score"].median())
print("Median words per review:", clean["review"].str.split().str.len().median())
print("Example review:", clean["review"].iloc[0], "| score:", clean["score"].iloc[0])
clean.to_csv(CLEAN_PATH, index=False)
print("Saved", CLEAN_PATH)
