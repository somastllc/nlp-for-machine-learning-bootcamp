import pandas as pd
import re

raw_path = "dataset/hotel_reviews.csv"
df = pd.read_csv(raw_path)

print(df.head())

#missing value
print(df.isnull().sum())

# print number of rows 
print('rows', len(df), "|colums:", df.columns.to_list())

#number of No Negative and No Positive placeholders

negetive = df["Negative_Review"].fillna("").astype(str).str.strip()
positive = df["Positive_Review"].fillna("").astype(str).str.strip()

no_negative = int((negetive.str.casefold() == "no negative").sum())
no_positive = int((positive.str.casefold() == "no negative").sum())

print(f" 'No Negative' placeholders: {no_negative}")
print(f" 'No positive' placeholders: {no_positive}")

#summary of Reviewer_Score
scores = pd.to_numeric(df["Reviewer_Score"], errors="coerce")
print(scores.describe())
print(f"number of reviewer score: {scores.nunique(dropna=True)}")
print(f"mean reviewer score: {scores.mean():.4f}")

#clean

df["Negative_Review"] = df["Negative_Review"].replace("No Negative", "")
df["Positive_Review"] = df["Positive_Review"].replace("No Positive", "")

print("after removing  palaceholders:", len(df))

#join positive and negative
df = (df["Positive_Review"] + " " + df["Negative_Review"].str.strip())
print("after joining positive and negative" ,len(df))

#normalize whitespace

df = df.apply(lambda s: re.sub(r"/s+", " ", s).strip() )
print("normalizing whitespace", len(df))

df = pd.DataFrame({
    "review_text": df,
    "Reviewer_Score": scores,
})

#remove empty review

df = df[df["review_text"].str.len()> 0].copy()
print("revome empty review", len(df))

#remove duplicate

before = len(df)
df = df.drop_duplicates(subset=["review_text", "Reviewer_Score"]).reset_index(drop=True)
print("romoving duplicates: ", before - len(df))
print("after romoving duplicates:", len(df))

output_path = "dataset/cleaning_hotel_review.csv"
df.to_csv(output_path, index=False)
print("cleaned dataset", output_path)