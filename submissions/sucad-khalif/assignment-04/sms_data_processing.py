
import html

import pandas as pd

RAW_PATH = "dataset/sms_spam.csv"
CLEAN_PATH = "dataset/clean_sms_spam_practice.csv"


df = pd.read_csv(RAW_PATH)

print("\n=== 1) INITIAL SNAPSHOT ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print(df.head())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== LABEL VALUES ===")
print(df["label"].value_counts())

print("Duplicate text:", df["text"].duplicated().sum())


#  Drop rows with missing text

before = len(df)
df = df.dropna(subset=["text"])

print("\n=== 2) DROP MISSING TEXT ===")
print("Rows:", before, "->", len(df))

# Normalaize
df["label"] = df["label"].str.strip().str.lower().str.rstrip(".")

print("\n=== 3) NORMALIZE LABELS ===")
print(df["label"].value_counts())


#  Decode HTML entities

has_entities = df["text"].str.contains("&lt;|&gt;|&amp;")
example_index = has_entities.idxmax()

print("\n=== 4) DECODE HTML ENTITIES ===")
print("Messages with HTML entities:", has_entities.sum())
print("Before:", df.loc[example_index, "text"])
df["text"] = df["text"].apply(html.unescape)
print("After: ", df.loc[example_index, "text"])


#  Normalize whitespace

extra_spaces = (df["text"] != df["text"].str.split().str.join(" ")).sum()
df["text"] = df["text"].str.split().str.join(" ")

print("\n=== 5) NORMALIZE WHITESPACE ===")
print("Messages with extra spaces fixed:", extra_spaces)


#  Remove duplicates

before = len(df)
df = df.drop_duplicates(subset=["text"])

print("\n=== 6) REMOVE DUPLICATES ===")
print("Rows:", before, "->", len(df))

#  Final snapshot + save

print("\n=== 7) FINAL SNAPSHOT ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 1), "%")

df.to_csv(CLEAN_PATH, index=False)
print("\nSaved", CLEAN_PATH)