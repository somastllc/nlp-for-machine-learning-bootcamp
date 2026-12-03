# SMS Data Processing
# Cleans dataset/sms_spam.csv into dataset/clean_sms_spam.csv.
# Run first: python data_processing_practice.py

import html
from pathlib import Path

import pandas as pd

RAW_PATH = "dataset/sms_spam.csv"  # Uploaded source dataset; renamed from sms_spam_raw.csv.
CLEAN_PATH = "dataset/clean_sms_spam.csv"

# 1) Load + initial snapshot
df = pd.read_csv(RAW_PATH)

print("\n=== 1) INITIAL SNAPSHOT ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print(df.head())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== LABEL VALUES ===")
print(df["label"].value_counts(dropna=False))

# 2) Drop rows with missing text
before = len(df)
df = df.dropna(subset=["text"]).copy()
print("\n=== 2) DROP MISSING TEXT ===")
print("Rows:", before, "->", len(df))

# 3) Normalize labels
df["label"] = df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
print("\n=== 3) NORMALIZE LABELS ===")
print(df["label"].value_counts())

# 4) Decode HTML entities
has_entities = df["text"].astype(str).str.contains(r"&lt;|&gt;|&amp;", regex=True)
print("\n=== 4) DECODE HTML ENTITIES ===")
print("Messages with HTML entities:", int(has_entities.sum()))
if has_entities.any():
    example_index = has_entities[has_entities].index[0]
    print("Before:", df.loc[example_index, "text"])
    df["text"] = df["text"].apply(html.unescape)
    print("After: ", df.loc[example_index, "text"])
else:
    df["text"] = df["text"].apply(html.unescape)
    print("No HTML entities found.")

# 5) Normalize whitespace
df["text"] = df["text"].astype(str)
extra_spaces = (df["text"] != df["text"].str.split().str.join(" ")).sum()
df["text"] = df["text"].str.split().str.join(" ")
print("\n=== 5) NORMALIZE WHITESPACE ===")
print("Messages with extra spaces fixed:", int(extra_spaces))

# Remove rows that became empty after whitespace normalization
before_blank = len(df)
df = df[df["text"].str.len() > 0].copy()
print("Blank messages removed:", before_blank - len(df))

# 6) Remove duplicates after cleaning
before = len(df)
df = df.drop_duplicates(subset=["text"])
print("\n=== 6) REMOVE DUPLICATES ===")
print("Rows:", before, "->", len(df))

# 7) Final snapshot + save
print("\n=== 7) FINAL SNAPSHOT ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 1), "%")

Path(CLEAN_PATH).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(CLEAN_PATH, index=False)
print("\nSaved", CLEAN_PATH)
