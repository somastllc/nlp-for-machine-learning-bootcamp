
# SMS Data Processing Practice
# Cleans dataset/sms_spam.csv into dataset/clean_sms_spam_practice.csv.
# Run this first: python data_processing_practice.py

import html

import pandas as pd

RAW_PATH = "dataset/sms_spam.csv"
CLEAN_PATH = "dataset/clean_sms_spam_practice.csv"

# --------------------------------
# 1) Load + initial snapshot
# --------------------------------
df = pd.read_csv(RAW_PATH)

print("\n=== 1) INITIAL SNAPSHOT ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print(df.head())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== DUPLICATE TEXT ===")
print("Duplicate messages:", df["text"].duplicated().sum())

print("\n=== LABEL VALUES ===")
print(df["label"].value_counts())

# --------------------------------
# 2) Explore spam share
# --------------------------------
print("\n=== 2) SPAM SHARE ===")
print("Spam share:", round((df["label"].str.strip().str.lower().str.rstrip(".") == "spam").mean() * 100, 1), "%")

# --------------------------------
# 3) Drop rows with missing text
# A message with no text cannot be classified, so we remove it.
# --------------------------------
before = len(df)
df = df.dropna(subset=["text"])

print("\n=== 3) DROP MISSING TEXT ===")
print("Rows:", before, "->", len(df))

# --------------------------------
# 4) Normalize the labels
# "Spam", "HAM ", "spam." and " ham" all mean the same two classes.
# strip() removes spaces, lower() fixes the case, rstrip(".") removes the dot.
# --------------------------------
df["label"] = df["label"].str.strip().str.lower().str.rstrip(".")

print("\n=== 4) NORMALIZE LABELS ===")
print(df["label"].value_counts())

# --------------------------------
# 5) Decode HTML entities
# Some messages contain web leftovers: "&lt;" means "<", "&gt;" means ">", "&amp;" means "&".
# html.unescape turns them back into the real characters.
# --------------------------------
has_entities = df["text"].str.contains("&lt;|&gt;|&amp;", na=False)

print("\n=== 5) DECODE HTML ENTITIES ===")
print("Messages with HTML entities:", has_entities.sum())

if has_entities.any():
    example_index = has_entities.idxmax()
    print("Before:", df.loc[example_index, "text"])
    df["text"] = df["text"].apply(html.unescape)
    print("After: ", df.loc[example_index, "text"])
else:
    print("No HTML entities found.")

# --------------------------------
# 6) Normalize whitespace
# split() breaks on any run of spaces; " ".join() puts single spaces back,
# which also removes spaces at the start and end.
# --------------------------------
extra_spaces = (df["text"] != df["text"].str.split().str.join(" ")).sum()
df["text"] = df["text"].str.split().str.join(" ")

print("\n=== 6) NORMALIZE WHITESPACE ===")
print("Messages with extra spaces fixed:", extra_spaces)

# --------------------------------
# 7) Remove duplicates
# Done AFTER cleaning, so messages that differed only in spaces are caught too,
# and BEFORE any train/test split in the projects.
# --------------------------------
before = len(df)
df = df.drop_duplicates(subset=["text"])

print("\n=== 7) REMOVE DUPLICATES ===")
print("Rows:", before, "->", len(df))

# --------------------------------
# 8) Final snapshot + save
# --------------------------------
print("\n=== 8) FINAL SNAPSHOT ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 1), "%")

df.to_csv(CLEAN_PATH, index=False)
print("\nSaved", CLEAN_PATH)
