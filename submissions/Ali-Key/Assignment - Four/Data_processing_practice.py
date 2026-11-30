# Assignment 4: Data Processing
# SMS Data Processing (Practice)

import html

import pandas as pd

RAW_PATH = "./dataset/sms_spam_raw.csv"
CLEAN_PATH = "dataset/sms_spam_clean.csv"

# --------------------------------
# 1) Load + explore
# --------------------------------
df = pd.read_csv(RAW_PATH)

print("\n=== 1) INITIAL SNAPSHOT ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print(df.head())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())
print("Missing SMS messages:", df["text"].isnull().sum())

print("\n=== DUPLICATE MESSAGES ===")
print("Duplicate SMS messages:", df["text"].duplicated().sum())

print("\n=== LABEL VALUES ===")
print(df["label"].value_counts(dropna=False))

# The raw labels are messy ("Spam", " ham", "ham."), so we normalize them
# only for this count. The real label cleaning happens in step 3.
raw_spam = df["label"].str.strip().str.lower().str.rstrip(".").eq("spam").sum()
raw_total = df["label"].notna().sum()

print("\n=== SPAM SHARE (RAW DATA) ===")
print("Labeled messages:", raw_total)
print("Spam messages:", raw_spam)
print(f"Spam share: {raw_spam / raw_total * 100:.2f}%")

# --------------------------------
# 2) Drop rows with missing text
# A message with no text cannot be classified, so we remove it.
# --------------------------------
before = len(df)
df = df.dropna(subset=["text"])

print("\n=== 2) DROP MISSING TEXT ===")
print("Rows:", before, "->", len(df))

# --------------------------------
# 3) Normalize the labels
# "Spam", "HAM", "ham." and " ham" all mean the same two classes.
# strip() removes spaces, lower() fixes the case, rstrip(".") removes the dot.
# --------------------------------
df["label"] = df["label"].str.strip().str.lower().str.rstrip(".")

print("\n=== 3) NORMALIZE LABELS ===")
print(df["label"].value_counts())

# --------------------------------
# 4) Decode HTML entities
# Some messages contain web leftovers: "&lt;" means "<", "&gt;" means ">", "&amp;" means "&".
# html.unescape turns them back into the real characters.
# --------------------------------
has_entities = df["text"].str.contains("&lt;|&gt;|&amp;")

print("\n=== 4) DECODE HTML ENTITIES ===")
print("Messages with HTML entities:", has_entities.sum())

if has_entities.any():
    example_index = has_entities.idxmax()
    print("Before:", df.loc[example_index, "text"])
    df["text"] = df["text"].apply(html.unescape)
    print("After: ", df.loc[example_index, "text"])

# --------------------------------
# 5) Normalize whitespace
# split() breaks on any run of spaces; " ".join() puts single spaces back,
# which also removes spaces at the start and end.
# --------------------------------
extra_spaces = (df["text"] != df["text"].str.split().str.join(" ")).sum()
df["text"] = df["text"].str.split().str.join(" ")

# Remove messages that became empty after cleaning
df = df[df["text"] != ""]

print("\n=== 5) NORMALIZE WHITESPACE ===")
print("Messages with extra spaces fixed:", extra_spaces)

# --------------------------------
# 6) Remove duplicates
# Done AFTER cleaning, so messages that differed only in spaces are caught too,
# and BEFORE the train/test split in the classification script.
# --------------------------------
before = len(df)
df = df.drop_duplicates(subset=["text"], keep="first")

print("\n=== 6) REMOVE DUPLICATES ===")
print("Rows:", before, "->", len(df))

# --------------------------------
# 7) Final snapshot + save
# --------------------------------
print("\n=== 7) FINAL SNAPSHOT ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")

df.to_csv(CLEAN_PATH, index=False)
print("\nSaved", CLEAN_PATH)
print("Final dataset shape:", df.shape)


