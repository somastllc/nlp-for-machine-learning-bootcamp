import html

import pandas as pd

RAW_PATH = "dataset/sms_spam.csv"
CLEAN_PATH = "dataset/clean_sms_spam_practice.csv"

# 1) Load + explore the raw SMS dataset
df = pd.read_csv(RAW_PATH)

print("\n=== 1) EXPLORE THE RAW DATASET ===")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Original label counts:", df["label"].value_counts().to_dict())
print("Original 'spam' label share:", round((df["label"] == "spam").mean() * 100, 2), "%")
print("First 3 messages:")
print(df.head(3).to_string(index=False))

# 2) Remove rows with missing message text
before = len(df)
df = df.dropna(subset=["text"]).copy()

print("\n=== 2) DROP MISSING TEXT ===")
print("Rows:", before, "->", len(df))

# 3) Normalize labels
df["label"] = df["label"].str.strip().str.lower().str.rstrip(".")

print("\n=== 3) NORMALIZE LABELS ===")
print("Clean label counts:", df["label"].value_counts().to_dict())
print("Spam share after label normalization:", round((df["label"] == "spam").mean() * 100, 2), "%")

# 4) Decode HTML entities
entity_count = df["text"].str.contains(r"&(?:amp|lt|gt|quot|#\d+);", regex=True).sum()
df["text"] = df["text"].apply(html.unescape)

print("\n=== 4) DECODE HTML ENTITIES ===")
print("Messages containing common HTML entities:", entity_count)

# 5) Normalize whitespace
before_spaces = (df["text"] != df["text"].str.split().str.join(" ")).sum()
df["text"] = df["text"].str.split().str.join(" ")

print("\n=== 5) NORMALIZE WHITESPACE ===")
print("Messages with whitespace differences:", before_spaces)

# 6) Remove duplicate messages
before = len(df)
duplicates = df["text"].duplicated().sum()
df = df.drop_duplicates(subset=["text"]).copy()

print("\n=== 6) REMOVE DUPLICATES ===")
print("Duplicate texts removed:", duplicates)
print("Rows:", before, "->", len(df))

# 7) Final snapshot + save
print("\n=== 7) FINAL CLEAN DATASET ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")

df.to_csv(CLEAN_PATH, index=False)
print("Saved:", CLEAN_PATH)
