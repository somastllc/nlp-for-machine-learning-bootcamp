# data_processing_practice.py

import pandas as pd

RAW_PATH = "dataset/sms_spam_raw.csv"
CLEAN_PATH = "dataset/clean_sms_spam_practice.csv"

# 1. Load dataset
df = pd.read_csv(RAW_PATH)

if "v1" in df.columns and "v2" in df.columns:
    df = df.rename(columns={"v1": "label", "v2": "text"})

print("\n=== 1) EXPLORE DATASET ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Label counts:")
print(df["label"].value_counts())

# 2. Normalize labels
df["label"] = df["label"].str.strip().str.lower().str.rstrip(".")

# 3. Spam share
print("\n=== 2) SPAM SHARE ===")
spam_share = (df["label"] == "spam").mean() * 100
print("Spam share:", round(spam_share, 2), "%")

# 4. Remove missing text
print("\n=== 3) REMOVE MISSING TEXT ===")
before = len(df)
df = df.dropna(subset=["text"])
print("Rows:", before, "->", len(df))

# 5. Normalize text
print("\n=== 4) NORMALIZE TEXT ===")
df["text"] = df["text"].astype(str).str.split().str.join(" ")
print(df["text"].head())

# 6. Remove duplicates
print("\n=== 5) REMOVE DUPLICATES ===")
before = len(df)
df = df.drop_duplicates(subset=["text"])
print("Rows:", before, "->", len(df))

# 7. Final dataset
print("\n=== 6) FINAL DATASET ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")

# 8. Save dataset
df.to_csv(CLEAN_PATH, index=False)

print("\n=== 7) SAVE DATASET ===")
print("Saved:", CLEAN_PATH)