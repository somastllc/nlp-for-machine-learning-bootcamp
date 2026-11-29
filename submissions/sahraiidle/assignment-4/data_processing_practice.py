import pandas as pd

RAW_PATH = "dataset/sms_spam.csv"
CLEAN_PATH = "dataset/clean_sms_spam_practice.csv"

# --------------------------------
# 1) Explore the raw dataset
# --------------------------------
df = pd.read_csv(RAW_PATH)

print("\n=== 1) EXPLORE THE RAW DATASET ===")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Label counts:")
print(df["label"].value_counts())

spam_share = (df["label"].str.strip().str.lower() == "spam").mean() * 100
print("Spam share:", round(spam_share, 2), "%")


# --------------------------------
# 2) Remove missing text
# --------------------------------
before = len(df)

df = df.dropna(subset=["text"])

print("\n=== 2) REMOVE MISSING TEXT ===")
print("Rows:", before, "->", len(df))


# --------------------------------
# 3) Normalize labels
# --------------------------------
df["label"] = (
    df["label"]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.rstrip(".")
)

print("\n=== 3) NORMALIZE LABELS ===")
print(df["label"].value_counts())


# --------------------------------
# 4) Remove duplicate messages
# --------------------------------
before = len(df)

df = df.drop_duplicates(subset=["text"])

print("\n=== 4) REMOVE DUPLICATE TEXT ===")
print("Rows:", before, "->", len(df))


# --------------------------------
# 5) Final dataset
# --------------------------------
print("\n=== 5) FINAL CLEAN DATASET ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Labels:")
print(df["label"].value_counts())

spam_share = (df["label"] == "spam").mean() * 100
print("Spam share:", round(spam_share, 2), "%")


# --------------------------------
# 6) Save cleaned dataset
# --------------------------------
df.to_csv(CLEAN_PATH, index=False)

print("\n=== 6) SAVE CLEAN DATASET ===")
print("Saved:", CLEAN_PATH)