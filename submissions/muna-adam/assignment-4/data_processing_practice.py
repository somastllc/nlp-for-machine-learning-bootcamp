import html

import pandas as pd

RAW_PATH = "dataset/sms_spam_raw.csv"
CLEAN_PATH = "dataset/clean_sms_spam.csv"

# Step 1: Load Dataset

print("=" * 50)
print("STEP 1: LOADING DATASET")
print("=" * 50)

df = pd.read_csv("dataset/sms_spam_raw.csv")

print("Dataset loaded successfully!")

print("\nSTEP 1: DATASET INFORMATION")


print("Dataset shape:", df.shape)


print("\nColumn names:")
print(df.columns)


print("\nFirst 5 messages:")
print(df.head())


print("\nData types:")
print(df.dtypes)

print("\nSTEP 2: CLEANING LABELS")


df["label"] = df["label"].str.strip().str.lower()

df["label"] = df["label"].str.rstrip(".")

print("Labels after cleaning:")
print(df["label"].value_counts())

print("\nSTEP 3: HANDLING MISSING VALUES")

print("Missing text before cleaning:", df["text"].isna().sum())

# Remove rows with missing text
df = df.dropna(subset=["text"])

print("Missing text after cleaning:", df["text"].isna().sum())

print("Rows remaining:", len(df))


print("\nSTEP 4: REMOVING DUPLICATES")

print("Duplicates before cleaning:", df["text"].duplicated().sum())

# Remove duplicate messages
df = df.drop_duplicates(subset=["text"], keep="first")

print("Duplicates after cleaning:", df["text"].duplicated().sum())

print("Rows after removing duplicates:", len(df))

print("\nSTEP 5: SAVING CLEANED DATASET")

df.to_csv("dataset/clean_sms_spam_practice.csv", index=False)

print("Cleaned dataset saved successfully!")

print("\nFinal dataset shape:", df.shape)

print("\nFinal label counts:")
print(df["label"].value_counts())