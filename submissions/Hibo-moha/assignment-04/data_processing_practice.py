
import pandas as pd
from pathlib import Path

# ==========================================
# STEP 1: LOAD SMS SPAM DATASET
# ==========================================

print("\n========== STEP 1: LOAD DATASET ==========")

file_path = Path("dataset/sms_spam_raw.csv")

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())


# ==========================================
# STEP 2: EXPLORE DATASET
# ==========================================

print("\n========== STEP 2: DATA EXPLORATION ==========")

print("Total number of rows:", len(df))

print("\nMissing values:")
print(df.isnull().sum())

# Identify text and label columns
text_candidates = ["message", "text", "sms", "v2"]
label_candidates = ["label", "category", "target", "v1"]

text_col = next(
    (col for col in text_candidates if col in df.columns),
    None
)

label_col = next(
    (col for col in label_candidates if col in df.columns),
    None
)

if text_col is None or label_col is None:
    raise ValueError(
        "Could not identify text and label columns. "
        "Check the dataset column names."
    )

print("\nText column:", text_col)
print("Label column:", label_col)


# Normalize labels
df[label_col] = (
    df[label_col]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.rstrip(".")
)

print("\nMissing text:", df[text_col].isnull().sum())

print("\nDuplicate messages:", df.duplicated(subset=[text_col]).sum())

print("\nLabel counts:")
print(df[label_col].value_counts())

spam_count = (
    df[label_col].astype(str).str.strip().str.lower() == "spam"
).sum()

spam_share = spam_count / len(df) * 100 if len(df) else 0

print(f"\nSpam messages: {spam_count}")
print(f"Spam share: {spam_share:.2f}%")


# ==========================================
# STEP 3: CLEAN DATASET
# ==========================================

print("\n========== STEP 3: DATA CLEANING ==========")

before_cleaning = len(df)

df = df.dropna(subset=[text_col])

print("Rows after removing missing text:", len(df))

df = df.drop_duplicates(subset=[text_col])

print("Rows after removing duplicates:", len(df))

removed_rows = before_cleaning - len(df)

print("Total rows removed:", removed_rows)


# ==========================================
# STEP 4: SAVE CLEANED DATASET
# ==========================================

print("\n========== STEP 4: SAVE CLEANED DATASET ==========")

output_path = Path("dataset/clean_sms_spam_practice.csv")

df.to_csv(output_path, index=False)

print("Cleaned dataset saved successfully!")
print("Output file:", output_path)
print("Final dataset shape:", df.shape)

print("\n========== DATA PROCESSING COMPLETED ==========")
