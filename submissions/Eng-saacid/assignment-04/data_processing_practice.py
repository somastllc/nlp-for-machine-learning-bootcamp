
# ================================================
# ASSIGNMENT 4 - CLASSICAL CLASSIFICATION
# FILE 1: DATA PROCESSING PRACTICE
# ================================================

import html
from pathlib import Path

import pandas as pd


# --------------------------------
# 1) FILE PATHS
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

RAW_PATH = BASE_DIR / "dataset" / "sms_spam_raw.csv"
CLEAN_PATH = BASE_DIR / "dataset" / "clean_sms_spam_practice.csv"


# --------------------------------
# 2) LOAD RAW DATASET
# --------------------------------

if not RAW_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {RAW_PATH}")

df = pd.read_csv(RAW_PATH)

original_rows = len(df)

print("\n=== 1) LOAD DATASET ===")
print("Dataset shape:", df.shape)
print("Original rows:", original_rows)
print("\nFirst 5 rows:")
print(df.head())


# --------------------------------
# 3) CHECK DATASET INFORMATION
# --------------------------------

print("\n=== 2) DATASET INFORMATION ===")

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nOriginal label distribution:")
print(df["label"].value_counts(dropna=False))


# --------------------------------
# 4) NORMALIZE LABELS
# Convert labels to lowercase
# Remove unnecessary spaces and dots
# --------------------------------

df["label"] = (
    df["label"]
    .astype("string")
    .str.strip()
    .str.lower()
    .str.rstrip(".")
)

print("\n=== 3) NORMALIZE LABELS ===")
print(df["label"].value_counts(dropna=False))


# --------------------------------
# 5) REMOVE MISSING AND EMPTY TEXT
# A message without text cannot be classified.
# --------------------------------

before = len(df)

df = df.dropna(subset=["text"]).copy()

df["text"] = df["text"].astype(str).str.strip()

df = df[df["text"] != ""].copy()

print("\n=== 4) REMOVE MISSING / EMPTY TEXT ===")
print("Rows:", before, "->", len(df))
print("Rows removed:", before - len(df))


# --------------------------------
# 6) CHECK LABEL VALUES
# Only ham and spam are expected.
# --------------------------------

print("\n=== 5) CHECK LABEL VALUES ===")

print("Unique labels:", df["label"].unique())

invalid_labels = df[~df["label"].isin(["ham", "spam"])]

if not invalid_labels.empty:
    print("\nInvalid labels found:")
    print(invalid_labels["label"].value_counts())
    raise ValueError("Dataset contains labels other than ham and spam.")

print("All labels are valid.")


# --------------------------------
# 7) CLEAN MESSAGE TEXT
# Decode HTML entities and normalize spaces.
# --------------------------------

df["text"] = df["text"].apply(html.unescape)

df["text"] = df["text"].apply(
    lambda message: " ".join(message.split())
)

print("\n=== 6) CLEAN MESSAGE TEXT ===")
print("Text cleaning completed.")

print("\nExample cleaned messages:")
print(df["text"].head())


# --------------------------------
# 8) REMOVE DUPLICATE MESSAGES
# Duplicate messages can affect model evaluation.
# --------------------------------

before = len(df)

df = df.drop_duplicates(subset=["text"]).copy()

print("\n=== 7) REMOVE DUPLICATES ===")
print("Rows:", before, "->", len(df))
print("Duplicates removed:", before - len(df))


# --------------------------------
# 9) FINAL DATASET SUMMARY
# --------------------------------

print("\n=== 8) FINAL DATASET SUMMARY ===")

print("Original rows:", original_rows)
print("Final rows:", len(df))
print("Rows removed:", original_rows - len(df))

print("\nFinal dataset shape:")
print(df.shape)

print("\nFinal label distribution:")
print(df["label"].value_counts())

print("\nLabel percentages:")
print(
    (df["label"].value_counts(normalize=True) * 100).round(2)
)


# --------------------------------
# 10) SAVE CLEANED DATASET
# --------------------------------

CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(CLEAN_PATH, index=False)

print("\n=== 9) SAVE CLEANED DATASET ===")
print("Saved successfully!")
print("Output file:", CLEAN_PATH.name)

# print("\nData processing completed.")
