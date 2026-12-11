"""
Assignment 4 - Part B
Explore and clean the SMS dataset.
Run from the assignment-04 folder:
    python data_processing_practice.py
"""
import html
import pandas as pd

RAW_PATH = "dataset/sms_spam_raw.csv"
CLEAN_PATH = "dataset/clean_sms_spam_practice.csv"

df = pd.read_csv(RAW_PATH)

print("\n=== TASK 1: INITIAL DATA EXPLORATION ===")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text (including repeated missing values):", df["text"].duplicated().sum())
print("Label counts before cleaning:")
print(df["label"].value_counts(dropna=False))
initial_labels = df["label"].astype("string").str.strip().str.lower().str.rstrip(".")
print("Initial spam share:", round((initial_labels == "spam").mean() * 100, 2), "%")

print("\n=== TASK 2: CLEAN THE DATA ===")
before_missing = len(df)
df = df.dropna(subset=["text", "label"]).copy()
print("Rows after removing missing text/label:", before_missing, "->", len(df))

df["label"] = (
    df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
)
df["text"] = df["text"].astype(str).apply(html.unescape)
df["text"] = df["text"].str.split().str.join(" ")

# Keep only the two expected classes, then remove empty text.
before_valid = len(df)
df = df[df["label"].isin(["ham", "spam"])].copy()
df = df[df["text"].str.len() > 0].copy()
print("Rows after label normalization/validation and empty-text removal:", before_valid, "->", len(df))

before_duplicates = len(df)
df = df.drop_duplicates(subset=["text"], keep="first").copy()
print("Rows after duplicate removal:", before_duplicates, "->", len(df))

print("\n=== FINAL CLEAN DATASET ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Label counts:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")

df.to_csv(CLEAN_PATH, index=False)
print("Saved:", CLEAN_PATH)
