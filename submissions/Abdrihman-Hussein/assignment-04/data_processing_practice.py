# ============================================================
# Assignment 4 - Data processing
# Student: Abdrihman Hussein
# Explores the raw SMS data, cleans it, and saves a clean CSV.
#
# Run from anywhere:
#   python data_processing_practice.py > output.txt
# ============================================================

import sys
from pathlib import Path

import pandas as pd

# Windows does not use UTF-8 by default, and some SMS contain special characters.
sys.stdout.reconfigure(encoding="utf-8")

# The script lives in submissions/<user>/assignment-04/, so go up three
# levels to the repository root and then into dataset/.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
RAW_PATH = REPO_ROOT / "dataset" / "sms_spam.csv"
if not RAW_PATH.exists():
    RAW_PATH = REPO_ROOT / "dataset" / "sms_spam_raw.csv"
CLEAN_PATH = REPO_ROOT / "dataset" / "clean_sms_spam_practice.csv"

if not RAW_PATH.exists():
    raise SystemExit(f"Raw data not found: {RAW_PATH}")

# --------------------------------
# 1) Explore the raw data
# One row = one SMS message with a label: ham (normal) or spam.
# The raw file still contains missing text, duplicate messages and
# labels written in different ways ("HAM ", "Spam", "ham.").
# --------------------------------
df = pd.read_csv(RAW_PATH, encoding="utf-8")

print("\n=== 1) EXPLORE THE RAW DATA ===")
print("File:", RAW_PATH.relative_to(REPO_ROOT).as_posix())
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("\nRaw label counts:")
print(df["label"].value_counts().to_string())

raw_spam_share = (df["label"].str.strip().str.lower().str.rstrip(".") == "spam").mean() * 100
print("\nSpam share (labels normalized only for this count):", round(raw_spam_share, 2), "%")

# --------------------------------
# 2a) Clean the data and save it
# Missing text cannot be classified, so drop those rows first.
# Normalize the labels, then remove duplicate messages BEFORE splitting:
# a duplicate in both train and test would let the model "remember" the
# test message and would make the score look better than it is.
# --------------------------------
print("\n=== 2a) CLEAN THE DATA AND SAVE IT ===")
rows_before_missing = len(df)
duplicate_missing = df.loc[df["text"].isna(), "text"].duplicated().sum()
print("Duplicate values inside the missing-text rows:", duplicate_missing)
df = df.dropna(subset=["text"]).copy()
print("Rows:", rows_before_missing, "->", len(df), "after dropping missing text")

df["label"] = df["label"].str.strip().str.lower().str.rstrip(".")
if not set(df["label"]).issubset({"ham", "spam"}):
    raise SystemExit("Unexpected labels: " + str(sorted(set(df["label"]) - {"ham", "spam"})))

print("Label counts after normalizing:")
print(df["label"].value_counts().to_string())

rows_before_duplicates = len(df)
df = df.drop_duplicates(subset=["text"]).copy()
print("\nRows:", rows_before_duplicates, "->", len(df), "after removing duplicate text")
print("Duplicates removed:", rows_before_duplicates - len(df))

print("\nFinal label counts:")
print(df["label"].value_counts().to_string())
print("Final spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")

df.to_csv(CLEAN_PATH, index=False, encoding="utf-8")
print("\nSaved cleaned data to:", CLEAN_PATH.relative_to(REPO_ROOT).as_posix())
print("Saved rows:", len(df))
