# Assignment 4 - Part B: explore and clean the SMS dataset
# Run: python data_processing_practice.py > output.txt

import html
import pandas as pd

# Step 0: read the raw data
df = pd.read_csv("dataset/sms_spam.csv")


# ============================================================
print("\n===== TASK 1: EXPLORE =====")
# ============================================================

print("Number of rows:", len(df))
print("Missing text:", df["text"].isna().sum())

# duplicated() is True for the 2nd, 3rd... copy of a message
print("Duplicate text:", df["text"].dropna().duplicated().sum())

print("\nLabel counts (raw):")
print(df["label"].value_counts())

# The labels are messy: "ham", "HAM", "Ham", "ham.", " ham" ...
# Make them all clean: remove spaces, make lowercase, remove the dot.
df["label"] = df["label"].str.strip()
df["label"] = df["label"].str.lower()
df["label"] = df["label"].str.rstrip(".")

print("\nLabel counts (after fixing the labels):")
print(df["label"].value_counts())

spam_share = (df["label"] == "spam").mean() * 100
print("Spam share:", round(spam_share, 2), "%")


# ============================================================
print("\n===== TASK 2: CLEAN =====")
# ============================================================

# 1) Remove rows with no text
rows_before = len(df)
df = df.dropna(subset=["text"])
print("Remove missing text:", rows_before, "->", len(df), "rows")

# 2) Small text fixes so that copies look exactly the same:
#    "&lt;" becomes "<", "&amp;" becomes "&", and double spaces become one space.
df["text"] = df["text"].apply(html.unescape)
df["text"] = df["text"].str.split().str.join(" ")
print("Duplicates after the text fixes:", df["text"].duplicated().sum())

# 3) Remove duplicate messages (keep the first copy)
rows_before = len(df)
df = df.drop_duplicates(subset=["text"])
print("Remove duplicates:", rows_before, "->", len(df), "rows")

# 4) Check the clean data
print("\nClean data:")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Label counts:")
print(df["label"].value_counts())
spam_share = (df["label"] == "spam").mean() * 100
print("Spam share:", round(spam_share, 2), "%")

# 5) Save the clean data for the classifier script
df.to_csv("dataset/clean_sms_spam_practice.csv", index=False)
print("\nSaved: dataset/clean_sms_spam_practice.csv")
