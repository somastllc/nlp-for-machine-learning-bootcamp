import html
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

RAW_PATH = "dataset/sms_spam.csv"
CLEAN_PATH = "dataset/clean_sms_spam_practice.csv"


def heading(number, title):
    print("\n=== " + str(number) + ") " + title + " ===")


df = pd.read_csv(RAW_PATH)

heading(1, "EXPLORE THE RAW DATA")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print("Missing text:", df["text"].isna().sum())
print("Missing label:", df["label"].isna().sum())
print("Duplicate text (exact copies):", df["text"].dropna().duplicated().sum())
print("Raw label counts:")
print(df["label"].value_counts().to_string())
normalized = df["label"].str.strip().str.lower().str.rstrip(".")
print("Label counts after strip, lower and removing the dot:", normalized.value_counts().to_dict())
print("Spam share of the raw rows:", round((normalized == "spam").mean() * 100, 1), "%")

heading(2, "DROP MISSING TEXT")
before = len(df)
df = df.dropna(subset=["text"])
print("Rows:", before, "->", len(df))

heading(3, "NORMALIZE THE LABELS")
df["label"] = df["label"].str.strip().str.lower().str.rstrip(".")
print("Labels:", df["label"].value_counts().to_dict())

heading(4, "DECODE HTML ENTITIES")
has_entities = df["text"].str.contains("&lt;|&gt;|&amp;")
print("Messages with HTML entities:", has_entities.sum())
if has_entities.any():
    example_index = has_entities.idxmax()
    print("Before:", df.loc[example_index, "text"])
    df["text"] = df["text"].apply(html.unescape)
    print("After: ", df.loc[example_index, "text"])

heading(5, "NORMALIZE WHITESPACE")
extra_spaces = (df["text"] != df["text"].str.split().str.join(" ")).sum()
df["text"] = df["text"].str.split().str.join(" ")
print("Messages with extra spaces fixed:", extra_spaces)

heading(6, "REMOVE DUPLICATES")
before = len(df)
df = df.drop_duplicates(subset=["text"])
print("Rows:", before, "->", len(df))

heading(7, "FINAL SNAPSHOT AND SAVE")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 1), "%")
df.to_csv(CLEAN_PATH, index=False)
print("Saved", CLEAN_PATH)
