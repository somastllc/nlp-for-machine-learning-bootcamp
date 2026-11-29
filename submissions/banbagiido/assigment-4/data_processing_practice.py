import html
import pandas as pd

# --------------------------------
# 1) Explore the raw dataset
# --------------------------------
df = pd.read_csv("dataset/sms_spam.csv", encoding="utf-8")

print("\n=== 1) EXPLORE THE DATASET ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Label counts:")
print(df["label"].value_counts())

# --------------------------------
# 2) Remove missing text
# --------------------------------
before = len(df)
df = df.dropna(subset=["text"]).copy()

print("\n=== 2) REMOVE MISSING TEXT ===")
print("Rows:", before, "->", len(df))

# --------------------------------
# 3) Normalize labels
# --------------------------------
df["label"] = df["label"].str.strip().str.lower().str.rstrip(".")

print("\n=== 3) NORMALIZE LABELS ===")
print(df["label"].value_counts())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")

# --------------------------------
# 4) Decode HTML entities
# --------------------------------
df["text"] = df["text"].apply(html.unescape)

print("\n=== 4) DECODE HTML ENTITIES ===")
print("HTML entities decoded")

# --------------------------------
# 5) Normalize whitespace
# --------------------------------
df["text"] = df["text"].str.split().str.join(" ")

print("\n=== 5) NORMALIZE WHITESPACE ===")
print("Whitespace normalized")

# --------------------------------
# 6) Remove duplicate messages
# --------------------------------
before = len(df)
df = df.drop_duplicates(subset=["text"])

print("\n=== 6) REMOVE DUPLICATES ===")
print("Rows:", before, "->", len(df))

# --------------------------------
# 7) Save the cleaned dataset
# --------------------------------
df[["label", "text"]].to_csv(
    "dataset/clean_sms_spam_practice.csv",
    index=False
)

print("\n=== 7) FINAL DATASET ===")
print("Rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 2), "%")
print("Saved: dataset/clean_sms_spam_practice.csv")
