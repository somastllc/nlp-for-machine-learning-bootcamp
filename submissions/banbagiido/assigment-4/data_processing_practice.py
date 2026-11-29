import html
import pandas as pd

<<<<<<< HEAD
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
=======
# 1. Load and explore
print("=" * 60)
print("1. Explore the raw dataset")
print("=" * 60)

try:
    df = pd.read_csv("dataset/sms_spam.csv")
except UnicodeDecodeError:
    df = pd.read_csv("dataset/sms_spam.csv", encoding="latin-1")

if "v1" in df.columns:
    df = df.rename(columns={"v1": "label", "v2": "text"})
df = df[["label", "text"]]

print("Columns:", list(df.columns))
print("Number of rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Missing label:", df["label"].isna().sum())
print("Duplicate text:", df["text"].duplicated().sum())

print("\nLabel counts:")
print(df["label"].value_counts(dropna=False))

spam_share = (df["label"] == "spam").mean() * 100
print(f"\nSpam share: {spam_share:.2f}%")

print("\nFirst 5 rows:")
print(df.head())

# 1b. Extra checks
print()
print("=" * 60)
print("1b. Extra checks")
print("=" * 60)

text_only = df["text"].dropna().astype(str)
print("Blank messages (only spaces):", (text_only.str.strip() == "").sum())
print("Messages with spaces at the start or end:", (text_only != text_only.str.strip()).sum())

df["length"] = df["text"].astype(str).str.len()
print("\nMessage length (characters):")
print(df["length"].describe().round(1))

print("\nAverage length by label:")
print(df.groupby("label")["length"].mean().round(1))

dup_rows = df[df["text"].notna() & df["text"].duplicated(keep=False)]
print("\nRows that belong to a duplicate group:", len(dup_rows))
print("Most repeated messages:")
print(dup_rows["text"].value_counts().head(5))

df = df.drop(columns=["length"])

# 2. Clean
print()
print("=" * 60)
print("2. Clean the dataset")
print("=" * 60)

print("Start rows:", len(df))

df = df.dropna(subset=["text"])
print("After removing missing text:", len(df))

df["label"] = df["label"].astype(str).str.strip().str.lower()
print("Labels after cleaning:", sorted(df["label"].unique()))
df = df[df["label"].isin(["ham", "spam"])]
print("After keeping only ham and spam:", len(df))

df["text"] = df["text"].str.strip()
df = df[df["text"] != ""]
print("After removing blank messages:", len(df))

labels_per_text = df.groupby("text")["label"].nunique()
print("Messages with both labels:", (labels_per_text > 1).sum())

df = df.drop_duplicates(subset=["text"])
print("After removing duplicates:", len(df))

df = df.reset_index(drop=True)

# 3. Save
print()
print("=" * 60)
print("3. Save the clean dataset")
print("=" * 60)

df.to_csv("dataset/clean_sms_spam_practice.csv", index=False)
print("Saved: dataset/clean_sms_spam_practice.csv")

check = pd.read_csv("dataset/clean_sms_spam_practice.csv")
print("Rows in saved file:", len(check))
print("Missing text in saved file:", check["text"].isna().sum())
print("Duplicate text in saved file:", check["text"].duplicated().sum())

print("\nFinal label counts:")
print(check["label"].value_counts())
print(f"\nFinal spam share: {(check['label'] == 'spam').mean() * 100:.2f}%")

print("\nSample messages:")
print("Ham:")
for text in check[check["label"] == "ham"]["text"].head(3):
    print("-", text)
print("Spam:")
for text in check[check["label"] == "spam"]["text"].head(3):
    print("-", text)
>>>>>>> b31a6a0 (Fix answers and practice files)
