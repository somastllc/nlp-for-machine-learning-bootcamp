import pandas as pd
import re

print("=" * 60)
print("DATA PROCESSING PRACTICE - SMS SPAM DATASET")
print("=" * 60)

# Step 1: Load dataset
print("\n--- STEP 1: LOAD DATASET ---")

df = pd.read_csv("dataset/sms_spam_raw.csv", encoding="latin-1")

# Automatically identify the dataset columns
if "v1" in df.columns and "v2" in df.columns:
    df = df.rename(columns={"v1": "label", "v2": "text"})
elif "Category" in df.columns and "Message" in df.columns:
    df = df.rename(columns={"Category": "label", "Message": "text"})
elif "label" in df.columns and "text" in df.columns:
    pass
else:
    df = df.iloc[:, :2]
    df.columns = ["label", "text"]

df = df[["label", "text"]]

print("Dataset loaded successfully!")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())

# Step 2: Explore dataset
print("\n--- STEP 2: DATA EXPLORATION ---")

print("Total rows:", len(df))
print("Missing text:", df["text"].isna().sum())
print("Duplicate messages:", df["text"].duplicated().sum())

print("\nLabel counts:")
print(df["label"].value_counts())

spam_count = (df["label"].str.lower() == "spam").sum()
total_count = len(df)

print("\nSpam messages:", spam_count)
print("Spam share:", round(spam_count / total_count * 100, 2), "%")

# Step 3: Clean dataset
print("\n--- STEP 3: CLEAN DATA ---")

df = df.dropna(subset=["text", "label"]).copy()

# Normalize message whitespace
df["text"] = df["text"].astype(str).apply(
    lambda x: re.sub(r"\s+", " ", x).strip()
)

# Normalize labels
df["label"] = df["label"].astype(str).str.lower().str.strip()

# Remove duplicate messages
df = df.drop_duplicates(subset="text").reset_index(drop=True)

print("Rows after cleaning:", len(df))
print("Missing text after cleaning:", df["text"].isna().sum())
print("Duplicate messages after cleaning:", df["text"].duplicated().sum())

print("\nClean label counts:")
print(df["label"].value_counts())

# Step 4: Save cleaned dataset
print("\n--- STEP 4: SAVE CLEANED DATA ---")

df.to_csv("dataset/clean_sms_spam_practice.csv", index=False)

print("Cleaned dataset saved successfully!")
print("File: dataset/clean_sms_spam_practice.csv")

print("\n" + "=" * 60)
print("DATA PROCESSING COMPLETED")
print("=" * 60)