import pandas as pd
# File paths
RAW_DATA_PATH = "dataset/sms_raw_data.csv"
CLEAN_DATA_PATH = "dataset/clean_sms_spam_practice.csv"

# Load dataset
df = pd.read_csv(
    RAW_DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"]
)

print("\n========== 1. DATA EXPLORATION ==========")

# Total rows
print("Total rows:", len(df))

# Missing messages
print("Missing messages:", df["message"].isnull().sum())

# Duplicate messages
print("Duplicate messages:", df["message"].duplicated().sum())

# Label distribution
print("\nLabel distribution:")
print(df["label"].value_counts())

# Spam percentage
spam_share = (df["label"] == "spam").mean() * 100
print(f"\nSpam share: {spam_share:.2f}%")

print("\n========== 2. DATA CLEANING ==========")

# Remove missing messages
df = df.dropna(subset=["message"]).copy()

# Remove empty messages
df["message"] = df["message"].astype(str).str.strip()
df = df[df["message"] != ""]

# Remove duplicate messages
df = df.drop_duplicates(subset=["message"])

# Reset index
df = df.reset_index(drop=True)

print("Rows after cleaning:", len(df))
print("Remaining missing messages:", df["message"].isnull().sum())
print("Remaining duplicates:", df["message"].duplicated().sum())

print("\nClean label distribution:")
print(df["label"].value_counts())

# Save cleaned dataset
df.to_csv(CLEAN_DATA_PATH, index=False)

print("\nClean dataset saved to:", CLEAN_DATA_PATH)
print("========== PROCESSING COMPLETED ==========")