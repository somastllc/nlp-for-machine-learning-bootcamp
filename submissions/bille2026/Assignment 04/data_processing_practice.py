
import pandas as pd

# Load the SMS Spam dataset
df = pd.read_csv("dataset/sms_spam_raw.csv")

# # Display the first five rows
# print("FIRST FIVE ROWS:")
# print(df.head())

# # Display dataset information
# print("\nDATASET INFORMATION:")
# print(df.info())

# # Display column names
# print("\nCOLUMN NAMES:")
# print(df.columns.tolist())


# 1. Dataset shape
print("DATASET SHAPE:")
print(df.shape)

# 2. First five rows
print("\nFIRST FIVE ROWS:")
print(df.head())

# 3. Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# 4. Duplicate messages
print("\nDUPLICATE MESSAGES:")
print(df["text"].dropna().duplicated().sum())

# 5. Label distribution
print("\nLABEL COUNTS:")
print(df["label"].value_counts())

# 6. Spam percentage
spam_count = (df["label"] == "spam").sum()
total_count = len(df)

spam_percentage = (spam_count / total_count) * 100

print("\nSPAM PERCENTAGE:")
print(f"{spam_percentage:.2f}%")

# 7. Dataset information
print("\nDATASET INFORMATION:")
df.info()



import pandas as pd

# Load dataset
df = pd.read_csv("dataset/sms_spam_raw.csv")

print("ORIGINAL DATASET SHAPE:")
print(df.shape)

# Step 1: Normalize labels
df["label"] = (
    df["label"]
    .str.strip()
    .str.lower()
    .str.rstrip(".")
)

# Step 2: Remove missing and empty values
df = df.dropna(subset=["label", "text"])
df["text"] = df["text"].str.strip()
df = df[df["text"] != ""]

# Step 3: Check valid labels
print("\nLABELS AFTER NORMALIZATION:")
print(df["label"].value_counts())

print("\nUNEXPECTED LABELS:")
print(df[~df["label"].isin(["ham", "spam"])]["label"].unique())

# Stop if unexpected labels exist
if not df["label"].isin(["ham", "spam"]).all():
    raise ValueError("Unexpected labels found!")

# Step 4: Check duplicate messages with conflicting labels
conflicts = df.groupby("text")["label"].nunique()
print("\nMESSAGES WITH CONFLICTING LABELS:")
print((conflicts > 1).sum())

# Step 5: Remove duplicate messages
df = df.drop_duplicates(subset=["text"], keep="first")

# Step 6: Display cleaned dataset information
print("\nCLEANED DATASET SHAPE:")
print(df.shape)

print("\nCLEANED LABEL COUNTS:")
print(df["label"].value_counts())

spam_percentage = (df["label"] == "spam").mean() * 100

print("\nCLEANED SPAM PERCENTAGE:")
print(f"{spam_percentage:.2f}%")

# Step 7: Save cleaned dataset
df.to_csv("dataset/clean_sms_spam_practice.csv", index=False)

print("\nCleaned dataset saved successfully!")
