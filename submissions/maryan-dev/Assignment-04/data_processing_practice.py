import pandas as pd
import html

INPUT_PATH = "spam/Data/sms_spam_raw.csv"
OUTPUT_PATH = "spam/Data/clean_sms_spam_practice.csv"

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(INPUT_PATH)

print("\n" + "=" * 60)
print("1. INITIAL DATASET")
print("=" * 60)

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# ==========================================
# 2. SELECT TEXT AND LABEL COLUMNS
# ==========================================

# Some SMS datasets use v1 and v2
if "v1" in df.columns and "v2" in df.columns:
    df = df[["v1", "v2"]]
    df.columns = ["label", "text"]

else:
    df = df[["label", "text"]]

# ==========================================
# 3. CLEAN TEXT
# ==========================================

df["text"] = df["text"].fillna("").astype(str)

# Decode HTML characters
df["text"] = df["text"].apply(html.unescape)

# Remove extra spaces
df["text"] = df["text"].str.replace(
    r"\s+", " ", regex=True
).str.strip()

# ==========================================
# 4. CLEAN LABELS
# ==========================================

df["label"] = df["label"].astype(str).str.lower().str.strip()

df["label"] = df["label"].replace({
    "0": "ham",
    "1": "spam"
})

# ==========================================
# 5. CHECK DATA QUALITY
# ==========================================

print("\n" + "=" * 60)
print("2. DATA QUALITY")
print("=" * 60)

print("Empty messages:", df["text"].eq("").sum())
print("Duplicate messages:", df["text"].duplicated().sum())
print("Label counts:")
print(df["label"].value_counts())

# ==========================================
# 6. REMOVE EMPTY AND DUPLICATE ROWS
# ==========================================

df = df[df["text"] != ""]

df = df[df["label"].isin(["ham", "spam"])]

df = df.drop_duplicates(subset="text")

df = df.reset_index(drop=True)

# ==========================================
# 7. FINAL DATASET
# ==========================================

print("\n" + "=" * 60)
print("3. CLEAN DATASET")
print("=" * 60)

print("Final shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicates:", df["text"].duplicated().sum())
print("Labels:")
print(df["label"].value_counts())

print(
    "Spam percentage:",
    round((df["label"] == "spam").mean() * 100, 2),
    "%"
)

# ==========================================
# 8. SAVE CLEAN DATASET
# ==========================================

df.to_csv(OUTPUT_PATH, index=False)

print("\nClean dataset saved:", OUTPUT_PATH)
