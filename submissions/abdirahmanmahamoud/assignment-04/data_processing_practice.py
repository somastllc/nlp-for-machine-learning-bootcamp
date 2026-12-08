import html
import pandas as pd

RAW_PATH = "../../../dataset/sms_spam_raw.csv"
CLEAN_PATH = "dataset/sms_spam_clean.csv"

# Load + initial snapshot
df = pd.read_csv(RAW_PATH)

print("\ninitial snapshot")
print("Rows:", len(df), "| Columns:", df.columns.tolist())
print(df.head())

print("\nmissing values")
print(df.isnull().sum())

print("\nlabel values")
print(df["label"].value_counts())

# Drop rows with missing text
before = len(df)
df = df.dropna(subset=["text"])

print("Rows:", before, "->", len(df))

# Normalize the labels span, han

df["label"] = df["label"].str.strip().str.lower().str.rstrip(".")

print("\nnormalize labels")
print(df["label"].value_counts())

# Decode HTML entities
has_entities = df["text"].str.contains("&lt;|&gt;|&amp;")
example_index = has_entities.idxmax()

print("\ndecode html entities")
print("Messages with HTML entities:", has_entities.sum())
print("Before:", df.loc[example_index, "text"])
df["text"] = df["text"].apply(html.unescape)
print("After:", df.loc[example_index, "text"])

# Normalize whitespace
extra_spaces = (df["text"] != df["text"].str.split().str.join(" ")).sum()
df["text"] = df["text"].str.split().str.join(" ")

print("\nnormalize whitespace")
print("Messages with extra spaces fix:", extra_spaces)

# Remove duplicates
before = len(df)
df = df.drop_duplicates(subset=["text"])

print("\nremove duplicates")
print("Rows:", before, "->", len(df))

# Save the cleaned dataset

print("\nfinal snapshot")
print('Rows:', len(df))
print("Missing text:", df["text"].isna().sum())
print("Labels:", df["label"].value_counts().to_dict())
print("Spam share:", round((df["label"] == "spam").mean() * 100, 1), "%")

df.to_csv(CLEAN_PATH, index=False)
print("\nSaved", CLEAN_PATH)