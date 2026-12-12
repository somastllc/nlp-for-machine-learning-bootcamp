# Assignment 4 - Part B

from pathlib import Path

import pandas as pd

INPUT_PATH = Path("dataset/sms_spam.csv")
OUTPUT_PATH = Path("dataset/clean_sms_spam_practice.csv")

# Different copies of this dataset use different column names; map them to label/text.
COLUMN_ALIASES = {
    "label": ["label", "v1", "category", "class", "target"],
    "text": ["text", "v2", "message", "sms", "msg"],
}


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def standardise_columns(df):
    lower = {c.lower().strip(): c for c in df.columns}
    rename = {}
    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower:
                rename[lower[alias]] = target
                break
    df = df.rename(columns=rename)
    missing = {"label", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"Could not find columns {missing} in {list(df.columns)}")
    return df[["label", "text"]]


#1. Load
heading("DATA PROCESSING PRACTICE - SMS SPAM DATASET")
raw = pd.read_csv(INPUT_PATH, encoding="latin-1")
df = standardise_columns(raw)
print(f"Loaded file: {INPUT_PATH}")
print(f"Columns used: {list(df.columns)}")

#2. Explore
heading("TASK 1: EXPLORE THE DATA")
n_rows = len(df)
print("Raw label values (before fixing spelling/spaces):")
for label, count in df["label"].value_counts(dropna=False).items():
    print(f"  {label!r:<10} {count:>5}")
# Normalise labels: 'HAM ', ' ham', 'ham.', 'Spam' -> 'ham' / 'spam'
df["label"] = df["label"].astype(str).str.strip().str.lower().str.rstrip(".").str.strip()
print(f"Label values after normalising: {sorted(df['label'].unique())}\n")
# Strip surrounding spaces so ' hello' and 'hello' count as the same message.
df["text"] = df["text"].astype("string").str.strip()
# Treat empty / whitespace-only strings as missing too.
text_stripped = df["text"].astype("string").str.strip()
missing_mask = df["text"].isna() | (text_stripped == "")
n_missing = int(missing_mask.sum())
n_duplicates = int(df.loc[~missing_mask, "text"].duplicated().sum())

print(f"Number of rows:            {n_rows}")
print(f"Rows with missing text:    {n_missing}")
print(f"Duplicate text messages:   {n_duplicates}  (extra copies beyond the first,"
      " after trimming spaces)")
print("\nLabel counts (all rows, after normalising labels):")
counts = df["label"].value_counts()
for label, count in counts.items():
    print(f"  {label:<5} {count:>5}  ({count / n_rows:.2%})")
print(f"\nShare of messages that are spam: {counts.get('spam', 0) / n_rows:.2%}")

print("\nExample messages:")
for label in ["ham", "spam"]:
    example = df.loc[df["label"] == label, "text"].iloc[0]
    print(f"  [{label}] {example[:100]}")

#3. Clean
heading("TASK 2: CLEAN THE DATA")
clean = df.loc[~missing_mask].copy()
print(f"After removing missing text:  {len(clean)} rows (removed {n_rows - len(clean)})")
before = len(clean)
clean = clean.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
print(f"After removing duplicates:    {len(clean)} rows (removed {before - len(clean)})")

clean_counts = clean["label"].value_counts()
print("\nLabel counts after cleaning:")
for label, count in clean_counts.items():
    print(f"  {label:<5} {count:>5}  ({count / len(clean):.2%})")
print(f"Spam share after cleaning: {clean_counts.get('spam', 0) / len(clean):.2%}")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
clean.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved cleaned data to: {OUTPUT_PATH}")
