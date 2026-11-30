from pathlib import Path
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_CANDIDATES = [
    SCRIPT_DIR / "dataset" / "sms_spam.csv",
    SCRIPT_DIR / "dataset" / "sms_spam_raw.csv",
    SCRIPT_DIR.parents[2] / "dataset" / "sms_spam_raw.csv",
]
INPUT_FILE = next((path for path in INPUT_CANDIDATES if path.exists()), None)
OUTPUT_FILE = SCRIPT_DIR / "dataset" / "clean_sms_spam_practice.csv"
TEXT_COLUMN = None
LABEL_COLUMN = None

def find_column(explicit_name, candidates, columns):
    if explicit_name is not None:
        if explicit_name not in columns:
            raise ValueError(f"Column {explicit_name!r} was not found.")
        return explicit_name
    return next((c for c in candidates if c in columns), None)

if INPUT_FILE is None:
    searched = ", ".join(str(path) for path in INPUT_CANDIDATES)
    raise FileNotFoundError(f"Dataset not found. Searched: {searched}")

print("===== DATA PROCESSING =====")
df = pd.read_csv(INPUT_FILE)
print("Original rows:", len(df))
print("Columns:", list(df.columns))

text_col = find_column(TEXT_COLUMN, ["text", "message", "sms", "v2"], df.columns)
label_col = find_column(LABEL_COLUMN, ["label", "category", "target", "v1"], df.columns)

if text_col is None or label_col is None:
    raise ValueError(
        "Set TEXT_COLUMN and LABEL_COLUMN to the exact CSV column names. "
        f"Available columns: {list(df.columns)}"
    )

df = df[[label_col, text_col]].copy()
df.columns = ["label", "text"]

print("Missing text:", df["text"].isna().sum())
print("Missing labels:", df["label"].isna().sum())
print("Duplicate texts:", df["text"].duplicated().sum())
print("Original labels:\n", df["label"].value_counts(dropna=False))

df = df.dropna(subset=["text", "label"]).copy()
df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
df = df[df["text"] != ""]
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

if set(df["label"].unique()) != {"ham", "spam"}:
    raise ValueError(
        "Expected labels 'ham' and 'spam' after normalization; "
        f"found {sorted(df['label'].unique())}"
    )

print("Cleaned rows:", len(df))
print("Cleaned labels:\n", df["label"].value_counts())
print(f"Spam share: {(df['label'] == 'spam').mean() * 100:.2f}%")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)
print("Saved:", OUTPUT_FILE)
