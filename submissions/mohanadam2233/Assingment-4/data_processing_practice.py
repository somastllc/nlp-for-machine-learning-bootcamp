"""Explore, clean, and save the SMS spam dataset."""
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "dataset" / "sms_spam_raw.csv"
OUTPUT_FILE = BASE_DIR / "dataset" / "clean_sms_spam_practice.csv"


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main() -> None:
    heading("STEP 1 — LOAD AND EXPLORE THE SMS DATASET")
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

    data = pd.read_csv(INPUT_FILE)
    # Accept the expected column names and common alternatives.
    lower_to_original = {str(column).strip().lower(): column for column in data.columns}
    label_col = lower_to_original.get("label") or lower_to_original.get("category") or lower_to_original.get("v1")
    text_col = lower_to_original.get("text") or lower_to_original.get("message") or lower_to_original.get("sms") or lower_to_original.get("v2")
    if label_col is None or text_col is None:
        raise ValueError(f"Could not identify label/text columns. Found: {list(data.columns)}")
    data = data[[label_col, text_col]].copy()
    data.columns = ["label", "text"]
    data["label"] = data["label"].astype("string").str.strip().str.lower()
    # Normalize a small punctuation typo in the source labels ("ham." -> "ham").
    data["label"] = data["label"].replace({"ham.": "ham"})
    data["text"] = data["text"].astype("string")

    print(f"Input file: {INPUT_FILE}")
    print(f"Number of rows: {len(data):,}")
    print(f"Rows with missing text: {int(data['text'].isna().sum()):,}")
    exact_duplicates = int(data.loc[data["text"].notna(), "text"].duplicated().sum())
    trimmed_duplicates = int(data.loc[data["text"].notna(), "text"].str.strip().duplicated().sum())
    print(f"Exact duplicate non-missing text rows (after the first occurrence): {exact_duplicates:,}")
    print(f"Duplicate non-missing text rows after trimming whitespace: {trimmed_duplicates:,}")
    print("Label counts:")
    print(data["label"].value_counts(dropna=False).to_string())
    valid_labels = data["label"].isin(["spam", "ham"])
    if not valid_labels.all():
        print("Warning: unexpected labels found:")
        print(data.loc[~valid_labels, "label"].value_counts(dropna=False).to_string())
    valid_label_rows = data.loc[valid_labels]
    spam_share = (valid_label_rows["label"].eq("spam").mean() * 100) if len(valid_label_rows) else 0.0
    print(f"Spam share before cleaning (among valid labels): {spam_share:.2f}%")

    heading("STEP 2 — REMOVE MISSING TEXT AND DUPLICATE MESSAGES")
    before = len(data)
    cleaned = data.dropna(subset=["text", "label"]).copy()
    cleaned["text"] = cleaned["text"].str.strip()
    cleaned = cleaned.loc[cleaned["text"].ne("")]
    cleaned = cleaned.loc[cleaned["label"].isin(["spam", "ham"])]
    cleaned = cleaned.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    print(f"Rows before cleaning: {before:,}")
    print(f"Rows after cleaning: {len(cleaned):,}")
    print(f"Rows removed: {before - len(cleaned):,}")
    print("Cleaned label counts:")
    print(cleaned["label"].value_counts().to_string())
    print(f"Spam share after cleaning: {cleaned['label'].eq('spam').mean() * 100:.2f}%")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved cleaned dataset to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
