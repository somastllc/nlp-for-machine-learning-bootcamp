from pathlib import Path
import pandas as pd


def resolve_raw_dataset() -> Path:
    candidates = [
        Path("dataset/sms_spam_raw.csv"),
        Path("dataset/sms_spam.csv"),
        Path("submissions/Hayatmohamud/Assignment-4/dataset/sms_spam_raw.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    found = list(Path(".").rglob("*spam*.csv"))
    if found:
        return found[0]
    raise FileNotFoundError("Could not find sms_spam_raw.csv or sms_spam.csv.")


def main() -> None:
    input_path = resolve_raw_dataset()
    output_path = Path("dataset/clean_sms_spam_practice.csv")

    print("=== STEP 1: EXPLORE RAW DATASET ===")
    print(f"Loaded raw file: {input_path}")
    df = pd.read_csv(input_path)

    print(f"Total rows: {len(df)}")
    print("Columns:", list(df.columns))

    text_col = "text" if "text" in df.columns else df.columns[1]
    label_col = "label" if "label" in df.columns else df.columns[0]

    missing_text_count = df[text_col].isna().sum() + (df[text_col].astype(str).str.strip() == "").sum()
    non_null_text = df[df[text_col].notna() & (df[text_col].astype(str).str.strip() != "")]
    duplicate_text_count = non_null_text.duplicated(subset=[text_col]).sum()

    label_counts = df[label_col].value_counts(dropna=False)
    spam_count = (df[label_col].astype(str).str.lower().str.strip() == "spam").sum()
    spam_share = spam_count / len(df) if len(df) > 0 else 0.0

    print(f"Missing/empty text rows: {missing_text_count}")
    print(f"Duplicate text rows (among non-missing): {duplicate_text_count}")
    print("Label counts:")
    print(label_counts.to_string())
    print(f"Spam share: {spam_share:.4f} ({spam_share * 100:.2f}%)")

    print("\n=== STEP 2: CLEAN AND SAVE DATASET ===")
    cleaned = df.copy()
    cleaned[text_col] = cleaned[text_col].astype(str)
    cleaned = cleaned[df[text_col].notna() & (cleaned[text_col].str.strip() != "")]
    cleaned = cleaned.drop_duplicates(subset=[text_col], keep="first").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)

    cleaned_spam_count = (cleaned[label_col].astype(str).str.lower().str.strip() == "spam").sum()
    cleaned_spam_share = cleaned_spam_count / len(cleaned) if len(cleaned) > 0 else 0.0

    print(f"Saved cleaned dataset to: {output_path}")
    print(f"Cleaned rows: {len(cleaned)}")
    print("Cleaned label counts:")
    print(cleaned[label_col].value_counts().to_string())
    print(f"Cleaned spam share: {cleaned_spam_share:.4f} ({cleaned_spam_share * 100:.2f}%)")


if __name__ == "__main__":
    main()