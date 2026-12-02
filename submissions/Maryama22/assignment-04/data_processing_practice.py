import html
from pathlib import Path
import re

import pandas as pd


def load_raw_sms_data(csv_path: Path) -> pd.DataFrame:
    """Load the SMS dataset from disk, handling comma, tab, or semicolon delimiters."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset file not found at '{csv_path}'. "
            "Place your SMS dataset there before running data_processing_practice.py."
        )

    df = pd.read_csv(csv_path, sep=None, engine="python")
    if len(df.columns) == 1 and ("\t" in str(df.columns[0]) or ";" in str(df.columns[0])):
        sep = "\t" if "\t" in str(df.columns[0]) else ";"
        df = pd.read_csv(csv_path, sep=sep)

    return df


def resolve_schema_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map label and text columns to standardized names 'label' and 'text'."""
    if len(df.columns) < 2:
        raise ValueError(f"Expected at least 2 columns (label and text), found {list(df.columns)}")

    label_aliases = ["label", "v1", "category", "class", "target", "spam"]
    text_aliases = ["text", "message", "v2", "sms", "body", "content"]

    lower_to_actual = {str(col).strip().lower(): col for col in df.columns}

    chosen_label = next(
        (lower_to_actual[a] for a in label_aliases if a in lower_to_actual),
        df.columns[0],
    )
    chosen_text = next(
        (
            lower_to_actual[a]
            for a in text_aliases
            if a in lower_to_actual and lower_to_actual[a] != chosen_label
        ),
        next(col for col in df.columns if col != chosen_label),
    )

    extra_cols = [c for c in df.columns if c not in {chosen_label, chosen_text}]
    renamed_df = df.rename(columns={chosen_label: "label", chosen_text: "text"}).copy()

    if extra_cols:
        print(f"Note: Extra columns detected and ignored during cleaning: {extra_cols}")

    return renamed_df


def clean_label_values(label_series: pd.Series) -> pd.Series:
    """Normalize label strings by stripping whitespace, lowercasing, and removing trailing dots."""
    return (
        label_series.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\.+$", "", regex=True)
        .str.strip()
    )


def clean_text_values(text_series: pd.Series) -> pd.Series:
    """Decode HTML entities and normalize excessive whitespace into single spaces."""
    return (
        text_series.astype(str)
        .apply(html.unescape)
        .apply(lambda s: re.sub(r"\s+", " ", s).strip())
    )


def run_exploration_task(df: pd.DataFrame) -> None:
    """Task 1: Explore dataset shape, missing text, duplicate text, label distribution, and spam share."""
    print("========================================================================")
    print("TASK 1: EXPLORE RAW SMS DATASET")
    print("========================================================================")

    total_rows = len(df)
    total_cols = len(df.columns)

    is_null_text = df["text"].isna()
    is_blank_text = (~is_null_text) & (df["text"].astype(str).str.strip() == "")
    is_missing_any = is_null_text | is_blank_text

    null_count = int(is_null_text.sum())
    blank_count = int(is_blank_text.sum())
    missing_total = int(is_missing_any.sum())

    non_missing_df = df[~is_missing_any].copy()
    exact_dup_count = int(non_missing_df.duplicated(subset=["text"]).sum())

    normalized_non_missing = clean_text_values(non_missing_df["text"])
    normalized_dup_count = int(normalized_non_missing.duplicated().sum())

    norm_labels = clean_label_values(df["label"])
    label_counts = norm_labels.value_counts(dropna=False)

    spam_count = int((norm_labels == "spam").sum())
    ham_count = int((norm_labels == "ham").sum())
    spam_share_pct = (spam_count / total_rows * 100.0) if total_rows > 0 else 0.0
    ham_share_pct = (ham_count / total_rows * 100.0) if total_rows > 0 else 0.0

    word_lengths = non_missing_df["text"].astype(str).str.split().str.len()
    char_lengths = non_missing_df["text"].astype(str).str.len()

    print(f"Total rows:                      {total_rows}")
    print(f"Total columns:                   {total_cols} -> {list(df.columns)}")
    print(f"Missing text rows (NaN):         {null_count}")
    print(f"Blank/whitespace text rows:      {blank_count}")
    print(f"Total missing/blank text rows:   {missing_total}")
    print(f"Duplicate text rows (raw):       {exact_dup_count}")
    print(f"Duplicate text rows (norm text): {normalized_dup_count}")
    print("\nLabel distribution (normalized):")
    for lbl, cnt in label_counts.items():
        pct = (cnt / total_rows * 100.0) if total_rows > 0 else 0.0
        print(f"  - {lbl!s:<12}: {cnt:5d} ({pct:6.2f}%)")

    print(f"\nSpam share: {spam_count}/{total_rows} ({spam_share_pct:.2f}%)")
    print(f"Ham share:  {ham_count}/{total_rows} ({ham_share_pct:.2f}%)")

    if len(word_lengths) > 0:
        print("\nText length summary (non-missing raw messages):")
        print(
            f"  - Word count : min={int(word_lengths.min())}, median={float(word_lengths.median()):.1f}, "
            f"mean={float(word_lengths.mean()):.1f}, max={int(word_lengths.max())}"
        )
        print(
            f"  - Char count : min={int(char_lengths.min())}, median={float(char_lengths.median()):.1f}, "
            f"mean={float(char_lengths.mean()):.1f}, max={int(char_lengths.max())}"
        )


def run_cleaning_and_save_task(df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Task 2A: Clean missing text, normalize fields, remove duplicates, and save cleaned CSV."""
    print("\n========================================================================")
    print("TASK 2A: CLEAN MISSING TEXT, REMOVE DUPLICATES, AND SAVE CLEANED CSV")
    print("========================================================================")

    start_rows = len(df)

    step1_df = df.dropna(subset=["text"]).copy()
    step1_df["text"] = clean_text_values(step1_df["text"])
    step1_df = step1_df[step1_df["text"] != ""].copy()
    step1_df["label"] = clean_label_values(step1_df["label"])

    rows_after_missing = len(step1_df)
    removed_missing = start_rows - rows_after_missing

    dedup_df = step1_df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    rows_after_dedup = len(dedup_df)
    removed_duplicates = rows_after_missing - rows_after_dedup

    valid_mask = dedup_df["label"].isin(["ham", "spam"])
    dropped_invalid_labels = int((~valid_mask).sum())
    cleaned_df = dedup_df.loc[valid_mask, ["label", "text"]].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)

    final_rows = len(cleaned_df)
    final_spam = int((cleaned_df["label"] == "spam").sum())
    final_ham = int((cleaned_df["label"] == "ham").sum())
    final_spam_share = (final_spam / final_rows * 100.0) if final_rows > 0 else 0.0

    print(f"Initial rows:                    {start_rows}")
    print(f"Removed missing/blank rows:      {removed_missing}")
    print(f"Removed duplicate text rows:     {removed_duplicates}")
    print(f"Removed non-ham/spam rows:       {dropped_invalid_labels}")
    print(f"Final cleaned rows:              {final_rows}")
    print(f"Final label counts:              ham={final_ham}, spam={final_spam}")
    print(f"Final spam share:                {final_spam}/{final_rows} ({final_spam_share:.2f}%)")
    print(f"Saved cleaned dataset to:        {output_path}")

    return cleaned_df


def main() -> None:
    raw_input_path = Path("dataset/sms_spam.csv")
    cleaned_output_path = Path("dataset/clean_sms_spam_practice.csv")

    raw_df = load_raw_sms_data(raw_input_path)
    std_df = resolve_schema_columns(raw_df)

    run_exploration_task(std_df)
    run_cleaning_and_save_task(std_df, cleaned_output_path)


if __name__ == "__main__":
    main()