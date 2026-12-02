"""Explore, deduplicate, and standardize the SMS spam dataset."""

from collections import Counter
import csv
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "dataset"
INPUT_FILE = DATA_DIR / "sms_spam.csv"
OUTPUT_FILE = DATA_DIR / "clean_sms_spam_practice.csv"


def heading(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def find_column(headers, candidates, fallback_index):
    normalized = {str(name).strip().lower(): name for name in headers}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    if fallback_index < len(headers):
        return headers[fallback_index]
    raise ValueError("Could not identify the required CSV columns.")


def normalize_label(value):
    label = str(value).strip().lower()
    aliases = {
        "ham": "ham", "legitimate": "ham", "not spam": "ham", "0": "ham",
        "spam": "spam", "junk": "spam", "1": "spam",
    }
    if label not in aliases:
        raise ValueError(f"Unrecognized SMS label {value!r}; expected ham/spam or 0/1.")
    return aliases[label]


heading("1. LOAD AND EXPLORE SMS DATA")
if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}. Place sms_spam.csv in the dataset folder."
    )

with INPUT_FILE.open("r", encoding="utf-8-sig", newline="") as source:
    sample = source.read(4096)
    source.seek(0)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(source, dialect=dialect)
    if not reader.fieldnames:
        raise ValueError("CSV needs a header row naming its label and text columns.")
    headers = reader.fieldnames
    label_column = find_column(headers, ["label", "category", "class", "v1", "target"], 0)
    text_column = find_column(headers, ["text", "message", "sms", "content", "v2"], 1)
    raw_rows = list(reader)

missing_text = sum(
    row.get(text_column) is None or not str(row.get(text_column, "")).strip()
    for row in raw_rows
)
duplicate_text_count = 0
seen_text = set()
label_counts = Counter()
valid_rows = []
for row in raw_rows:
    text_value = row.get(text_column)
    if text_value is None or not str(text_value).strip():
        continue
    text = str(text_value).strip()
    text_key = " ".join(text.split()).casefold()
    if text_key in seen_text:
        duplicate_text_count += 1
    else:
        seen_text.add(text_key)
    if row.get(label_column) is not None and str(row[label_column]).strip():
        label_counts[normalize_label(row[label_column])] += 1
    valid_rows.append((normalize_label(row[label_column]), text, text_key))

print("Input file:", INPUT_FILE)
print("Rows:", len(raw_rows))
print("Missing or blank text:", missing_text)
print("Duplicate text messages (case/whitespace normalized):", duplicate_text_count)
print("Label counts before cleaning:", dict(label_counts))
spam_share = label_counts["spam"] / sum(label_counts.values()) if label_counts else 0
print(f"Spam share before cleaning: {spam_share:.4%}")


heading("2. REMOVE MISSING TEXT AND DUPLICATES")
cleaned = []
seen_text.clear()
for label, text, text_key in valid_rows:
    if text_key in seen_text:
        continue
    seen_text.add(text_key)
    cleaned.append({"label": label, "text": text})

DATA_DIR.mkdir(parents=True, exist_ok=True)
with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as target:
    writer = csv.DictWriter(target, fieldnames=["label", "text"])
    writer.writeheader()
    writer.writerows(cleaned)

clean_counts = Counter(row["label"] for row in cleaned)
clean_spam_share = clean_counts["spam"] / len(cleaned) if cleaned else 0
print("Rows after cleaning:", len(cleaned))
print("Removed rows:", len(raw_rows) - len(cleaned))
print("Clean label counts:", dict(clean_counts))
print(f"Clean spam share: {clean_spam_share:.4%}")
print("Saved cleaned CSV:", OUTPUT_FILE)
