# Assignment 4 – Classical Classification

**Student:** Abdrihman Hussein

## How to run

Run the processing script first, then the classification script:

```text
python data_processing_practice.py > output.txt
python classification_practice.py >> output.txt
```

`data_processing_practice.py` reads `dataset/sms_spam_raw.csv` (or
`dataset/sms_spam.csv` if that file exists), cleans it, and saves
`dataset/clean_sms_spam_practice.csv`. `classification_practice.py` needs
that clean file and stops with a clear message if it is missing.

## Files

| File | Description |
|---|---|
| `data_processing_practice.py` | Explores and cleans the SMS data |
| `classification_practice.py` | Splits the data, trains five pipelines, evaluates them |
| `output.txt` | Full output of both scripts, in order |
| `answers.md` | Part A research answers and Part B practical report |
