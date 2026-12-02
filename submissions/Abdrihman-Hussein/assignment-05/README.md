# Assignment 5 – Word Embeddings

**Student:** Abdrihman Hussein

## How to run

From the repository root, generate the cleaned data first:

```text
python code/sms-data-processing.py
```

Then run the assignment script and save its output:

```text
cd submissions/Abdrihman-Hussein/assignment-05
python word_embeddings_practice.py > output.txt
```

The script finds the repository root from its own location, so it also works when launched from the repository root:

```text
python submissions/Abdrihman-Hussein/assignment-05/word_embeddings_practice.py > submissions/Abdrihman-Hussein/assignment-05/output.txt
```

## Requirements

- `pandas`
- `scikit-learn`
- `nltk` with the `punkt` and `punkt_tab` tokenizer data
- `gensim` (for `Word2Vec`)

```text
python -m pip install pandas scikit-learn nltk gensim
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

## Files

| File | Description |
|---|---|
| `word_embeddings_practice.py` | Trains CBOW and skip-gram, averages word vectors, trains and evaluates the three classifiers, and prints every task result |
| `output.txt` | Full printed output of the script |
| `answers.md` | Part A research answers and Part B practical report |
