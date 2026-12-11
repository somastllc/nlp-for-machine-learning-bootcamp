# Assignment 5: Word Embeddings

This submission introduces Word2Vec, compares CBOW and skip-gram embeddings, averages word vectors into SMS vectors, and evaluates three spam classifiers against a TF-IDF baseline.

## Files

- `answers.md` — research discussion and practical results.
- `word_embeddings_practice.py` — tokenizes with NLTK, learns CBOW and skip-gram embeddings with negative sampling, and evaluates the classifiers.
- `output.txt` — full output from the script.

## Requirements and run

Install the course requirements (`numpy`, `scikit-learn`, and `nltk`). The script uses `word_tokenize(..., preserve_line=True)`, so it does not need a separate Punkt data download. From this folder run:

```bash
python word_embeddings_practice.py > output.txt
```

The experiment uses one 80/20 stratified split (`random_state=7`) for all representations and models. The Word2Vec trainer in the script is a small NumPy implementation of CBOW and skip-gram with negative sampling, set to 50 dimensions, window 3, minimum count 2, and 20 epochs.
