# Lesson 5 – Word Embeddings Assignment

### 1. Word Embeddings

A word embedding is a numerical representation of a word as a dense vector of learned values. It helps computers understand relationships between words based on their context.

- **Dense representation:** Uses a small number of mostly nonzero values. Example: Word2Vec represents a word using 50 dimensions.
- **Sparse representation:** Uses many dimensions, with most values being zero. Example: TF-IDF represents words using vocabulary columns.

### 2. How Word2Vec Learns from Context

Word2Vec learns word relationships by predicting words using their surrounding context.

- **CBOW:** Predicts a target word using surrounding words. Example: Input: `I`, `enjoy`, `machine`; Target: `learning`.
- **Skip-gram:** Predicts surrounding words using a target word. Example: Input: `learning`; Targets: `I`, `enjoy`, `machine`.

Both methods learn numerical representations based on word usage and context.

### 3. Cosine Similarity

Cosine similarity measures how similar two vectors are by calculating the angle between them.

- **1:** Same direction.
- **0:** Perpendicular directions.
- **-1:** Opposite directions.

Example:

Let A = (1, 2) and B = (2, 4).

Cosine similarity = 10 / (√5 × √20) = **1**.

This means both vectors point in the same direction. Words with different meanings can become nearest neighbors when they frequently appear in similar contexts. For example, `free` and `win` may be close because they commonly appear together in promotional SMS messages.

### 4. Word2Vec Parameters

Word2Vec parameters control how the model learns word vectors.

- **vector_size:** Controls the number of dimensions in each word vector.
- **window:** Determines how many surrounding words are considered as context.
- **min_count:** Sets the minimum frequency required for a word to receive a vector.
- **epochs:** Determines how many times the model trains over the corpus.

**Factors affecting word embeddings:**

- **Corpus size:** Larger datasets provide more learning examples and context.
- **Word frequency:** Frequent words usually have better-trained vectors, while rare words may be excluded.
- **Language:** Different languages have different grammar, vocabulary and word structures, affecting embedding quality.

### 5. Averaging Word Vectors

A message vector is created by calculating the average of all known word vectors in a message.

Example:

- Word 1 = (2, 0)
- Word 2 = (0, 4)
- Average = (1, 2)

**Limitations of averaging:**

Messages such as `I like football` and `football like I` produce the same average vector because they contain the same words. This means averaging loses word order and some contextual information.

If a message contains no known words, an all-zero vector with the same dimensions can be used.

### 6. Training Word2Vec and TF-IDF

Word2Vec and TF-IDF should be fitted using training text only to prevent **data leakage**.

A fair comparison can be designed as follows:

1. Use the same training and testing split.
2. Fit both representations on training data only.
3. Transform training and testing messages.
4. Train the same Logistic Regression classifier on both representations.
5. Compare accuracy, precision, recall and F1-score.

This helps measure the effect of changing text representation while keeping the classifier fixed.

### 7. Case Study: Word Embeddings for Text Classification

A research study titled *Convolutional Neural Networks for Sentence Classification* by Yoon Kim (2014) investigated word embeddings for text classification.

- **Dataset:** Seven text classification datasets, including the Movie Review (MR) dataset for sentiment classification.
- **Embedding method:** Pre-trained Word2Vec embeddings with 300 dimensions, trained on Google News data.
- **Baseline:** CNN-rand, using randomly initialized word vectors.
- **Results:** On the MR dataset, CNN-rand achieved 76.1% accuracy, while CNN-static achieved 81.0% and CNN-non-static achieved 81.5%.

**Conclusion:**

Pre-trained Word2Vec embeddings improved classification performance compared with randomly initialized word vectors.

**Limitation:**

The pre-trained embeddings used a very large external dataset. Therefore, the improvement may partly result from additional training data, and the results may not apply equally to all datasets and languages.

**Reference:**

Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification. *Proceedings of EMNLP 2014.*

https://aclanthology.org/D14-1181/