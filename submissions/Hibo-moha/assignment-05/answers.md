# Assignment 5: Word Embeddings

## Part A: Research Questions

### 1. Word Embeddings vs TF-IDF

TF-IDF represents words using numerical values based on how important a word is in a document compared to the entire dataset. It focuses on word frequency and does not understand the meaning or context of words.

Word embeddings represent words as dense numerical vectors. Words with similar meanings usually have similar vector representations.

**Main difference:** TF-IDF focuses on word importance, while word embeddings capture semantic relationships between words.

### 2. Word2Vec: CBOW and Skip-gram

Word2Vec is a technique that learns word representations from text.

- **CBOW (Continuous Bag of Words):** Predicts a target word using its surrounding context words.
- **Skip-gram:** Predicts surrounding context words using a target word.

CBOW is generally faster to train, while Skip-gram can perform better with rare words.

### 3. Cosine Similarity

Cosine similarity measures how similar two vectors are by calculating the cosine of the angle between them.

Its values range from -1 to 1:

- 1 means the vectors point in the same direction.
- 0 means the vectors are unrelated in direction.
- -1 means the vectors point in opposite directions.

It is useful for finding words with similar meanings in an embedding space.

### 4. Word2Vec Parameters

- `vector_size`: Determines the number of dimensions in each word vector.
- `window`: Determines how many surrounding words are considered as context.
- `min_count`: Ignores words that appear fewer times than the specified minimum.
- `epochs`: Determines how many times the model trains on the dataset.
- `workers`: Controls the number of worker threads.
- `sg`: Selects the training algorithm: 0 for CBOW and 1 for Skip-gram.

### 5. Averaging Word Vectors

To represent a sentence, we can calculate the average of its word vectors.

The process involves:
1. Tokenizing the sentence.
2. Retrieving the vector for each word in the vocabulary.
3. Calculating the mean of the available vectors.

This produces one fixed-size vector for each sentence, regardless of its length.

### 6. Avoiding Data Leakage

To avoid data leakage, the Word2Vec model should be trained using only the training data.

The test data must not be used to train the vocabulary or learn word representations. This ensures that evaluation measures how well the model performs on unseen data.

TF-IDF must also be fitted only on the training data, then used to transform the test data.

### 7. Case Study: SMS Spam Classification

Word embeddings can be used to represent SMS messages as numerical vectors for spam classification.

In this assignment, we use Word2Vec with CBOW and Skip-gram to learn word representations. We then average CBOW word vectors to create sentence representations and train machine learning classifiers.

We compare the results with a TF-IDF-based Logistic Regression model to understand how different text representation techniques affect classification performance.