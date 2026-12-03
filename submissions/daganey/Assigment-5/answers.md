# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Define a Word Embedding. Compare a Dense Word Embedding with a Sparse TF-IDF Document Vector.

A **word embedding** is a numerical representation of a word as a dense vector of real numbers. It allows machine learning models to process words as numerical data and learn relationships between words based on their contexts.

A dense word embedding usually contains a relatively small number of values, such as 50, 100, or 300 dimensions. Words that appear in similar contexts can have similar vector representations.

A **TF-IDF document vector** represents a document using numerical scores based on the importance of words in that document and across the whole collection of documents.

| Feature | Word Embedding | TF-IDF |
|---|---|---|
| Representation | Dense vector | Sparse vector |
| Values | Decimal numbers | Mostly zeros |
| Meaning | Learns contextual relationships | Measures word importance |
| Dimensions | Usually smaller | Depends on vocabulary size |
| Example | [0.2, 0.5, 0.8] | [0, 0.7, 0, 0.3] |

For example, in a word embedding, one coordinate might represent a learned numerical feature related to patterns in word contexts. Its exact meaning is not usually directly interpretable.

In TF-IDF, one coordinate represents the TF-IDF score of a particular vocabulary word in a document.

### 2. Explain How Word2Vec Learns from Surrounding Words.

**Word2Vec** is a machine learning technique that learns word vectors by predicting relationships between words in a sentence. It uses surrounding words to learn useful numerical representations.

Word2Vec has two main architectures:

**A. Continuous Bag of Words (CBOW)**

CBOW predicts a missing or center word using its surrounding context words.

Example sentence:

"The student reads a book every morning."

If the target word is "book":

- Input: "The", "student", "reads", "a", "every", "morning"
- Prediction target: "book"

The model uses surrounding context to predict the center word.

**B. Skip-gram**

Skip-gram does the opposite. It uses one center word to predict surrounding context words.

Using the same sentence:

- Input: "book"
- Prediction targets: "reads", "a", "every", "morning" (depending on the selected context window).

| CBOW | Skip-gram |
|---|---|
| Context words are input | Center word is input |
| Predicts the center word | Predicts surrounding words |
| Often trains faster | Can work well for rare words |

Both architectures learn word representations during training by adjusting their internal numerical weights.

### 3. Define Cosine Similarity. Show a Calculation with Two Short Vectors.

**Cosine similarity** measures how similar the directions of two vectors are. It is commonly used to compare word embeddings.

The formula is:

Cosine Similarity = (A · B) / (||A|| × ||B||)

Where:
- A · B is the dot product.
- ||A|| is the length of vector A.
- ||B|| is the length of vector B.

Example:

Let:

A = [1, 0]

B = [0, 1]

Step 1: Calculate the dot product.

A · B = (1 × 0) + (0 × 1) = 0

Step 2: Calculate the vector lengths.

||A|| = √(1² + 0²) = 1

||B|| = √(0² + 1²) = 1

Step 3: Calculate cosine similarity.

Cosine Similarity = 0 / (1 × 1) = 0

Therefore, the cosine similarity is 0, meaning the vectors are perpendicular.

Cosine similarity generally ranges from -1 to 1:
- 1 means the vectors point in the same direction.
- 0 means they are perpendicular.
- -1 means they point in opposite directions.

Words with different meanings can sometimes become nearest neighbors because they appear in similar contexts. For example, "doctor" and "nurse" may occur in similar healthcare-related sentences. Word2Vec learns contextual associations, not perfect dictionary definitions.

### 4. Explain What vector_size, window, min_count, and epochs Control.

These are important Word2Vec training parameters.

| Parameter | Explanation |
|---|---|
| vector_size | Determines the number of dimensions in each word vector. |
| window | Determines how many surrounding words are considered as context. |
| min_count | Sets the minimum frequency required for a word to be included in the vocabulary. |
| epochs | Determines how many times the model processes the training corpus. |

For example:

```python
Word2Vec(
    sentences,
    vector_size=50,
    window=3,
    min_count=2,
    epochs=20
)
```

This means:
- Each word receives a 50-dimensional vector.
- The model considers a context window of 3 words.
- Words appearing fewer than 2 times are excluded.
- The training data is processed for 20 epochs.

**Factors affecting embedding quality:**

- Corpus size: Larger and more diverse datasets can provide more contextual information.
- Word frequency: Very rare words may not receive reliable representations.
- Language: Languages with limited digital text resources may produce less reliable embeddings. Differences in grammar, spelling, and morphology also affect training.

### 5. Explain How to Average Several Word Vectors into One Message Vector.

Word2Vec creates a vector for each word, but a classification model needs one numerical representation for each SMS message.

One simple method is to calculate the mean of all known word vectors in a message.

Example:

Suppose we have three word vectors:

Word 1 = [1, 2]

Word 2 = [3, 4]

Word 3 = [5, 6]

The mean vector is calculated as:

Mean = [(1 + 3 + 5) / 3, (2 + 4 + 6) / 3]

Mean = [3, 4]

Therefore, the message is represented by:

[3, 4]

**What averaging loses:**

Averaging loses word order and some information about individual word positions.

For example:

- "I love this phone"
- "I do not love this phone"

A simple average may fail to represent the important effect of negation properly.

**Messages with no known words:**

If a message contains no words found in the Word2Vec vocabulary, we can represent it using a zero vector with the same number of dimensions as the word embeddings.

For example, with 50 dimensions, we use a vector containing 50 zeros.

### 6. Explain Why Word2Vec and TF-IDF Should Both Be Fitted on the Training Text.

Word2Vec and TF-IDF should be fitted only on training text to prevent **data leakage**.

Data leakage happens when information from the test dataset is used during model training or preparation.

If the test messages are included when fitting the representations, the model may indirectly gain information about the test data before evaluation.

A fair comparison should follow these steps:

1. Split the dataset into training and testing sets.
2. Fit Word2Vec using only training messages.
3. Fit TF-IDF using only training messages.
4. Transform training and test messages using their respective fitted representations.
5. Train classifiers using training data.
6. Evaluate all classifiers on the same test data.

To measure the effect of changing text representation, we can keep Logistic Regression fixed:

- Mean Word2Vec vectors + Logistic Regression.
- TF-IDF vectors + Logistic Regression.

Both models should use the same train/test split and evaluation metrics.

This makes the comparison more meaningful because the main change is the text representation rather than the classifier.

### 7. Find One Case Study That Uses Word Embeddings for Text Classification.

A relevant research study is:

**"Word2vec convolutional neural networks for classification of news articles and tweets."**

The study investigates the use of Word2Vec embeddings with Convolutional Neural Networks (CNNs) for classifying news articles and tweets.

**Dataset:**

The researchers used news articles and Twitter messages as text data for classification experiments.

**Embedding methods:**

The study compared different word representation approaches, including:
- CBOW Word2Vec.
- Skip-gram Word2Vec.
- Randomly initialized word vectors.

**Baseline:**

Randomly initialized word vectors provided a comparison against the Word2Vec-based representations.

**Results:**

The researchers evaluated classification performance using different embedding approaches. Their work showed that the choice of word representation affected the features learned by the CNN and could change classification outcomes.

**One limitation:**

The study used CNN-based classification, so its results cannot automatically be applied to other classifiers such as Logistic Regression or Random Forest. Also, results from news and Twitter data may not generalize directly to SMS spam classification.

#