# Assignment 5: Word Embeddings

**Author:** Ali Omar Abdi     
**Subject:** Natural Language Processing (NLP)  

## Part A: Research Questions

### 1. Word Embeddings vs TF-IDF

A **word embedding** is a numerical representation of a word using a dense vector. It allows machine learning models to process text and learn relationships between words based on their surrounding contexts.

TF-IDF represents words using numerical values based on how important a word is in a document compared to the entire dataset. It focuses on word frequency rather than directly learning semantic relationships.

**Main difference:** TF-IDF focuses on word importance, while word embeddings learn relationships between words from their contexts.

| Feature | Word Embeddings | TF-IDF |
|---|---|---|
| Representation | Dense vectors | Sparse vectors |
| Values | Mostly nonzero | Mostly zero |
| Purpose | Learn word relationships | Measure word importance |
| Dimensions | Usually fixed and smaller | Depends on vocabulary size |
| Examples | Word2Vec, GloVe | TF-IDF |

**Example of a coordinate:**

A word embedding might represent `king` as:

```python
[0.25, -0.41, 0.72, 0.18, -0.36]
```

Each coordinate is a learned numerical feature. Its individual meaning is not usually directly interpretable.

In TF-IDF, each coordinate represents the importance of a particular word in a document. For example, the coordinate for `Python` is zero if the document does not contain that word.

### 2. Word2Vec: CBOW and Skip-gram

**Word2Vec** is a technique that learns word representations by examining surrounding words in a text corpus.

It has two main training approaches:

- **CBOW (Continuous Bag of Words):** Predicts a target word using its surrounding context words.
- **Skip-gram:** Predicts surrounding context words using a target word.

**Example:**

Consider the sentence:

```text
Ali sends money to his family.
```

Using a context window of one word on each side, the target word is `sends`.

**CBOW:**

```text
Input: Ali, money
Target: sends
```

CBOW uses the surrounding words to predict the missing target word.

**Skip-gram:**

```text
Input: sends
Targets: Ali, money
```

Skip-gram uses the target word to predict its surrounding words.

| Feature | CBOW | Skip-gram |
|---|---|---|
| Input | Context words | Target word |
| Prediction | Target word | Context words |
| Training | Generally faster | Generally slower |
| Strength | Often works well with frequent words | Can work well with rare words |

CBOW is generally faster to train, while Skip-gram can perform better with less frequent words, depending on the training data and settings.

### 3. Cosine Similarity

**Cosine similarity** measures how similar two vectors are by calculating the cosine of the angle between them.

Its formula is:

$$
\text{Cosine Similarity}(A,B)
=
\frac{A \cdot B}{\|A\|\times\|B\|}
$$

Where:

- `A` and `B` are two vectors.
- `A · B` is their dot product.
- `||A||` and `||B||` are their vector lengths.

**Example:**

Suppose we have two vectors:

```python
A = [1, 2]
B = [2, 1]
```

First, calculate the dot product:

$$
A \cdot B = (1 \times 2) + (2 \times 1) = 4
$$

Calculate the vector lengths:

$$
\|A\| = \sqrt{1^2+2^2} = \sqrt{5}
$$

$$
\|B\| = \sqrt{2^2+1^2} = \sqrt{5}
$$

Calculate cosine similarity:

\[
\text{Cosine Similarity} = \frac{4}{\sqrt{5}\times\sqrt{5}}
\]

$$
= \frac{4}{5} = 0.8
$$

The cosine similarity is **0.8**, meaning the vectors point in relatively similar directions.

**Understanding cosine similarity values:**

- `1` means the vectors point in the same direction.
- `0` means the vectors are perpendicular.
- `-1` means the vectors point in opposite directions.

Cosine similarity is useful for finding words with similar vector representations.

For example, `doctor` and `nurse` may become nearest neighbors because they frequently appear in similar contexts, such as hospitals and patient care. However, similar contexts do not always mean that words have identical meanings.

### 4. Word2Vec Parameters

Word2Vec has several parameters that control how word vectors are learned.

- `vector_size`: Determines the number of dimensions in each word vector.
- `window`: Determines how many surrounding words are considered as context.
- `min_count`: Ignores words that appear fewer times than the specified minimum.
- `epochs`: Determines how many times the model trains on the dataset.
- `workers`: Controls the number of worker threads.
- `sg`: Selects the training algorithm: `0` for CBOW and `1` for Skip-gram.

**Example:**

```python
Word2Vec(
    sentences=train_tokens,
    vector_size=50,
    window=3,
    min_count=2,
    sg=0,
    epochs=20,
    workers=1,
    seed=7
)
```

**Important factors affecting word embeddings:**

- **Corpus size:** A larger text collection provides more examples for learning word relationships.
- **Word frequency:** Frequent words usually have more training examples, while rare words may have less reliable vectors or be excluded.
- **Language:** Different languages have different vocabulary, grammar, and word forms. Low-resource languages such as Somali may require larger and more representative text collections to learn useful word vectors.

### 5. Averaging Word Vectors

To represent a sentence or SMS message, we can calculate the average of its known word vectors.

The process involves:

1. Tokenizing the message.
2. Retrieving the vector for each known word.
3. Calculating the mean of the available vectors.
4. Returning a zero vector if no words are found in the vocabulary.

**Example:**

Suppose three words have these vectors:

```python
V1 = [2, 0, 4]
V2 = [0, 2, 2]
V3 = [1, 1, 3]
```

The average vector is:

$$
V_{\text{message}} = \frac{V1+V2+V3}{3}
$$

```python
[1, 1, 3]
```

This produces one fixed-size vector for each message, regardless of its length.

**Limitations of averaging:**

- It does not preserve word order.
- Every known word receives equal weight.
- Important words can be diluted by other words.
- It does not automatically capture the different meanings of a word in different sentences.

For example, `good, not bad` and `bad, not good` contain the same words in different orders. Their averaged vectors will be identical if the same word vectors are used.

If a message contains no known words, an all-zero vector can be returned:

```python
np.zeros(50)
```

### 6. Avoiding Data Leakage

**Data leakage** happens when information from the testing data influences the training process.

To avoid data leakage, the Word2Vec model should be trained using only the training text.

The test data must not be used to learn the vocabulary or word representations. This ensures that evaluation measures how well the model performs on unseen data.

TF-IDF must also be fitted only on the training data, then used to transform the test data.

**Example:**

```python
# Fit Word2Vec using training tokens only.
word2vec = Word2Vec(train_tokens)

# Fit TF-IDF using training messages only.
tfidf_train = tfidf.fit_transform(train_text)

# Transform test messages using the fitted vectorizer.
tfidf_test = tfidf.transform(test_text)
```

**Comparing text representations:**

We can compare two representations using the same classifier.

| Model | Text Representation | Classifier |
|---|---|---|
| Model 1 | Mean CBOW vectors | Random Forest |
| Model 2 | Mean CBOW vectors | Logistic Regression |
| Model 3 | TF-IDF | Logistic Regression |

Models 2 and 3 provide a direct comparison because they use the same Logistic Regression classifier and settings.

We can evaluate them using:

- Accuracy
- Spam precision
- Spam recall
- Spam F1-score
- False alarms

Using the same training and testing messages helps us understand how changing the text representation affects classification performance.

### 7. Case Study: SMS Spam Classification Using Word2Vec

Ballı and Karasoy (2019) studied the use of Word2Vec for SMS spam classification in their research paper, *Development of content-based SMS classification application by using Word2Vec-based feature extraction*.

**Dataset:**

The researchers used the SMS Spam Collection dataset, which contains 5,574 English messages.

| Category | Messages |
|---|---:|
| Ham | 4,827 |
| Spam | 747 |
| Total | 5,574 |

**Embedding method:**

The researchers used Word2Vec with the Gensim library to learn word representations.

Their approach included:

1. Cleaning and preprocessing SMS messages.
2. Training Word2Vec to learn word representations.
3. Extracting features from the messages.
4. Combining word embedding information with structural message features.
5. Training machine learning classifiers.

**Baseline and results:**

The researchers compared their approach with an earlier SVM-based SMS classification study by Almeida et al. (2011).

| Approach | Classifier | Accuracy |
|---|---|---:|
| Earlier approach | SVM | 97.50% |
| Word2Vec-based approach | Multilayer Perceptron | 99.64% |
| Word2Vec with structural features | Random Forest | 99.64% |

The Word2Vec and structural features approach reported the following confusion matrix:

| Actual / Predicted | Spam | Ham |
|---|---:|---:|
| Spam | 226 | 6 |
| Ham | 0 | 1,440 |

This means the model correctly identified 226 spam messages, missed 6 spam messages, and incorrectly classified no legitimate messages as spam in that test set.

**Limitation:**

The comparison has some limitations. The proposed approach included additional structural features, such as message length and URL presence. Therefore, the results cannot be attributed to Word2Vec alone.

The experiment also used one SMS dataset, so its performance may differ on other datasets, languages, and types of spam messages.

**Conclusion:**

This research demonstrates that Word2Vec can be useful for SMS spam classification when combined with suitable machine learning classifiers and additional features.

In our practical assignment, we use CBOW to create mean message vectors and compare them with TF-IDF using Logistic Regression. This allows us to investigate how different text representations affect spam classification performance.

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient estimation of word representations in vector space*. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1301.3781

2. Ballı, S., & Karasoy, O. (2019). Development of content-based SMS classification application by using Word2Vec-based feature extraction. *IET Software, 13*(4), 295–304. https://doi.org/10.1049/iet-sen.2018.5046

3. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering*. https://doi.org/10.1145/2034691.2034742

4. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. https://nlp.stanford.edu/IR-book/