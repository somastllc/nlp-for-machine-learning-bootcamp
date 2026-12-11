# Assignment 5 – Word Embeddings

# Part A – Research

## 1. Word Embeddings and Sparse TF-IDF Vectors

Word embeddings are dense numerical representations of words. Each word is represented by a fixed-length vector of real numbers. These vectors are learned from the surrounding words in a text corpus.

The main idea is the **Distributional Hypothesis**: words that appear in similar contexts tend to have similar meanings or representations (Harris, 1954; Firth, 1957).

Examples of word embedding methods include Word2Vec, GloVe, and fastText.

TF-IDF represents documents using numerical values based on the importance of words. Unlike word embeddings, TF-IDF creates sparse document vectors, where most values are zero.

### Comparison

| Property | Word Embeddings | TF-IDF |
|---|---|---|
| Representation | Dense vectors | Sparse vectors |
| Unit | One vector per word | One vector per document |
| Dimensions | Fixed size, e.g. 50 | Depends on vocabulary size |
| Values | Learned numerical values | Calculated term weights |
| Meaning | Captures contextual relationships | Measures word importance |
| Example | 50-dimensional vector for `free` | TF-IDF weight of `free` in a document |

### Example

Suppose the vocabulary is:

```text
[free, win, money, meeting]
```

A TF-IDF document vector might look like:

```text
[0.8, 0.6, 0.0, 0.0]
```

This means the document contains nonzero TF-IDF weights for `free` and `win`, while `money` and `meeting` have zero values.

A Word2Vec representation of `free` might look like:

```text
[0.25, -0.41, 0.72, 0.18, ...]
```

The values are learned by the model and do not represent individual vocabulary words.

The main advantage of word embeddings is their ability to capture relationships between words. However, TF-IDF can preserve specific words that are important for classification. Word embedding dimensions are also less directly interpretable than TF-IDF features (Baroni et al., 2014).

## 2. How Word2Vec Learns: CBOW and Skip-gram

Word2Vec learns word representations by predicting relationships between words in a sentence. It uses surrounding words as training information and does not require manually assigned labels.

Word2Vec has two main architectures:

### A. Continuous Bag of Words (CBOW)

CBOW uses surrounding context words to predict the central word.

### B. Skip-gram

Skip-gram uses the central word to predict its surrounding context words.

### Example

Consider this sentence:

```text
The student drinks hot coffee every morning.
```

Using a context window of 2, the target word is:

```text
coffee
```

The surrounding context is:

```text
drinks, hot, every, morning
```

### CBOW vs Skip-gram

| Method | Input | Prediction Target |
|---|---|---|
| CBOW | drinks, hot, every, morning | coffee |
| Skip-gram | coffee | drinks, hot, every, morning |

### How They Work

- CBOW combines surrounding words and predicts one central word.
- Skip-gram takes one central word and predicts multiple surrounding words.
- CBOW is generally faster to train.
- Skip-gram can provide useful representations for less frequent words.

Word2Vec also uses techniques such as negative sampling to make training more efficient. Negative sampling teaches the model to distinguish real context words from randomly selected words (Mikolov et al., 2013a; Goldberg & Levy, 2014).

## 3. Cosine Similarity

Cosine similarity measures how similar two vectors are by calculating the cosine of the angle between them.

It is commonly used with word embeddings to identify words that have similar vector directions.

### Formula

```text
Cosine Similarity = (A · B) / (||A|| × ||B||)
```

Where:

- A · B = Dot product of two vectors.
- ||A|| = Magnitude of vector A.
- ||B|| = Magnitude of vector B.

### Example Calculation

Let:

```text
A = [3, 1]
B = [2, 2]
```

**Step 1: Calculate the dot product**

```text
A · B = (3 × 2) + (1 × 2)
      = 6 + 2
      = 8
```

**Step 2: Calculate the magnitude of A**

```text
||A|| = √(3² + 1²)
      = √(9 + 1)
      = √10
      = 3.162
```

**Step 3: Calculate the magnitude of B**

```text
||B|| = √(2² + 2²)
      = √(4 + 4)
      = √8
      = 2.828
```

**Step 4: Calculate cosine similarity**

```text
Cosine Similarity = 8 / (3.162 × 2.828)
                  = 8 / 8.944
                  = 0.894
```

**Final Result: 0.894**

This indicates that the two vectors point in similar directions.

### Interpretation

| Cosine Value | Meaning |
|---|---|
| 1 | Same direction |
| 0 | Perpendicular directions |
| -1 | Opposite directions |

### Why Can Different Words Become Nearest Neighbours?

Word embeddings learn from how words are used, not from dictionary definitions.

For example:

```text
The movie was good.
The movie was bad.
```

The words `good` and `bad` have opposite sentiment, but they appear in similar sentence structures.

Therefore, a Word2Vec model may place them close together because they share similar contexts.

This demonstrates that nearest neighbours are not always synonyms. They represent words that have similar usage patterns.

## 4. Important Word2Vec Parameters

Word2Vec has several parameters that control how word vectors are learned.

### Main Parameters

| Parameter | Description | Effect |
|---|---|---|
| `vector_size` | Number of dimensions in each word vector | Higher values provide more capacity but require more data. |
| `window` | Number of neighbouring words considered as context | Smaller windows capture closer relationships; larger windows capture broader context. |
| `min_count` | Minimum number of times a word must appear | Higher values remove rare words from the vocabulary. |
| `epochs` | Number of training passes over the corpus | More epochs provide additional training but increase training time and may cause overfitting. |

### Example Configuration

```python
Word2Vec(
    sentences=sentences,
    vector_size=50,
    window=3,
    min_count=2,
    epochs=20
)
```

This configuration means:

- `vector_size=50`: Each word has 50 numerical dimensions.
- `window=3`: The model considers three neighbouring words on each side.
- `min_count=2`: Words appearing fewer than two times are ignored.
- `epochs=20`: The model processes the training corpus 20 times.

### Factors That Affect Embedding Quality

| Factor | Explanation |
|---|---|
| Corpus Size | Larger datasets provide more examples of word usage and generally produce more reliable vectors. |
| Word Frequency | Frequent words receive more training examples, while rare words may have unreliable representations. |
| Language | Different languages have different grammar, spelling, and morphological structures. |
| Domain | Word relationships depend on the type of text used for training. |

For example, the word `free` may appear near `price` in general English text, but near `ringtone` or `nokia` in promotional SMS messages.

Therefore, embeddings trained on one domain may not perform equally well in another domain.

## 5. Averaging Word Vectors into a Document Vector

Word2Vec creates one vector for each word. However, machine learning classifiers usually require one fixed-length vector for each document or message.

A simple solution is to average all known word vectors in a message.

### Formula

```text
Message Vector = Sum of Known Word Vectors / Number of Known Words
```

### Example

Suppose we have two word vectors:

```text
hello = [1, 2, 3]

world = [3, 4, 5]
```

Calculate their average:

```text
Step 1:
[1, 2, 3] + [3, 4, 5] = [4, 6, 8]

Step 2:
[4, 6, 8] / 2 = [2, 3, 4]
```

**Final Message Vector:**

```text
[2, 3, 4]
```

If each word vector has 50 dimensions, the resulting message vector will also have 50 dimensions, regardless of the message length.

### Limitations of Averaging

| Limitation | Explanation |
|---|---|
| Word Order | Averaging does not preserve the order of words. |
| Grammar | It loses sentence structure and grammatical relationships. |
| Negation | It may fail to distinguish `good` from `not good`. |
| Word Importance | Every known word contributes equally in simple averaging. |
| Unknown Words | Words without learned vectors cannot contribute to the average. |

### Example: Loss of Word Order

Consider these sentences:

```text
The dog bit the man.

The man bit the dog.
```

Both sentences contain the same words. Therefore, averaging their word vectors can produce identical document vectors, even though their meanings are different.

### What Happens When a Message Has No Known Words?

If every word is unknown to the Word2Vec vocabulary, the model cannot calculate an average.

A common solution is to return a zero vector:

```text
[0, 0, 0, 0, ..., 0]
```

This keeps the feature matrix consistent, but the vector contains no useful information about the message.

Other approaches include using fastText subword representations or adding a separate indicator for messages with no known words.

## 6. Training Representations on Training Data Only

In machine learning, datasets are commonly divided into training and testing sets.

- **Training set:** Used to learn patterns and train the model.
- **Testing set:** Used to evaluate performance on unseen data.

Both Word2Vec and TF-IDF learn information from the text used during fitting.

| Representation | What It Learns During Fitting |
|---|---|
| Word2Vec | Vocabulary and word relationships |
| TF-IDF | Vocabulary and inverse document frequency values |

If a representation is fitted using the entire dataset before splitting, information from the test data can influence the learned features.

This problem is called **Data Leakage** (Kaufman et al., 2012).

### Incorrect Workflow

```text
Full Dataset
     |
Fit Word2Vec / TF-IDF
     |
Train-Test Split
     |
Train and Evaluate
```

### Correct Workflow

```text
Full Dataset
     |
Train-Test Split
     |
     |---------------------|
     |                     |
Training Data          Testing Data
     |                     |
Fit Representation        |
     |                     |
Transform Training     Transform Testing
     |                     |
Train Classifier           |
     |                     |
     |------ Evaluate -----|
```

### How to Compare Word2Vec and TF-IDF Fairly

1. Use the same train-test split.
2. Use the same classifier and hyperparameters.
3. Fit each representation using training data only.
4. Transform the test data using the already-fitted representation.
5. Evaluate both models using the same metrics.
6. Keep the test set separate from model tuning.

This makes the comparison more reliable because differences in performance are less likely to result from different data splits or training procedures.

## 7. Case Study: Word Embeddings for Sentence Classification

**Research Paper:**

Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification.*

### Dataset

The research evaluates convolutional neural networks using several sentence-classification datasets.

| Dataset | Task |
|---|---|
| MR | Binary movie-review sentiment classification |
| SST-1 | Five-class sentiment classification |
| SST-2 | Binary sentiment classification |
| Subj | Subjective and objective sentence classification |
| TREC | Six-category question classification |
| CR | Customer-review sentiment classification |

### Embedding Method

The study uses pre-trained 300-dimensional Word2Vec vectors trained on approximately 100 billion words from Google News.

The vectors are used as input representations for a Convolutional Neural Network (CNN).

### Model Configurations

| Model | Description |
|---|---|
| CNN-rand | Word vectors are randomly initialized and learned during training. |
| CNN-static | Pre-trained word vectors are kept fixed. |
| CNN-non-static | Pre-trained vectors are fine-tuned during training. |
| CNN-multichannel | Uses both fixed and trainable copies of word vectors. |

### Results

The paper reports that pre-trained word embeddings improved performance on several datasets.

| Dataset | CNN-rand | CNN-static | CNN-non-static |
|---|---:|---:|---:|
| MR | 76.1% | 81.0% | 81.5% |
| SST-1 | 45.0% | 45.5% | 48.0% |
| SST-2 | 82.7% | 86.8% | 87.2% |
| CR | — | 84.7% | 84.3% |

For example, on the MR dataset, CNN-non-static achieved 81.5% accuracy compared with 76.1% for CNN-rand.

This demonstrates that pre-trained word representations can provide useful information for sentence classification.

### Limitations

Pre-trained embeddings do not guarantee better performance on every dataset. For example, CNN-non-static performed slightly below CNN-static on the CR dataset.

Performance also depends on the quality of the training corpus, the dataset, and the model architecture.

The study demonstrates that word embeddings can improve sentence classification, but their effectiveness depends on how they are used within the complete machine learning system.

## References

1. Baroni, M., Dinu, G., & Kruszewski, G. (2014). Don't count, predict! A systematic comparison of context-counting vs. context-predicting semantic vectors. *Proceedings of ACL*, 238–247. https://doi.org/10.3115/v1/P14-1023

2. Firth, J. R. (1957). A synopsis of linguistic theory 1930–1955. In *Studies in Linguistic Analysis*, 1–32. Blackwell.

3. Goldberg, Y., & Levy, O. (2014). word2vec Explained: Deriving Mikolov et al.'s negative-sampling word-embedding method. https://arxiv.org/abs/1402.3722

4. Harris, Z. S. (1954). Distributional structure. *Word, 10*(2–3), 146–162. https://doi.org/10.1080/00437956.1954.11659520

5. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4). https://doi.org/10.1145/2382577.2382579

6. Kim, Y. (2014). Convolutional neural networks for sentence classification. *Proceedings of EMNLP 2014*, 1746–1751. https://doi.org/10.3115/v1/D14-1181

7. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.

8. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013a). Efficient estimation of word representations in vector space. https://arxiv.org/abs/1301.3781

9. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013b). Distributed representations of words and phrases and their compositionality. *Advances in Neural Information Processing Systems 26*, 3111–3119.

10. Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523. https://doi.org/10.1016/0306-4573(88)90021-0