# Assignment 5 – Word Embeddings

**Name:** Bille Abdul Ali  
**Course:** NLP for Machine Learning Bootcamp

---

# Part A – Research

## 1. What is a Word Embedding?

A word embedding is a numerical representation of a word in a dense vector. It allows machine learning models to work with text and learn relationships between words.

Word2Vec is an example of a word embedding technique.

**Dense Word Embeddings vs. Sparse TF-IDF**

| Feature | Dense Word Embeddings | Sparse TF-IDF |
|---|---|---|
| Representation | Dense vectors | Sparse vectors |
| Values | Mostly non-zero | Mostly zero |
| Meaning | Can capture semantic relationships | Measures word importance |
| Dimensions | Usually fixed and small | Depends on vocabulary size |
| Example | Word2Vec | TF-IDF |

Dense embeddings can represent relationships between words, while TF-IDF measures how important words are in documents.

## 2. CBOW and Skip-gram

Word2Vec has two main training methods: CBOW and Skip-gram.

**CBOW (Continuous Bag of Words)** predicts a target word using its surrounding context words.

**Skip-gram** predicts surrounding context words using a target word.

Example sentence:

"I love learning Python."

- CBOW uses surrounding words to predict a missing word.
- Skip-gram uses a word such as "learning" to predict nearby words such as "love" and "Python".

The main difference is the direction of prediction.

## 3. Cosine Similarity

Cosine similarity measures how similar two vectors are by calculating the cosine of the angle between them.

The formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Example:

Let A = [1, 2] and B = [2, 4].

- Dot product = (1 × 2) + (2 × 4) = 10
- Length of A = √5
- Length of B = √20

Therefore:

\[
\frac{10}{\sqrt{5}\times\sqrt{20}}=1
\]

The cosine similarity is 1, meaning the vectors point in the same direction.

Nearest neighbors are words with the highest cosine similarity to a selected word. For example, words related to "doctor" may include "hospital" and "nurse".

## 4. Important Word2Vec Parameters

- **vector_size:** Determines the number of dimensions in each word vector.
- **window:** Determines how many words around a target word are considered as context.
- **min_count:** Ignores words that appear fewer times than the specified minimum.
- **epochs:** Determines how many times the model processes the training data.

Corpus size, word frequency, and language also affect the quality of word embeddings. A larger and more representative corpus can help the model learn better word relationships. Rare words may have less reliable representations.

## 5. Averaging Word Vectors

A document or message vector can be created by averaging the vectors of all known words in that message.

Example:

Word 1 = [1, 2]

Word 2 = [3, 4]

Mean vector:

\[
\frac{[1,2]+[3,4]}{2}=[2,3]
\]

Averaging is simple, but it loses word-order information and some contextual meaning.

If a message contains no known words, a zero vector can be returned.

## 6. Avoiding Data Leakage

Word2Vec and TF-IDF should be fitted using training text only.

If test data is used during fitting, information from the test set can influence the representation. This causes data leakage and makes evaluation less reliable.

For a fair comparison, the same train/test split and classifier settings should be used when comparing different text representations.

## 7. Case Study: Word Embeddings for Text Classification

The paper *Task-oriented Word Embedding for Text Classification* by Liu et al. (2018) investigates how word representations can improve text classification.

The study evaluates text classification using datasets such as 20 Newsgroups and IMDB. It compares different word representation methods, including Word2Vec, GloVe, TF-IDF, and task-oriented embeddings.

The study demonstrates that task-specific word representations can improve classification performance on some datasets.

One limitation is that results depend on the dataset and training method. Improvements from task-oriented embeddings cannot necessarily be attributed to word embeddings alone because the method also uses task-specific information.

### References

1. Mikolov, T., et al. (2013). *Efficient Estimation of Word Representations in Vector Space*. https://arxiv.org/abs/1301.3781
2. Liu, et al. (2018). *Task-oriented Word Embedding for Text Classification*. Proceedings of COLING 2018.
3. Jurafsky, D., & Martin, J. *Speech and Language Processing*, Chapter 6.

---

# Part B – Practical

## Task 1 – Explore and Split

The cleaned SMS spam dataset contained 5,140 messages.

### Label Counts

| Label | Messages |
|---|---:|
| Ham | 4,498 |
| Spam | 642 |
| Total | 5,140 |

I used a stratified train/test split with:

- Test size: 20%
- Random state: 7
- Stratification: Yes

### Split Results

| Dataset | Total | Ham | Spam |
|---|---:|---:|---:|
| Training | 4,112 | 3,598 | 514 |
| Testing | 1,028 | 900 | 128 |

The training spam share was 12.50%, while the testing spam share was 12.45%.

Stratification maintained a similar class distribution in both datasets.

## Task 2 – Tokenize

I used NLTK's `word_tokenize()` to split a message into tokens. I then converted tokens to lowercase and removed punctuation.

**Original message:**

`K:)all the best:)congrats...`

**Tokens after preprocessing:**

`['k', 'all', 'the', 'best', 'congrats']`

Lowercase conversion made the text consistent, while punctuation removal removed symbols such as `:)` and `...`.

## Task 3 – Train CBOW and Skip-gram

I trained two Word2Vec models using only the training messages.

Both models used the following parameters:

| Parameter | Value |
|---|---:|
| vector_size | 50 |
| window | 3 |
| min_count | 2 |
| epochs | 20 |
| workers | 1 |
| seed | 7 |

The only difference was the training method:

- CBOW: `sg=0`
- Skip-gram: `sg=1`

### Results

| Model | Vocabulary Size |
|---|---:|
| CBOW | 3,179 |
| Skip-gram | 3,179 |

Selected word: `call`

The first five vector coordinates were:

**CBOW:**

`[0.12472797, 0.81633437, 1.6236417, 1.3528279, -1.6618276]`

**Skip-gram:**

`[-0.3787763, 0.43592215, 1.2786839, 0.28632236, -1.0985606]`

The models produced different vector values because they learned word relationships using different prediction objectives.

## Task 4 – Explore Word Similarity

I explored the nearest neighbors of the word `call` and calculated cosine similarities.

### CBOW Nearest Neighbors

| Word | Similarity |
|---|---:|
| arrive | 0.8735 |
| 09066612661 | 0.8330 |
| award | 0.8312 |
| landline | 0.8303 |
| text | 0.8231 |

### Skip-gram Nearest Neighbors

| Word | Similarity |
|---|---:|
| delivery | 0.6924 |
| 08712300220 | 0.6838 |
| arrive | 0.6775 |
| landline | 0.6775 |
| ring | 0.6769 |

### Cosine Similarity Results

| Word Pair | CBOW | Skip-gram |
|---|---:|---:|
| call – free | 0.6964 | 0.3797 |
| call – now | 0.6927 | 0.4329 |

### Manual Cosine Calculation

For the CBOW vectors of `call` and `free`:

- Dot product: 31.976084
- Length of first vector: 6.691898
- Length of second vector: 6.861794

Manual cosine similarity:

`0.69636714`

Word2Vec cosine similarity:

`0.6963672`

The two results were almost identical, confirming that the manual calculation was correct.

Nearest neighbors are not always synonyms because Word2Vec learns relationships based on word contexts in the training data.

## Task 5 – Create Mean Word Vectors

I converted each SMS message into a 50-dimensional vector by averaging the vectors of its known words.

If a message had no known words, the function returned a zero vector.

### Results

| Item | Shape / Count |
|---|---:|
| Training vectors | (4112, 50) |
| Testing vectors | (1028, 50) |
| Test messages with no known tokens | 5 |

Each message was represented by 50 numerical values. Five test messages had no known tokens and therefore received zero vectors.

## Task 6 – Train Classification Models

I trained three classification models.

1. Random Forest with Mean CBOW vectors.
2. Logistic Regression with Mean CBOW vectors.
3. Logistic Regression with TF-IDF.

All models used `class_weight="balanced"` and `random_state=7`.

The Random Forest used 200 trees, while Logistic Regression used `max_iter=1000`.

TF-IDF used:

- `stop_words="english"`
- `ngram_range=(1, 2)`

### TF-IDF Feature Shapes

| Dataset | Shape |
|---|---|
| Training | (4112, 30945) |
| Testing | (1028, 30945) |

TF-IDF created 30,945 features from the training messages. It was fitted on training data and then used to transform testing data to avoid data leakage.

All three models completed training successfully.

## Task 7 – Evaluate Models

I evaluated the three models using accuracy, spam precision, spam recall, spam F1-score, and false alarms.

### Model Comparison

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 | False Alarms |
|---|