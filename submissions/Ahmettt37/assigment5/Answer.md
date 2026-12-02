# Part A – Research: Word Embeddings and Text Classification

## 1. What Is a Word Embedding?

A **word embedding** is a numerical representation of a word as a dense vector (a list of numbers). It is used in Natural Language Processing (NLP) to help computers process words and learn relationships between them.

Word embeddings are learned from text data. Words that appear in similar contexts can develop similar vector representations. For example, the words *king* and *queen* may have vectors that are closer to each other than the vectors for *king* and *banana*.

### Dense Word Embeddings vs. Sparse TF-IDF Vectors

A dense word embedding and a sparse TF-IDF vector both represent text using numbers, but they represent different information.

| Feature | Dense Word Embedding | Sparse TF-IDF Vector |
|---|---|---|
| Representation | Dense vector | Sparse vector |
| Values | Most coordinates are non-zero | Most coordinates are zero |
| Dimensions | Usually a fixed, relatively small number | Usually one dimension per vocabulary feature |
| Main information | Learned relationships between words | Importance of terms in documents |
| Meaning of coordinates | Learned numerical features | Term weights associated with vocabulary features |
| Example | Word2Vec | TfidfVectorizer |

**Example of a dense embedding:**

A word might be represented by a small illustrative vector:

`king = [0.25, -0.41, 0.73, 0.18]`

Each coordinate is a learned numerical feature. For example, `0.25` is the value of the first learned dimension. It does not necessarily represent a specific human-readable concept such as gender or royalty.

**Example of a sparse TF-IDF document vector:**

Suppose the vocabulary is:

`["free", "hello", "meeting", "prize"]`

The document is:

`"free prize"`

An illustrative TF-IDF vector could be:

`[0.8, 0, 0, 0.7]`

Here:
- The first coordinate represents the TF-IDF weight of `free`.
- The second represents `hello`.
- The third represents `meeting`.
- The fourth represents `prize`.

The zero values indicate that the corresponding terms are absent from the document.

**Conclusion:** Dense embeddings can represent learned relationships between words, while TF-IDF focuses on how important individual terms are in a document.

## 2. How Word2Vec Learns from Surrounding Words

**Word2Vec** is a method for learning dense word vectors by using the surrounding words in a sentence. It learns patterns from the contexts in which words appear.

Mikolov et al. (2013) introduced two main Word2Vec architectures:

1. Continuous Bag of Words (CBOW).
2. Skip-gram.

Both architectures learn from surrounding words, but their prediction directions are different.

### A. Continuous Bag of Words (CBOW)

CBOW uses surrounding words as input and tries to predict the missing or central word.

Example sentence:

`The cat chased the small mouse.`

Assume the target word is `chased` and the context window is two words on each side.

**Input context:**

`["The", "cat", "the", "small"]`

**Prediction target:**

`"chased"`

The model learns to predict the central word from its surrounding context.

### B. Skip-gram

Skip-gram works in the opposite direction. It uses the central word as input and predicts surrounding words.

Using the same sentence:

`The cat chased the small mouse.`

**Input word:**

`"chased"`

**Prediction targets:**

`["The", "cat", "the", "small"]`

The model learns which words are likely to appear near the input word.

### CBOW vs. Skip-gram

| Feature | CBOW | Skip-gram |
|---|---|---|
| Input | Surrounding words | Central word |
| Prediction | Central word | Surrounding words |
| Learning direction | Context → Target | Target → Context |
| Main idea | Predict a word from its context | Predict context from a word |

Both models update their internal numerical representations during training. After training, their learned word vectors can be used in other NLP tasks, including text classification.

## 3. Cosine Similarity

**Cosine similarity** is a mathematical measurement used to determine how similar the directions of two vectors are.

It is commonly used in NLP to compare word embeddings and document vectors.

The formula is:

\[
\operatorname{cosine}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- \(A\) and \(B\) are two vectors.
- \(A\cdot B\) is their dot product.
- \(\|A\|\) is the length (magnitude) of vector A.
- \(\|B\|\) is the length (magnitude) of vector B.

### Worked Example

Suppose we have two short vectors:

\[
A=[1,2]
\]

\[
B=[2,1]
\]

**Step 1: Calculate the dot product.**

\[
A\cdot B=(1\times2)+(2\times1)
\]

\[
=2+2=4
\]

**Step 2: Calculate the length of each vector.**

\[
\|A\|=\sqrt{1^2+2^2}=\sqrt{5}
\]

\[
\|B\|=\sqrt{2^2+1^2}=\sqrt{5}
\]

**Step 3: Calculate cosine similarity.**

\[
\frac{4}{\sqrt{5}\times\sqrt{5}}
=
\frac{4}{5}=0.8
\]

Therefore, the cosine similarity is **0.8**.

This indicates that the two vectors point in relatively similar directions.

### How Can Words with Different Meanings Become Nearest Neighbors?

Word2Vec learns from the contexts in which words appear. It does not directly learn dictionary definitions.

For example, the words `good` and `bad` have opposite meanings, but both may appear in sentences such as:

- The movie was good.
- The movie was bad.

Because they can occur in similar contexts, their vectors may become close to each other.

This demonstrates an important limitation: words that have different or opposite meanings can sometimes become nearest neighbors because they share similar surrounding words.

## 4. Word2Vec Parameters and Factors Affecting Word Vectors

Word2Vec has several parameters that control how it learns word representations.

### A. vector_size

`vector_size` controls the number of numerical coordinates in each word vector.

Example:

```python
model = Word2Vec(
    sentences=train_tokens,
    vector_size=50
)
```

This creates a vector containing 50 numerical values for each word in the learned vocabulary.

A larger vector size provides more dimensions for representing relationships, but it can also require more training data and computational resources.

### B. window

`window` controls how many surrounding words are considered when learning word relationships.

Example:

```python
window=3
```

This means that the model considers nearby words within a context window of up to three positions on either side of the target word.

A smaller window emphasizes closer relationships, while a larger window can capture broader contextual relationships.

### C. min_count

`min_count` determines the minimum number of times a word must appear in the training corpus to be included in the vocabulary.

Example:

```python
min_count=2
```

A word must appear at least twice to be included.

This helps remove extremely rare words, which may not have enough examples for reliable learning.

### D. epochs

`epochs` controls how many times the training algorithm processes the training sentences.

Example:

```python
epochs=20
```

The model processes the training data 20 times.

More epochs can improve learning, but too many may increase training time and cause overfitting to the training corpus.

### Factors That Affect Word Vector Quality

**1. Corpus size**

A larger corpus usually provides more examples of words and their contexts. This gives Word2Vec more information to learn from.

A very small corpus may not contain enough examples to learn useful relationships.

**2. Word frequency**

Frequently occurring words usually have more training examples. Rare words may have unreliable representations because the model has seen them only a few times.

The `min_count` parameter helps control this problem.

**3. Language**

Different languages have different grammatical structures, spelling systems, and word forms.

For example, languages with many word endings may represent the same basic word in several different forms. If preprocessing does not handle these forms properly, the vocabulary can become unnecessarily large.

The quality and quantity of available training text also affect the usefulness of word vectors for a particular language.

## 5. Averaging Word Vectors into a Message Vector

A message can contain several words, but a classifier often needs one fixed-size numerical vector to represent the entire message.

One simple method is to calculate the average of the known word vectors.

The formula is:

\[
V_{\text{message}}=
\frac{V_1+V_2+\cdots+V_n}{n}
\]

Where:
- \(V_1,V_2,\ldots,V_n\) are the word vectors.
- \(n\) is the number of known words.

### Example

Suppose we have this message:

`"I love Python"`

For illustration, assume the word vectors are:

\[
V_{\text{I}}=[1,2]
\]

\[
V_{\text{love}}=[2,4]
\]

\[
V_{\text{Python}}=[3,6]
\]

The average message vector is:

\[
V_{\text{message}}=
\frac{[1,2]+[2,4]+[3,6]}{3}
\]

\[
=\left[\frac{6}{3},\frac{12}{3}\right]
\]

\[
=[2,4]
\]

Therefore, the entire message is represented by the vector `[2, 4]`.

### What Information Does Averaging Lose?

Consider two messages:

- `"I love Python"`
- `"Python love I"`

They contain exactly the same words but in different orders.

Because averaging uses the same word vectors, both messages produce the same mean vector, assuming all three words are known.

This means averaging loses word order and sentence structure.

For example, it cannot properly distinguish between sentences whose meanings depend on word order, even if they contain the same words.

### What If a Message Has No Known Words?

Sometimes a message contains only words that are not included in the Word2Vec vocabulary.

One possible solution is to return a zero vector with the same dimension as the trained word vectors.

For example, if `vector_size=50`, the message receives a vector containing 50 zeros.

Another approach is to use a separately trained unknown-word representation or another fallback method.

A zero vector is simple to implement, but it contains no meaningful word information. Therefore, a classifier may struggle to classify that message correctly.

## 6. Training Word2Vec and TF-IDF on Training Data

Machine learning datasets are usually divided into training and testing subsets.

The training data is used to learn the model, while the testing data is used to evaluate how well it performs on previously unseen examples.

Word2Vec and TF-IDF should be fitted using training text only.

### Why Should We Avoid Fitting on Test Data?

If we fit a representation using both training and testing text, information from the test set becomes involved in the learning process.

This is known as **data leakage**.

For example, TF-IDF learns:
- The vocabulary.
- The document frequency of each term.
- The inverse document frequency (IDF) weights.

If it learns these values from the test documents as well, the test data has influenced the feature representation.

This can produce an overly optimistic evaluation.

The scikit-learn documentation recommends splitting the data first, fitting transformations on training data, and applying the learned transformations to test data using `transform()`.

### Correct TF-IDF Procedure

```python
tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

X_test_tfidf = tfidf_vectorizer.transform(X_test)
```

Here:
- `fit_transform()` learns the vocabulary and IDF weights from training messages.
- `transform()` applies the same learned representation to testing messages.

Word2Vec should follow the same principle: train its vocabulary and word vectors using training tokens only, then use those fitted vectors to represent testing messages.

### How to Compare Representations Fairly

To measure the effect of changing the text representation, we should keep the classifier and the other experimental conditions fixed.

For example:

| Experiment | Text Representation | Classifier |
|---|---|---|
| Experiment 1 | Mean CBOW vectors | Logistic Regression |
| Experiment 2 | TF-IDF vectors | Logistic Regression |

A fair comparison should use:

1. The same cleaned dataset.
2. The same stratified train/test split.
3. The same training and testing messages.
4. The same classifier type and classifier settings.
5. The same evaluation metrics.

We can then compare accuracy, precision, recall, and F1 score.

If the results differ, the representation is a major experimental difference, rather than a change in classifier type.

This is the approach used in the practical part of this project when comparing Logistic Regression with CBOW vectors and Logistic Regression with TF-IDF vectors.

## 7. Case Study: Word Embeddings for Arabic Sentiment Classification

A relevant published case study is:

**Sabbeh, S. F., and Fasihuddin, H. A. (2023), "A Comparative Analysis of Word Embedding and Deep Learning for Arabic Sentiment Classification."**

The research investigates how different word embedding techniques affect Arabic sentiment classification.

### Dataset

The researchers used five Arabic sentiment datasets:

| Dataset | Description |
|---|---|
| HARD | Approximately 106,000 Arabic hotel reviews |
| Khooli | Approximately 100,000 Arabic reviews from different services |
| AJGT | 1,800 Jordanian Arabic tweets |
| ArSAS | Approximately 20,000 Arabic tweets |
| ASTD | Approximately 10,000 Arabic tweets |

The datasets cover different domains and Arabic language varieties, including Modern Standard Arabic and dialectal Arabic.

### Embedding Methods

The study compared several text representation techniques:

- Word2Vec
- GloVe
- FastText
- AraBERT
- Other baseline and pretrained embedding configurations

The Word2Vec approach used in the research included AraVec, a pretrained Arabic Twitter embedding based on CBOW with 300 dimensions.

The study also trained custom embedding models using the datasets.

### Classifiers and Baseline

The researchers used two deep learning classification architectures:

1. Bidirectional Long Short-Term Memory (BiLSTM).
2. Convolutional Neural Network (CNN).

The baseline used an embedding layer initialized with random values and learned during network training. The researchers compared this with models using trained word embeddings.

### Results

For the HARD hotel-review dataset, the reported accuracy results were:

| Representation | BiLSTM Accuracy | CNN Accuracy |
|---|---:|---:|
| Baseline embedding | 92.82% | 91.29% |
| Word2Vec embedding | 93.47% | 92.40% |

Word2Vec improved accuracy by:

- 0.65 percentage points with BiLSTM.
- 1.11 percentage points with CNN.

These results suggest that Word2Vec learned useful word representations for the Arabic hotel-review classification task.

However, the study also showed that embedding performance varied across datasets. No single representation performed best in every situation.

### One Limitation of the Comparison

One limitation is that the results depend on the dataset, language variety, and classification architecture.

For example, HARD contains a large collection of hotel reviews, while AJGT contains only 1,800 tweets. The vocabulary, writing style, and amount of training data are different.

Therefore, the improvement observed on HARD cannot automatically be expected on every Arabic dataset or on English SMS spam classification.

The comparison also uses deep learning architectures, so its numerical results should not be directly compared with the Logistic Regression results from this project.

### What I Learned from This Case Study

The case study demonstrates that word embeddings can improve text classification by providing learned numerical representations of words.

However, the quality of the results depends on the training data, the language, and the classification model. It is important to test different representations rather than assuming that Word2Vec will always outperform TF-IDF.

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781. https://arxiv.org/abs/1301.3781

2. Rong, X. (2014). *Word2Vec Parameter Learning Explained*. arXiv:1411.2738. https://arxiv.org/abs/1411.2738

3. Scikit-learn Developers. *Common pitfalls and recommended practices: Data leakage*. Scikit-learn Documentation. https://scikit-learn.org/stable/common_pitfalls.html

4. Scikit-learn Developers. *TfidfVectorizer Documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

5. Sabbeh, S. F., & Fasihuddin, H. A. (2023). A Comparative Analysis of Word Embedding and Deep Learning for Arabic Sentiment Classification. *Electronics, 12*(6), 1425. https://doi.org/10.3390/electronics12061425










# SMS Spam Classification Using Word Embeddings

## Introduction

The goal of this project is to build and evaluate machine learning models that classify SMS messages as either spam or ham (normal messages).

This project explores Word2Vec embeddings, including CBOW and Skip-gram, and compares their performance with TF-IDF features.

## Task 1 – Explore and Split the Dataset

The cleaned SMS dataset contains **5,140 messages**.

Label distribution:

| Label | Number of Messages |
|---|---:|
| Ham | 4,498 |
| Spam | 642 |
| Total | 5,140 |

The dataset was split using:

- `test_size=0.2`
- `random_state=7`
- `stratify=y`

| Dataset | Messages |
|---|---:|
| Training | 4,112 |
| Testing | 1,028 |

Spam distribution:

| Dataset | Ham | Spam |
|---|---:|---:|
| Full dataset | 87.51% | 12.49% |
| Training | 87.50% | 12.50% |
| Testing | 87.55% | 12.45% |

**Explanation:**

Stratification preserves approximately the same class proportions in the training and testing datasets. This is important because the dataset contains more ham messages than spam messages.

## Task 2 – Tokenization and Preprocessing

NLTK's `word_tokenize()` was used to tokenize SMS messages.

The preprocessing function:
- Converts text to lowercase.
- Splits text into individual tokens.
- Removes tokens that do not contain an English letter or digit.

Example:

**Before preprocessing:**

`K:)all the best:)congrats...`

**After preprocessing:**

`['k', 'all', 'the', 'best', 'congrats']`

Lowercasing makes words consistent, while the filtering rule removes punctuation-only tokens and emoticon symbols.

## Task 3 – Train CBOW and Skip-gram

Both Word2Vec models were trained using the same training tokens.

Configuration:

| Parameter | Value |
|---|---:|
| vector_size | 50 |
| window | 3 |
| min_count | 2 |
| epochs | 20 |
| workers | 1 |
| seed | 7 |

The `sg` parameter was changed:
- `sg=0` for CBOW.
- `sg=1` for Skip-gram.

Results:

| Model | Vocabulary Size |
|---|---:|
| CBOW | 3,324 |
| Skip-gram | 3,324 |

The selected word was `i`.

The first five coordinates were different between the two models because CBOW and Skip-gram use different training objectives.

## Task 4 – Inspect the Embeddings

The selected word was `i`.

**CBOW nearest neighbors:**

| Word | Similarity |
|---|---:|
| mins | 0.9435 |
| tone | 0.9333 |
| identifier | 0.9306 |
| mobileupd8 | 0.9257 |
| 87021 | 0.9238 |

**Skip-gram nearest neighbors:**

| Word | Similarity |
|---|---:|
| unlimited | 0.7159 |
| mins | 0.7159 |
| tariffs | 0.7077 |
| bluetooth | 0.7046 |
| camcorder | 0.6951 |

**Observation:**

The two models produced different nearest neighbors for the same word. This demonstrates that CBOW and Skip-gram can learn different word associations from the same training data.

*Note: The two required word-pair cosine comparisons and the manual cosine calculation should be added after completing those calculations in the script.*

## Task 5 – Build Message Vectors

The CBOW word vectors were averaged to represent each SMS message.

Results:

| Matrix | Shape |
|---|---|
| Training vectors | (4112, 50) |
| Testing vectors | (1028, 50) |

There were **5 test messages** with zero vectors because all their tokens were unknown to the CBOW vocabulary.

Each message is represented by a vector containing 50 numerical values.

## Task 6 – Train Three Classifiers

Three classifiers were trained using the same training and testing split.

**Model 1: Random Forest + CBOW**
- 200 trees
- `class_weight="balanced"`
- `random_state=7`

**Model 2: Logistic Regression + CBOW**
- `max_iter=1000`
- `class_weight="balanced"`
- `random_state=7`

**Model 3: Logistic Regression + TF-IDF**
- `stop_words="english"`
- `ngram_range=(1, 2)`
- `max_iter=1000`
- `class_weight="balanced"`
- `random_state=7`

All three models were trained successfully.

## Task 7 – Evaluate and Compare

The models were evaluated using accuracy, spam precision, spam recall, spam F1 score, and confusion matrices.

Results:

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| Random Forest + CBOW | 96.60% | 85.50% | 87.50% | 86.49% |
| Logistic Regression + CBOW | 94.16% | 70.24% | 92.19% | 79.73% |
| Logistic Regression + TF-IDF | 97.67% | 90.00% | 91.41% | 90.70% |

**Confusion Matrix – Logistic Regression + CBOW**

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 850 | 50 |
| Actual Spam | 10 | 118 |

**Confusion Matrix – Logistic Regression + TF-IDF**

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 887 | 13 |
| Actual Spam | 11 | 117 |

**Comparison:**

When Logistic Regression was used with CBOW vectors, its accuracy was 94.16% and its spam F1 score was 79.73%.

When the representation was changed to TF-IDF, accuracy increased to 97.67% and spam F1 increased to 90.70%.

This shows that TF-IDF performed better than averaged CBOW vectors for this SMS classification dataset.

## Task 8 – Analyze Mistakes

The Random Forest + CBOW model was inspected to identify:

- **Missed spam:** Actual spam messages predicted as ham.
- **False alarms:** Actual ham messages predicted as spam.

The model's confusion matrix showed:
- 16 missed spam messages.
- 19 false alarms.

**Missed spam examples:**

[Add up to five actual missed spam messages from Task 8 output.]

**False alarm examples:**

[Add up to five actual false alarm messages from Task 8 output.]

**Observation:**

[Describe the patterns you noticed in the actual examples. If there are too few examples to identify a pattern, explain that.]

## Task 9 – Inspect the Effect of Averaging

Two messages were created using the same words in different orders:

- `i love python`
- `python love i`

Their mean CBOW vectors were compared using `np.allclose()`.

**Actual result:**

[Add the True or False output from your script.]

**Explanation:**

Averaging combines word vectors without considering their positions or order. Therefore, messages containing the same words can produce approximately equal mean vectors even when their word order is different.

This means that averaged word embeddings preserve information about the words used but lose word order and sentence structure.

## Task 10 – Predict New Messages

Five new SMS messages were created, including at least two spam messages and two ham messages.

Model 1 (Random Forest + CBOW) was used to predict their labels.

**Actual predictions:**

[Add the five messages and their actual model predictions from Task 10 output.]

**Most surprising prediction:**

[Explain which prediction surprised you most and why.]

## Conclusion

This project demonstrated how Word2Vec and TF-IDF can represent SMS messages for machine learning classification.

Three classifiers were trained and compared. Logistic Regression with TF-IDF achieved the best overall performance, with:

- Accuracy: **97.67%**
- Spam Precision: **90.00%**
- Spam Recall: **91.41%**
- Spam F1 Score: **90.70%**

The results suggest that TF-IDF was more effective than averaged CBOW vectors for this particular SMS spam classification task.

The project also demonstrated that averaging word embeddings loses word order information, which can limit the information available to a classifier.