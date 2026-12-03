# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Define a Word Embedding. Compare Dense Word Embeddings with Sparse TF-IDF Document Vectors.

A **word embedding** is a numerical representation of a word in a continuous vector space. Each word is represented by a list of numbers called a vector. These vectors help machine learning models identify relationships between words based on their usage in language.

Words that appear in similar contexts often have similar vector representations. For example, the words "king" and "queen" may have vectors that are closer together than "king" and "banana".

**Dense Word Embeddings vs. Sparse TF-IDF Vectors**

| Feature        | Dense Word Embeddings           | Sparse TF-IDF Vectors               |
| -------------- | ------------------------------- | ----------------------------------- |
| Representation | Fixed-size numerical vector     | Vocabulary-based vector             |
| Values         | Mostly non-zero                 | Mostly zero                         |
| Meaning        | Learns contextual relationships | Measures word importance            |
| Dimensions     | Usually relatively small        | Can contain thousands of dimensions |
| Example        | Word2Vec                        | TF-IDF                              |

A dense word embedding might represent the word "computer" as:

`[0.25, 0.81, 0.34, 0.12, 0.56]`

Each coordinate is a learned numerical feature. Individual coordinates usually do not have a simple human-readable meaning.

A TF-IDF document vector might look like:

`[0.0, 0.75, 0.0, 0.42, 0.0]`

Each coordinate represents the TF-IDF importance of a particular vocabulary word in a document.

The main difference is that Word2Vec learns dense word representations from surrounding words, while TF-IDF represents documents using the importance of individual terms.

### 2. Explain How Word2Vec Learns from Surrounding Words. Explain CBOW and Skip-gram.

**Word2Vec** is a technique that learns word embeddings by examining the context in which words appear.

There are two main Word2Vec architectures:

**A. Continuous Bag of Words (CBOW)**

CBOW predicts a target word using the surrounding context words.

Example sentence:

`I enjoy learning Python programming`

Suppose the target word is "learning".

- Input: `I`, `enjoy`, `Python`, `programming`
- Prediction target: `learning`

The model uses the surrounding words to predict the missing word.

**B. Skip-gram**

Skip-gram works in the opposite direction. It uses a target word to predict its surrounding context words.

Using the same sentence:

- Input: `learning`
- Prediction targets: `I`, `enjoy`, `Python`, `programming`

| CBOW                                  | Skip-gram                                  |
| ------------------------------------- | ------------------------------------------ |
| Context words predict the target word | Target word predicts context words         |
| Generally faster to train             | Can work well with less frequent words     |
| Combines surrounding context          | Learns from individual context predictions |

Both methods learn numerical word representations by training a neural network to predict words from their contexts.

### 3. Define Cosine Similarity. Show a Calculation.

**Cosine similarity** measures how similar two vectors are by calculating the cosine of the angle between them.

The formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- \(A \cdot B\) is the dot product.
- \(\|A\|\) is the length of vector A.
- \(\|B\|\) is the length of vector B.

**Example calculation**

Let:

\[
A=[1,2], \quad B=[2,1]
\]

Step 1: Calculate the dot product.

\[
A\cdot B=(1\times2)+(2\times1)=4
\]

Step 2: Calculate the vector lengths.

\[
\|A\|=\sqrt{1^2+2^2}=\sqrt{5}
\]

\[
\|B\|=\sqrt{2^2+1^2}=\sqrt{5}
\]

Step 3: Calculate cosine similarity.

\[
\frac{4}{\sqrt{5}\times\sqrt{5}}=\frac45=0.8
\]

Therefore, the cosine similarity is **0.8**.

Words with different meanings can become nearest neighbors because Word2Vec learns from usage patterns rather than dictionary definitions. For example, "doctor" and "hospital" may appear in similar contexts even though they have different meanings.

### 4. Explain the Word2Vec Parameters.

| Parameter     | Explanation                                                        |
| ------------- | ------------------------------------------------------------------ |
| `vector_size` | Controls the number of dimensions in each word vector.             |
| `window`      | Determines how many surrounding words are considered as context.   |
| `min_count`   | Ignores words appearing fewer times than the specified minimum.    |
| `epochs`      | Determines how many times the model processes the training corpus. |

Example configuration:

```python
Word2Vec(
    sentences=tokens,
    vector_size=50,
    window=3,
    min_count=2,
    epochs=20
)
```

Corpus size is important because Word2Vec needs enough examples to learn meaningful relationships between words. A larger and more varied corpus generally provides more opportunities to learn useful vectors.

Word frequency also matters. Rare words may not have enough examples to develop reliable representations. Frequently occurring words usually receive more training opportunities.

Language affects vocabulary, grammar, spelling, and word structure. Different languages may require different preprocessing techniques.

A small SMS dataset may not provide enough information to learn high-quality embeddings for every word. Some words may therefore be missing from the vocabulary or have less useful representations.

### 5. Explain How to Average Word Vectors into One Message Vector.

Word2Vec creates one vector for each word. However, a classification model needs a fixed-size numerical representation for each SMS message.

One approach is to calculate the average of all known word vectors.

The formula is:

\[
\text{Message Vector}=
\frac{1}{n}\sum\_{i=1}^{n}v_i
\]

Where:

- \(n\) is the number of known words.
- \(v_i\) is the vector of each word.

**Example**

Suppose a message contains three known words:

`I love Python`

Assume their simplified vectors are:

\[
I=[1,2]
\]

\[
love=[2,3]
\]

\[
Python=[3,4]
\]

The average is:

\[
\frac{[1,2]+[2,3]+[3,4]}{3}
=[2,3]
\]

Therefore, the entire message is represented by one vector:

`[2, 3]`

**What averaging loses**

Averaging removes word order and much of the sentence structure.

For example:

- `I love Python`
- `Python love I`

Both messages contain the same words. Therefore, their average vectors will be identical.

**Handling messages with no known words**

If a message contains no words in the Word2Vec vocabulary, there are no vectors to average.

A practical solution is to return a zero vector with the same dimensions as the Word2Vec vectors.

### 6. Explain Why Word2Vec and TF-IDF Should Both Be Fitted on Training Text.

Word2Vec and TF-IDF should be fitted only on training data to prevent data leakage.

Data leakage happens when information from the test dataset is used during model training or feature preparation. This can make evaluation results look better than the model's actual performance on unseen data.

The correct process is:

1. Split the dataset into training and testing sets.
2. Fit Word2Vec using training tokens.
3. Fit TF-IDF using training messages.
4. Transform training and testing messages using the fitted representations.
5. Train the classifiers using training data.
6. Evaluate the classifiers using testing data.

To compare representations fairly, use the same training and testing split and keep the classifier fixed.

For example:

- Model 2: Mean CBOW vectors + Logistic Regression.
- Model 3: TF-IDF vectors + Logistic Regression.

Both models should use the same labels, training data, testing data, class weighting, and random state.

Comparing their accuracy, precision, recall, F1-score, and confusion matrices helps determine how the representation affects classification performance.

### 7. Case Study: Word2Vec for SMS Spam Classification.

A relevant research study is:

**Development of Content-Based SMS Classification Application by Using Word2Vec-Based Feature Extraction**

Authors: Serkan Ballı and Onur Karasoy (2019).

**Dataset**

The researchers used the SMS Spam Collection dataset, which contains 5,574 messages:

- 4,827 ham messages.
- 747 spam messages.

**Embedding method**

The researchers used Word2Vec to transform words into numerical vectors.

They developed two additional features by calculating the distances of message words to spam and ham word representations.

They also considered structural message features such as message length, capital letter frequency, and URL presence.

**Classifiers and results**

The study compared several classification algorithms, including Random Forest, Logistic Regression, Support Vector Machine, Multilayer Perceptron, and Naive Bayes.

| Method                         | Classifier            | Accuracy |
| ------------------------------ | --------------------- | -------: |
| Word2Vec features              | Random Forest         |   99.10% |
| Word2Vec features              | Logistic Regression   |   99.58% |
| Word2Vec features              | Multilayer Perceptron |   99.64% |
| Word2Vec + structural features | Random Forest         |   99.64% |

The best reported accuracy was approximately 99.64%, achieved by Random Forest using Word2Vec and additional structural features.

**Limitation**

The comparison does not isolate the effect of Word2Vec alone because some models also use additional structural features.

Furthermore, the researchers used a particular training and testing arrangement. Results from different data splits and preprocessing methods may not be directly comparable.

This study demonstrates that Word2Vec can be useful for SMS spam classification, especially when combined with additional message features.

---

## Part B – Practical

### 1. Explore and Split

The cleaned SMS dataset was loaded from `dataset/clean_sms_spam.csv`.

The dataset was divided into training and testing sets using stratified sampling with:

- `test_size=0.2`
- `random_state=7`
- `stratify=y`

**Results**

| Information              | Result |
| ------------------------ | -----: |
| Total cleaned messages   |  5,140 |
| Total ham messages       |  4,498 |
| Total spam messages      |    642 |
| Training messages        |  3,598 |
| Training ham messages    |  3,149 |
| Training spam messages   |    449 |
| Testing messages         |  1,542 |
| Testing ham messages     |  1,349 |
| Testing spam messages    |    193 |
| Training spam percentage | 12.48% |
| Testing spam percentage  | 12.52% |

**Explanation**

Stratification preserves approximately the same proportion of spam and ham messages in both datasets.

The training and testing sets have similar spam percentages, which makes the evaluation more representative of the original dataset.

### 2. Tokenize

NLTK's `word_tokenize()` function was used to divide each SMS message into individual tokens.

The preprocessing process also converted text to lowercase and removed punctuation.

**Example**

Original message:

```text
Claim your FREE prize now!
```

After lowercasing and splitting:

```python
['claim', 'your', 'free', 'prize', 'now!']
```

After NLTK tokenization and filtering:

```python
['claim', 'your', 'free', 'prize', 'now']
```

**Explanation**

Lowercasing ensures that words such as `FREE` and `free` are treated as the same token.

Punctuation is removed to reduce unnecessary differences between tokens. Numbers are retained because they may contain useful information in spam messages.

Tokenization prepares the text for Word2Vec training and message vector creation.

### 3. Train CBOW and Skip-gram

The Word2Vec model was trained using the training messages.

The script reported the following configuration results:

| Information       | Result |
| ----------------- | -----: |
| Vocabulary size   |  3,030 |
| Vector dimensions |     50 |

**Word vector example**

Selected word: `free`

First five coordinates:

```python
[-1.600, -1.200, -1.797, 0.559, 0.079]
```

The vector contains 50 non-zero values.

**Important:** The current output does not separately show the CBOW and Skip-gram results. Both models' vocabulary sizes and vector coordinates must be printed separately to complete this task.

### 4. Inspect the Embeddings

The trained word embeddings were examined using nearest neighbors and cosine similarity.

**Nearest neighbors**

| Selected Word | Nearest Neighbors                      |
| ------------- | -------------------------------------- |
| free          | tone, 08000407165, rental, nokia, mins |
| good          | morning, as, great, day, night         |

**Cosine Similarity Results**

| Word Pair    | Cosine Similarity |
| ------------ | ----------------: |
| good – great |              0.94 |
| good – free  |              0.04 |
| free – win   |              0.91 |
| home – house |              0.68 |

**Explanation**

The words `good` and `great` have a high similarity score of 0.94, suggesting that they appear in similar contexts.

The words `free` and `win` also have a high similarity score of 0.91. This makes sense in an SMS spam dataset because promotional messages frequently contain both words.

The words `good` and `free` have a low similarity score of 0.04, suggesting that they have different contextual patterns in this corpus.

The word `superb` was not found in the vocabulary when testing the sentence:

`the delivery was superb`

This demonstrates that Word2Vec cannot generate a learned vector for every possible word.

**Manual Cosine Calculation**

The script printed cosine similarities, but the manual calculation using the actual two 50-dimensional word vectors has not yet been included in the output.

This part must be completed by printing both vectors, their dot product, their lengths, and the manually calculated similarity.

### 5. Build Message Vectors

The Word2Vec model was used to convert each SMS message into a single numerical vector by averaging the known word vectors.

**Results**

| Matrix                   | Shape      |
| ------------------------ | ---------- |
| Training message vectors | (3598, 50) |
| Testing message vectors  | (1542, 50) |

First five coordinates of the first training message:

```python
[0.188, -0.437, -0.187, 0.218, 0.012]
```

Number of test messages requiring zero vectors:

**6**

**Explanation**

Each message is represented by 50 numerical coordinates because the Word2Vec model uses `vector_size=50`.

Six test messages contained no known vocabulary words, so they required zero vectors.

Averaging provides a fixed-size representation regardless of the number of words in a message. However, it loses word order and sentence structure.

### 6. Train Three Models

The required assignment comparison uses three classifiers:

1. Mean CBOW vectors + Random Forest with 200 trees.
2. Mean CBOW vectors + Logistic Regression.
3. TF-IDF + Logistic Regression.

The current script output contains the following models:

| Model   | Representation        | Classifier                   |
| ------- | --------------------- | ---------------------------- |
| Model 1 | Word2Vec mean vectors | Random Forest                |
| Model 2 | TF-IDF                | Logistic Regression          |
| Model 3 | TF-IDF                | Naive Bayes                  |
| Model 4 | TF-IDF                | Balanced Logistic Regression |

All reported models were evaluated using the same test messages.

**Important:** The current output does not show the required Mean CBOW + Logistic Regression model. It must be added to complete the assignment's exact three-model comparison.

### 7. Evaluate and Compare

The following results were obtained from the Python script.

**Model Comparison**

| Model                                 | Accuracy | Spam Precision | Spam Recall | Spam F1 | False Alarms |
| ------------------------------------- | -------: | -------------: | ----------: | ------: | -----------: |
| Word2Vec + Random Forest              |    0.970 |          0.930 |       0.824 |   0.874 |           12 |
| TF-IDF + Logistic Regression          |    0.938 |          1.000 |       0.503 |   0.669 |            0 |
| TF-IDF + Naive Bayes                  |    0.946 |          1.000 |       0.565 |   0.722 |            0 |
| TF-IDF + Balanced Logistic Regression |    0.975 |          0.923 |       0.870 |   0.896 |           14 |

**Confusion Matrix – Word2Vec + Random Forest**

```text
                 Predicted
                 Spam    Ham

Actual Spam       159     34
Actual Ham         12   1337
```

**Interpretation**

The Word2Vec + Random Forest model achieved:

- 97.0% accuracy.
- 93.0% spam precision.
- 82.4% spam recall.
- 87.4% spam F1-score.
- 12 false alarms.
- 34 missed spam messages.

The TF-IDF + balanced Logistic Regression model achieved the highest accuracy of 97.5% and the highest spam recall of 87.0% among the reported models.

It also achieved a spam F1-score of 89.6%.

However, it produced 14 false alarms compared with 12 for Word2Vec + Random Forest.

**What changed when using different representations?**

The unbalanced TF-IDF + Logistic Regression model achieved 93.8% accuracy but only 50.3% spam recall.

The balanced Logistic Regression model achieved 97.5% accuracy and 87.0% spam recall.

This shows that class weighting significantly affected the model's ability to identify the minority spam class.

Word2Vec + Random Forest achieved 97.0% accuracy and 82.4% spam recall.

The exact required comparison between CBOW + Logistic Regression and TF-IDF + Logistic Regression still needs to be completed.

### 8. Analyze Mistakes

The Word2Vec + Random Forest model made the following errors:

- Missed spam messages: 34.
- False alarms: 12.

**Missed Spam Messages**

These are actual spam messages incorrectly classified as ham.

The current output reports 34 missed spam messages but does not print their actual message contents.

**False Alarms**

These are legitimate ham messages incorrectly classified as spam.

The current output reports 12 false alarms but does not print their actual message contents.

**Explanation**

Missed spam messages are dangerous because unwanted advertisements, scams, or potentially harmful messages may reach the user.

False alarms are also problematic because legitimate personal messages, banking notifications, or important communications may be blocked.

The actual message examples must be printed by the script before identifying specific patterns in these two groups.

### 9. Inspect the Effect of Averaging

Two messages containing the same known words in different orders should be created.

Example:

```text
Message 1: free win cash
Message 2: cash free win
```

Both messages contain the same words, but their word order is different.

The CBOW model should generate mean vectors for both messages.

**Expected result**

```python
np.allclose(vector_1, vector_2)
```

Expected output:

```text
True
```

**Explanation**

The two average vectors should be equal if both messages contain exactly the same known word vectors and each word has the same frequency.

This demonstrates that mean word embeddings do not preserve word order.

**Note:** This test has not yet been printed in the current script output and should be added.

### 10. Predict New Messages

The current script tested two new SMS messages.

**Results**

| New Message                   | Prediction |
| ----------------------------- | ---------- |
| Are we still meeting tonight? | Ham        |
| WIN a free prize, claim now!  | Spam       |

The first message was correctly classified as ham, while the second was classified as spam.

**Explanation**

The predictions depend on the word vectors learned from the training messages and the patterns learned by the classifier.

The spam message contains words such as `WIN`, `free`, and `prize`, which are commonly associated with promotional messages in the dataset.

The assignment requires five new messages, including at least two spam and two ham messages. Therefore, three additional messages and their predictions should be printed.

---

## Final Model Recommendation

Based on the current experimental results, I would choose TF-IDF + Balanced Logistic Regression for the phone's SMS spam filter.

It achieved the highest accuracy of 97.5%, spam recall of 87.0%, and spam F1-score of 89.6% among the reported models.

The most important consideration is balancing spam detection and protecting legitimate messages.

A high spam recall is important because missed spam messages may expose users to unwanted advertisements, scams, or malicious links. However, false alarms must also be controlled because legitimate personal messages and important notifications should not be blocked.

The balanced Logistic Regression model detected more spam messages than the Word2Vec + Random Forest model, but it also produced two additional false alarms.

Based on these results, TF-IDF + Balanced Logistic Regression is my current choice because it achieved better overall spam detection performance.

This recommendation should be confirmed after completing the required CBOW + Logistic Regression comparison.

---

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). _Efficient Estimation of Word Representations in Vector Space_. https://arxiv.org/abs/1301.3781

2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). _Distributed Representations of Words and Phrases and their Compositionality_. https://arxiv.org/abs/1310.4546

3. Ballı, S., & Karasoy, O. (2019). _Development of content-based SMS classification application by using Word2Vec-based feature extraction_. IET Software, 13(4), 295–304. https://doi.org/10.1049/iet-sen.2018.5046

4. Ramos, J. (2003). _Using TF-IDF to Determine Word Relevance in Document Queries_. Proceedings of the First Instructional Conference on Machine Learning.

5. Pedregosa, F., et al. (2011). _Scikit-learn: Machine Learning in Python_. Journal of Machine Learning Research, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

6. Rehurek, R., & Sojka, P. (2010). _Software Framework for Topic Modelling with Large Corpora_. https://radimrehurek.com/gensim/

7. NLTK Project. _Natural Language Toolkit Documentation_. https://www.nltk.org/

8. Scikit-learn Developers. _TfidfVectorizer Documentation_. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
