# Assignment 5: Word Embeddings

**Topic:** Word2Vec and SMS Spam Classification

---

## Part A – Research

### 1. Word Embedding

A word embedding is a numerical representation of a word as a dense vector. It allows computers to process words mathematically and learn relationships between words based on their usage in text.

**Dense Word Embedding vs. Sparse TF-IDF Vector**

A sparse TF-IDF vector represents a document using vocabulary-based coordinates. Each coordinate represents the TF-IDF importance of a particular word in the document. Most coordinates are usually zero.

A dense word embedding represents a word using a fixed number of learned numerical values. Each coordinate represents a learned feature of the word.

For example, TF-IDF may represent the importance of the word "free" in a message, while Word2Vec learns a dense numerical representation of the word "free" based on its surrounding words.

### 2. How Word2Vec Learns from Surrounding Words

Word2Vec learns word representations by predicting relationships between words that appear near each other in a sentence. It uses two main architectures: CBOW and Skip-gram.

**CBOW (Continuous Bag of Words)**

CBOW uses surrounding context words as input to predict a target word.

Example:

Sentence: "I love learning machine learning."

Input: "I", "love", "machine" (context words around the target).

Target: "learning".

**Skip-gram**

Skip-gram uses a target word as input to predict its surrounding context words.

Example:

Sentence: "I love learning machine learning."

Input: "learning".

Targets: The surrounding words, such as "I", "love", and "machine", depending on the context window.

The main difference is that CBOW predicts a target word from its context, while Skip-gram predicts context words from a target word.

### 3. Cosine Similarity

Cosine similarity is a mathematical measure used to calculate how similar two vectors are by measuring the angle between them. It is commonly used with word embeddings to identify words with similar usage patterns.

The formula is:

\[
Cosine(A,B)=\frac{A\cdot B}{|A||B|}
\]

**Example:**

Let:

A = [1, 2]

B = [2, 1]

Dot product:

(1 × 2) + (2 × 1) = 4

Vector lengths:

|A| = √5

|B| = √5

Cosine similarity:

4 / (√5 × √5) = 0.8

The result is 0.8, indicating that the vectors point in relatively similar directions.

Words with different meanings can become nearest neighbors because Word2Vec learns from surrounding contexts. For example, "doctor" and "nurse" may appear in similar contexts, so their vectors can become close even though they are not identical in meaning.

### 4. Word2Vec Parameters

Word2Vec has several important parameters that control how word embeddings are trained.

| Parameter | Explanation |
|---|---|
| `vector_size` | Controls the number of dimensions in each word vector. |
| `window` | Determines how many surrounding words are considered when learning word relationships. |
| `min_count` | Sets the minimum frequency required for a word to be included in the vocabulary. |
| `epochs` | Determines how many times the model processes the training corpus. |

**Factors Affecting Word Embedding Quality**

- **Corpus size:** A larger corpus provides more examples and context for learning word relationships.
- **Word frequency:** Frequently occurring words generally provide more training examples than rare words.
- **Language:** Different languages have different vocabulary sizes, grammar rules, and word structures, which can affect embedding quality.

A small corpus or rare words may result in less reliable word vectors because the model has fewer examples to learn from.

### 5. Averaging Word Vectors

Word averaging is a technique used to represent an entire message by calculating the average of its known word vectors.

The formula is:

\[
MessageVector=\frac{v_1+v_2+\cdots+v_n}{n}
\]

For example, if a message contains three word vectors:

- [1, 2]
- [2, 4]
- [3, 6]

The average message vector is:

[2, 4].

**Information Lost Through Averaging**

Averaging does not preserve word order. For example, "I love machine learning" and "Machine learning love I" produce the same average vector if they contain the same known words. This means the classifier cannot distinguish their word order using these vectors alone.

**Handling Unknown Words**

Unknown words that are not included in the Word2Vec vocabulary are ignored. If a message contains no known words, a zero vector is used to represent the message.

### 6. Training Data and Fair Model Comparison

Word2Vec and TF-IDF should be fitted only on the training text to prevent data leakage. Data leakage occurs when information from the test set influences the training process, which can produce misleading evaluation results.

Word2Vec should learn its vocabulary and word vectors from training tokens only. Similarly, TF-IDF should learn its vocabulary and IDF values using training messages only. The fitted representations are then used to transform the test messages.

**Fair Model Comparison**

To compare text representations fairly, the same training and test split should be used for all models.

For example:

- Model 1: Mean CBOW vectors + Random Forest.
- Model 2: Mean CBOW vectors + Logistic Regression.
- Model 3: TF-IDF + Logistic Regression.

Comparing Models 2 and 3 helps measure the effect of changing the text representation while keeping the classifier fixed.

**Stratified Splitting**

Stratification preserves approximately the same class proportions in both training and testing sets. For example, if 90% of the original messages are ham and 10% are spam, stratification maintains approximately this distribution in both splits. This helps make evaluation more representative.

### 7. Case Study: Word Embeddings for Text Classification

A study titled "An Approach to the Use of Word Embeddings in an Opinion Classification Task" investigated the use of Word2Vec for classifying customer reviews.

**Dataset:**

The researchers used Amazon customer reviews from eleven different domains, including Books, Electronics, Camera, Sports, and Music. Each domain contained at least 2,500 positive and 2,500 negative reviews.

**Embedding Method:**

The researchers used the Skip-gram Word2Vec model with 300-dimensional vectors. The embeddings were trained on the Google News English dataset. They averaged the word vectors to create one vector for each review.

**Baseline:**

They compared Word2Vec with Bag of Words using TF-IDF. Both representations were evaluated using Logistic Regression. They also tested a combined model using both representations.

**Results:**

The TF-IDF-based model performed better than Word2Vec when each was used independently. However, combining both representations achieved the best accuracy in 9 out of 11 domains.

**Limitation:**

One limitation was that Word2Vec was trained on Google News rather than Amazon customer reviews. Therefore, some domain-specific words might not have been represented effectively. Also, Word2Vec alone did not outperform the TF-IDF baseline.

**Conclusion:**

The study showed that Word2Vec can provide useful semantic information for text classification, especially when combined with traditional text representations such as TF-IDF.

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. *International Conference on Learning Representations (ICLR).* https://arxiv.org/abs/1301.3781

2. Enríquez, F., Troyano, J. A., & López-Solaz, T. (2016). An approach to the use of word embeddings in an opinion classification task. *Expert Systems with Applications, 66*, 1–6. https://doi.org/10.1016/j.eswa.2016.09.005

3. Gensim. (n.d.). *Word2Vec model documentation.* https://radimrehurek.com/gensim/models/word2vec.html

4. Natural Language Toolkit (NLTK). (n.d.). *NLTK word_tokenize documentation.* https://www.nltk.org/api/nltk.tokenize.word_tokenize.html

5. Scikit-learn. (n.d.). *TfidfVectorizer documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

6. Scikit-learn. (n.d.). *Common pitfalls and recommended practices.* https://scikit-learn.org/stable/common_pitfalls.html

# Part B – Practical

## 1. Explore and Split

The cleaned dataset contained **5,140 SMS messages**, including 4,498 ham messages and 642 spam messages.

The dataset was divided into training and testing sets using a stratified 80/20 split with `random_state=7`.

| Dataset | Total | Ham | Spam |
|---|---:|---:|---:|
| Full Dataset | 5,140 | 4,498 | 642 |
| Training Set | 4,112 | 3,598 | 514 |
| Testing Set | 1,028 | 900 | 128 |

The training spam share was 12.50%, while the testing spam share was 12.45%.

**Explanation:**

Stratification preserves approximately the same class proportions in both training and testing sets. This is important because the dataset contains more ham messages than spam messages. It helps ensure that both sets represent the original class distribution.

## 2. Tokenize

NLTK's `word_tokenize()` was used to tokenize SMS messages.

**Original message:**

`K:)all the best:)congrats...`

**After preprocessing:**

```python
['k', 'all', 'the', 'best', 'congrats']
```

The preprocessing steps included:

- Converting text to lowercase.
- Decoding HTML entities.
- Splitting text into tokens using NLTK.
- Removing punctuation and numbers.
- Keeping alphabetic words only.

**Explanation:**

Lowercasing ensures that words with different capitalization are treated consistently. Punctuation and numbers are removed to simplify the text representation. However, removing numbers and punctuation can also remove useful information from some spam messages.

## 3. Train CBOW and Skip-gram

Two Word2Vec models were trained using the same training tokens.

| Parameter | Value |
|---|---:|
| Vector Size | 50 |
| Window | 3 |
| Min Count | 2 |
| Epochs | 20 |
| Workers | 1 |
| Seed | 7 |

Both models learned a vocabulary of 2,943 words.

The selected word was `free`.

**CBOW – First Five Coordinates:**

```python
[0.1597, -0.5299, 0.3553, 1.4742, 0.3968]
```

**Skip-gram – First Five Coordinates:**

```python
[-0.5211, 0.0409, -0.2559, 0.7695, 0.3724]
```

**Explanation:**

Both models learned vectors for the same vocabulary, but their coordinates are different because CBOW and Skip-gram use different training objectives. CBOW predicts a target word from surrounding context words, while Skip-gram predicts surrounding words from a target word.

## 4. Inspect the Embeddings

The word `free` was selected to inspect the nearest neighbors.

**CBOW – Five Nearest Neighbors:**

| Word | Similarity |
|---|---:|
| tone | 0.9570 |
| nokias | 0.9440 |
| nokia | 0.9430 |
| entry | 0.9429 |
| mins | 0.9400 |

**Skip-gram – Five Nearest Neighbors:**

| Word | Similarity |
|---|---:|
| unlimited | 0.7582 |
| camcorder | 0.7366 |
| calls | 0.7304 |
| bluetooth | 0.7127 |
| deliveredtomorrow | 0.7124 |

### Cosine Similarity Comparison

| Word Pair | CBOW | Skip-gram |
|---|---:|---:|
| free – win | 0.8659 | 0.5461 |
| call – text | 0.7962 | 0.5240 |

### Manual Cosine Similarity Calculation

The cosine similarity between `free` and `win` was calculated manually using their CBOW vectors.

Formula:

\[
\cos(A,B)=\frac{A\cdot B}{\|A\|\|B\|}
\]

Values from the experiment:

- Dot Product = 22.56291
- Length of A = 6.5164356
- Length of B = 3.9989102

Calculation:

\[
\cos(A,B)=
\frac{22.56291}{6.5164356\times3.9989102}
\]

\[
\cos(A,B)\approx0.86585134
\]

The model returned:

```python
0.8658513
```

**Verification:**

```python
np.isclose(manual_cosine, model_cosine)

True
```

**Explanation:**

The manual calculation matches the Word2Vec similarity result. This verifies that cosine similarity measures the angle between two vectors. The association between `free` and `win` is understandable because these words frequently appear in promotional SMS messages. However, nearest neighbors can also reflect repeated context rather than identical meanings.

## 5. Build Message Vectors

The CBOW model was used to average known word vectors and represent each SMS as one 50-dimensional vector.

**Training Matrix Shape:**

```python
(4112, 50)
```

**Testing Matrix Shape:**

```python
(1028, 50)
```

**Test Messages with Zero Vectors:**

```python
5
```

**Explanation:**

Each message was represented by averaging the vectors of its known words. Five testing messages had no words recognized by the CBOW vocabulary, so they received zero vectors. Averaging provides one fixed-size representation for each message, but it loses word order and some contextual information.

## 6. Train Three Models

Three classification models were trained using the same training and testing split.

| Model | Representation | Classifier |
|---|---|---|
| Model 1 | Mean CBOW vectors | Random Forest (200 trees) |
| Model 2 | Mean CBOW vectors | Logistic Regression |
| Model 3 | TF-IDF (unigrams and bigrams) | Logistic Regression |

All classifiers used `class_weight="balanced"` and `random_state=7`.

TF-IDF was fitted only on training messages and then used to transform the testing messages.

**Explanation:**

Using the same split makes the comparison fairer. Models 2 and 3 use the same classifier but different text representations, allowing us to investigate how the representation affects classification performance.

## 7. Evaluate and Compare

### Model Comparison

The following results were obtained from the testing set.

| Metric | CBOW + RF | CBOW + LR | TF-IDF + LR |
|---|---:|---:|---:|
| Accuracy | 0.9737 | 0.9475 | 0.9767 |
| Spam Precision | 0.8915 | 0.7312 | 0.9000 |
| Spam Recall | 0.8984 | 0.9141 | 0.9141 |
| Spam F1 | 0.8949 | 0.8125 | 0.9070 |
| False Alarms | 14 | 43 | 13 |

### Confusion Matrix – Model 2

**CBOW + Logistic Regression**

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 857 | 43 |
| Actual Spam | 11 | 117 |

### Confusion Matrix – Model 3

**TF-IDF + Logistic Regression**

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 887 | 13 |
| Actual Spam | 11 | 117 |

**Explanation:**

When the representation changed from averaged CBOW vectors to TF-IDF while keeping Logistic Regression fixed, accuracy increased from 94.75% to 97.67%. Spam precision increased from 73.12% to 90.00%, while spam recall remained approximately 91.41%.

TF-IDF also reduced false alarms from 43 to 13. This suggests that TF-IDF was more effective at identifying important words and phrases for SMS spam classification in this experiment.

## 8. Analyze Mistakes

The CBOW + Random Forest model produced missed spam messages and false alarms.

### Missed Spam Messages (False Negatives)

Five examples included messages containing:

- Promotional or commercial language.
- Requests to reply to short codes.
- Messages containing special characters and unusual formatting.
- Messages containing links and contact instructions.

**Explanation:**

These messages may have been classified as ham because their vocabulary or sentence patterns were not sufficiently represented by the averaged CBOW vectors. Averaging can also weaken the importance of individual spam-related words.

### False Alarm Messages (False Positives)

Five examples included:

- `Have you heard from this week?`
- A message asking the receiver to select a number.
- `:)`
- `hanks lotsly!`
- `\ER`

**Explanation:**

Some legitimate messages contained unusual words, short expressions, or patterns that the model associated with spam. The examples suggest that a small or noisy message can sometimes be difficult to classify correctly.

## 9. Inspect the Effect of Averaging

Two messages containing the same known words in different orders were tested.

**Message 1:**

```text
free win prize
```

**Message 2:**

```text
prize free win
```

Both messages were converted into mean CBOW vectors.

The experiment returned:

```python
np.allclose(vector1, vector2)

True
```

**Explanation:**

Both messages produced approximately identical vectors because they contained the same words. Averaging does not preserve word order. Therefore, a classifier using mean word vectors cannot distinguish messages based on word order alone.

## 10. Predict New Messages

Five new SMS messages were tested using the trained CBOW + Random Forest model.

| New Message | Predicted Label |
|---|---|
| Congratulations you have won a free prize | SPAM |
| URGENT claim your reward today | SPAM |
| Win a free gift now | SPAM |
| Hello how are you today | HAM |
| I will see you tomorrow | HAM |

**Explanation:**

The model classified the three promotional messages as spam and the two ordinary conversational messages as ham. This shows that the model learned useful patterns from the training dataset. However, these five predictions alone do not establish how well the model performs on all unseen messages.

## Final Model Recommendation: Phone Spam Filter

For a phone spam filter, I would choose **TF-IDF + Logistic Regression (Model 3)**. It achieved the highest accuracy of 97.67%, the highest spam F1-score of 90.70%, and the highest spam precision of 90.00%. It also produced only 13 false alarms and missed 11 spam messages. False alarms are particularly important because legitimate messages may be incorrectly moved into a spam folder, causing users to miss useful communications. Missed spam messages are also important because unwanted messages may reach the inbox. Compared with CBOW + Logistic Regression, TF-IDF reduced false alarms from 43 to 13 while maintaining the same number of missed spam messages. Therefore, TF-IDF + Logistic Regression provides the strongest overall balance for this experiment. Before real-world deployment, it should also be tested on newer SMS messages and monitored for changing spam patterns.
