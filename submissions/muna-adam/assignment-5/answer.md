Assignment 5 – Word Embeddings

## Part A: Research Questions

### 1. What is a word embedding? How is it different from TF-IDF?

A **word embedding** is a dense numerical representation of a word. Word2Vec learns these numbers from the contexts in which words appear. Words used in similar contexts often have similar vectors.

- **TF-IDF** usually represents a document as a sparse vector. Each coordinate represents a vocabulary word and its importance in that document. Many values are zero.
- **Word2Vec** represents each word as a dense vector of learned values. Most values are non-zero.

For example, a TF-IDF coordinate can show how important the word `good` is in a message. A Word2Vec coordinate is one learned value in the vector representing `good`; by itself, it does not have a simple human-readable meaning.

### 2. How does Word2Vec learn from context? Explain CBOW and Skip-gram.

Word2Vec learns word vectors by using surrounding words as context.

Example sentence: **“She enjoys reading interesting books daily.”**

- **CBOW (Continuous Bag of Words):** Uses surrounding context words to predict a target word. For example, it may use `She`, `reading`, and nearby words to predict `enjoys`.
- **Skip-gram:** Uses a target word to predict surrounding context words. For example, it uses `enjoys` to predict nearby words such as `She` and `reading`.

In short, CBOW predicts the target from context, while Skip-gram predicts context from the target.

### 3. What is cosine similarity? Calculate it and explain why nearest words may have different meanings.

**Cosine similarity** measures how similar the directions of two vectors are. A value close to 1 means the vectors point in a similar direction.

For vectors A = [1, 2] and B = [2, 4]:

\[
\text{cosine similarity} =
\frac{(1 \times 2) + (2 \times 4)}
{\sqrt{1^2+2^2}\times\sqrt{2^2+4^2}}
=
\frac{10}{\sqrt{5}\times\sqrt{20}} = 1
\]

The similarity is **1**, so the vectors point in exactly the same direction.

Words with different meanings can become nearest neighbors because they often appear in similar contexts. For example, in promotional messages, `free` and `win` may occur in similar sentences. Word2Vec learns contextual similarity, not necessarily synonymy.

### 4. Explain the Word2Vec parameters: vector_size, window, min_count, and epochs.

- **vector_size:** The number of values in each word vector. A larger size can represent more patterns but may need more data.
- **window:** How many words before and after a target word are considered context. A small window focuses on nearby relationships; a larger one includes broader context.
- **min_count:** The minimum number of times a word must appear to be included in the vocabulary. Rare words below this limit are ignored.
- **epochs:** How many times the model trains over the training corpus. More epochs may help learning, but too many can overfit or waste time.

The best settings depend on corpus size, word frequency, and language. Small datasets may not provide enough examples for large vectors. Languages with rich word forms may also contain many rare or differently written forms.

### 5. How can word vectors represent a whole message? What are the limitations?

A simple method is to look up the Word2Vec vector for every known word in a message and calculate their average. This produces one fixed-size vector for the message.

For example, the message **“great product today”** can be represented by averaging the vectors for `great`, `product`, and `today`.

Averaging loses word order and can lose important meaning. For example, `good` and `not good` may have similar average vectors even though they mean different things.

If a message contains no words in the Word2Vec vocabulary, the program can return a zero vector and handle that message separately.

### 6. Why must Word2Vec and TF-IDF be fitted only on training text? How can the comparison be fair?

Both TF-IDF and Word2Vec must be fitted using only the training text. If they learn from test messages, information from the test set leaks into training. This can make evaluation results look better than they really are.

For a fair comparison:
1. Split the data into training and test sets first.
2. Fit TF-IDF and train Word2Vec using training text only.
3. Transform both training and test messages using their respective representations.
4. Train the same classifier, with the same settings, for each representation.
5. Evaluate both models on the same untouched test set using the same metrics.

### 7. Give a real case study where word embeddings were used for text classification.

A real case study is **“Development of Content-Based SMS Classification Application by Using Word2Vec-Based Feature Extraction” (2019)**, published in *IET Software*.

- **Goal:** The researchers developed a system to classify SMS messages as spam or ham (legitimate messages).
- **Dataset:** They used the SMS Spam Collection dataset, containing 5,574 English messages: 747 spam messages and 4,827 ham messages.
- **Embedding method:** They used Word2Vec to represent words and created features measuring how close each message was to spam-related and ham-related words.
- **Classifiers:** They compared Random Forest, Multilayer Perceptron (MLP), Support Vector Machine (SVM), Logistic Regression, and Naive Bayes.
- **Results:** Using Word2Vec features alone, MLP achieved 99.64% accuracy. When Word2Vec was combined with message structural features, Random Forest also achieved 99.64% accuracy.
- **Limitation:** The experiment used one English SMS dataset. Its high accuracy does not guarantee the same results on other languages or on messages from different sources.

**Conclusion:** This study demonstrates how Word2Vec can help represent SMS messages for spam classification by capturing relationships between words.

**Source:** https://doi.org/10.1049/iet-sen.2018.5046


## Part B: Practical Report 

### Task 1: Data Splitting

The dataset was divided into 80% training data and 20% testing data using stratified splitting. There were 4,120 training messages and 1,031 testing messages. Both sets contained approximately 87.3% ham messages and 12.7% spam messages.

Stratified splitting maintained a similar class distribution in the training and testing sets. This is important because the dataset contains more ham messages than spam messages.

### Task 2: Tokenization

I used NLTK's `word_tokenize()` to split each SMS message into individual tokens. I converted the text to lowercase and removed tokens that did not contain alphanumeric characters.

For example:

- Before: `I surely dont forgot to come:)`
- After: `['i', 'surely', 'dont', 'forgot', 'to', 'come']`

Tokenization prepares the text for Word2Vec training by converting messages into lists of words.

### Task 3: Training CBOW and Skip-gram

I trained two Word2Vec models using the same training tokens.

The settings were:

- Vector size: 50
- Window: 3
- Minimum word count: 2
- Epochs: 20
- Random seed: 7

Both models learned a vocabulary of 3,360 words.

The first five coordinates of the word `you` were different in the two models. This shows that CBOW and Skip-gram learn different vector representations, even when trained on the same data.

### Task 4: Inspecting the Embeddings

I selected the word `you` and printed its five nearest neighbors from each model.

CBOW returned words such as `some`, `princess`, `trying`, `correction`, and `we`.

Skip-gram returned `grins`, `feet`, `stomps`, `advice`, and `pouts`.

The nearest neighbors of "you" were not all direct synonyms. Word2Vec identifies words based on similar contexts rather than dictionary meanings. For example, "you" and "we" are both pronouns and can appear in similar sentence structures. Some other associations may be less obvious because the model learned them from the limited SMS training dataset.

#### Cosine Similarity Results

| Word pair | CBOW | Skip-gram |
|---|---:|---:|
| you – your | 0.56287575 | 0.48430377 |
| call – now | 0.63514030 | 0.41113287 |

The pair `call` and `now` had a higher similarity in CBOW than in Skip-gram. These words can appear together in SMS messages, for example in messages asking someone to call immediately.

#### Manual Cosine Similarity Calculation

I manually calculated the cosine similarity between `you` and `your` using the CBOW vectors.

Formula:

\[
\text{Cosine Similarity} =
\frac{A \cdot B}{\|A\|\times\|B\|}
\]

Values:

- Dot product = 19.557617
- Vector A length = 6.685292
- Vector B length = 5.197363

Calculation:

\[
\frac{19.557617}{6.685292 \times 5.197363}
= 0.56287575
\]

The CBOW model also returned `0.56287575`.

The results matched (`True`), confirming that the manual calculation was correct.

### Task 5: Building Message Vectors

I converted each SMS message into a 50-dimensional vector by averaging the Word2Vec vectors of its known words.

The resulting shapes were:

- Training vectors: `(4120, 50)`
- Testing vectors: `(1031, 50)`

There were 7 test messages with zero vectors. This means that none of the words in those messages were found in the trained vocabulary.

### Task 6: Training Three Classifiers

I trained three classification models:

1. CBOW mean vectors with Random Forest (200 trees).
2. CBOW mean vectors with Logistic Regression.
3. TF-IDF features with Logistic Regression.

I used balanced class weights to help address the imbalance between ham and spam messages.

### Task 7: Evaluating and Comparing Models

The models were evaluated using accuracy, spam precision, spam recall, spam F1-score, and false alarms.

#### Model Comparison

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 | False Alarms |
|---|---:|---:|---:|---:|---:|
| CBOW + Random Forest | 97.48% | 92.68% | 87.02% | 89.76% | 9 |
| CBOW + Logistic Regression | 94.57% | 73.29% | 90.08% | 80.82% | 43 |
| TF-IDF + Logistic Regression | 97.87% | 92.25% | 90.84% | 91.54% | 10 |

TF-IDF + Logistic Regression achieved the highest accuracy and spam F1-score. It also had the highest spam recall, meaning it identified the largest proportion of actual spam messages.

#### Confusion Matrix – Model 2: CBOW + Logistic Regression

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 857 | 43 |
| Spam | 13 | 118 |

This model correctly classified 857 ham messages and 118 spam messages. However, it incorrectly classified 43 ham messages as spam.

#### Confusion Matrix – Model 3: TF-IDF + Logistic Regression

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 890 | 10 |
| Spam | 12 | 119 |

This model correctly classified 890 ham messages and 119 spam messages. It produced only 10 false alarms and missed 12 spam messages.

#### Interpretation

TF-IDF + Logistic Regression performed better than CBOW + Logistic Regression. Its accuracy increased from 94.57% to 97.87%, and its false alarms decreased from 43 to 10.

This suggests that TF-IDF was more effective than averaged CBOW word vectors for this SMS classification task.

### Task 8: Analyzing Classification Mistakes

I examined up to five missed spam messages and five false alarm messages from the CBOW + Random Forest model.

**Missed spam examples:**

- Promotional messages from GMW Ltd.
- Messages advertising adult content.
- A ringtone advertisement.

These messages were actual spam but were predicted as ham. Some contained unusual wording, abbreviations, or promotional language that the model did not recognize reliably.

**False alarm examples:**

- A message inviting someone to a barbecue.
- A message about tacos and a burrito.
- A personal message saying congratulations.

These were legitimate messages but were predicted as spam. Some words or message patterns may have resembled patterns learned from spam messages.

This shows that the model can make mistakes when legitimate and spam messages contain similar words or patterns.

### Task 9: Inspecting the Effect of Averaging

I compared two messages:

- Message 1: `you call me now`
- Message 2: `now me call you`

Both messages contain exactly the same words, but in a different order.

The mean vectors were almost identical, and `np.allclose()` returned `True`.

This happens because averaging word vectors removes word order information. Therefore, the model cannot easily distinguish between messages that contain the same words in a different order.

### Task 10: Predicting New Messages

I tested the model with five new messages written by me.

| Message | Expected label | Predicted label |
|---|---|---|
| Congratulations! You have won a free prize. Call now | Spam | Spam |
| Claim your cash reward today. Click this link | Spam | Spam |
| Hey, how are you doing today? | Ham | Ham |
| I will meet you tomorrow at the office | Ham | Ham |
| Are you coming home for dinner tonight? | Ham | Ham |

The model correctly classified all five messages. The promotional messages were predicted as spam, while the ordinary conversational messages were predicted as ham.

However, five examples are not enough to prove that the model will classify every new message correctly.

### Choosing a Model for a Phone's Spam Filter

I would choose **TF-IDF + Logistic Regression** for a phone's spam filter. It achieved the highest accuracy (97.87%), the highest spam recall (90.84%), and the highest spam F1-score (91.54%). It identified 119 spam messages and missed 12. It produced 10 false alarms, which is only one more than CBOW + Random Forest. Both types of mistakes matter: missed spam messages can reach the user's inbox, while false alarms can cause important personal messages to be incorrectly marked as spam. In this case, TF-IDF provides a strong balance because it catches more spam while keeping false alarms low. A real phone should ideally place suspected spam in a separate spam folder rather than permanently deleting it, so users can recover legitimate messages if necessary.