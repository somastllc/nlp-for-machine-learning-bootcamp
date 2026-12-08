# Assignment 5 – Word Embeddings

## Part A – Research

### 1. What is a word embedding? How is it different from a TF-IDF vector?

A **word embedding** is a numerical representation of a word. It places each word in a dense vector space, where words used in similar contexts can have vectors pointing in similar directions. The values are learned from a text corpus rather than being simple word counts (Mikolov et al., 2013).

A **TF-IDF vector** represents a document using a sparse set of values. Each position represents a word or phrase in the vocabulary, and its value depends on how often it appears in that document and how rare it is across the collection. Most positions are zero because a document contains only a small part of the full vocabulary.

| Feature | Word embedding | TF-IDF |
|---|---|---|
| Main unit | Usually an individual word | A document or message |
| Representation | Dense, with many non-zero values | Sparse, with many zero values |
| Values | Learned from word contexts | Calculated from term frequency and document frequency |
| Meaning | Can capture contextual relationships between words | Mainly represents the importance of terms in a document |
| Example | The word `doctor` may have a vector close to `nurse` if they occur in similar contexts | A message containing a rare term may receive a higher TF-IDF weight for that term |

For example, a Word2Vec model can learn that `doctor` and `nurse` are related because they appear in similar language contexts. TF-IDF does not directly learn this relationship; it gives each term a weight based on its frequency in the document collection.

### 2. How does Word2Vec learn from context? Explain CBOW and skip-gram.

Word2Vec learns word representations by using nearby words as training information. It repeatedly tries to predict a word from its context, or to predict context words from a target word. The model adjusts its internal weights so that words occurring in related contexts develop useful vector representations (Mikolov et al., 2013).

Consider this original example sentence:

> Maya packed fresh bread before sunrise.

With a small context window:

- **CBOW (Continuous Bag of Words):** The model uses surrounding words such as `packed`, `fresh`, `before`, and `sunrise` to predict the missing target word `bread`.
- **Skip-gram:** The model uses the target word `bread` to predict nearby context words such as `fresh` and `before`.

CBOW combines the surrounding context to predict one target word. Skip-gram starts with one target word and predicts its surrounding words. CBOW is often quicker to train, while skip-gram can be useful for learning representations of less frequent words when enough training data is available.

### 3. What is cosine similarity? Give a calculation and explain misleading nearest neighbours.

**Cosine similarity** measures the angle between two vectors. It is calculated by dividing their dot product by the product of their lengths:

\[
\text{cosine}(A,B)=\frac{A\cdot B}{\|A\|\|B\|}
\]

Use these two example vectors:

\[
A=(1,2,2), \qquad B=(2,1,2)
\]

Their dot product is:

\[
A\cdot B=(1)(2)+(2)(1)+(2)(2)=8
\]

Their lengths are:

\[
\|A\|=\sqrt{1^2+2^2+2^2}=3
\]
\[
\|B\|=\sqrt{2^2+1^2+2^2}=3
\]

Therefore:

\[
\text{cosine}(A,B)=\frac{8}{3\times3}=\frac{8}{9}\approx0.889
\]

The result is close to 1, so the vectors point in similar directions.

However, words with different meanings can become nearest neighbours. Word2Vec learns from usage, not from a dictionary. Two words may appear in similar sentence positions or topics even when their meanings are different. A small or unbalanced corpus can also produce unreliable neighbours. Therefore, similarity should be interpreted as similarity of learned context, not proof that two words mean the same thing.

### 4. Explain `vector_size`, `window`, `min_count`, and `epochs`.

| Parameter | Meaning | Effect of changing it |
|---|---|---|
| `vector_size` | Number of values in each word vector | A larger size can represent more relationships, but needs more data and computing time |
| `window` | Maximum distance around a target word used as context | A small window focuses more on nearby relationships; a larger window includes broader context |
| `min_count` | Minimum number of times a word must appear to be included | A higher value removes rare words and reduces vocabulary size |
| `epochs` | Number of complete passes over the training sentences | More epochs give the model more training, but too many can lead to overfitting or wasted time |

The best settings depend on the corpus. A large corpus can support more dimensions and more detailed relationships. A small corpus may not contain enough examples to learn reliable high-dimensional vectors. Word frequency also matters: rare words have fewer context examples. Language affects tokenization, word forms, spelling variation, and morphology, so settings that work well for one language may not work as well for another.

### 5. How can word vectors represent a complete message? What information is lost?

A simple way to represent a message is to find the vector for each known word and calculate the average of those vectors. The resulting mean vector becomes the message representation.

For example, suppose three words have these illustrative vectors:

\[
driver=(1,2),\quad arrived=(3,1),\quad safely=(2,3)
\]

The message vector is:

\[
\frac{(1,2)+(3,1)+(2,3)}{3}=(2,2)
\]

Averaging is easy and produces a fixed-size vector even when messages have different lengths.

However, averaging loses word order and sentence structure. For example, `the manager contacted the customer` and `the customer contacted the manager` contain the same words, but describe different actions. A simple average can give both messages the same vector. It can also mix different meanings of a word because it uses one vector for that word. If a message contains no words in the model vocabulary, the program can use a zero vector and count that message as having no known words.

### 6. Why must Word2Vec and TF-IDF be fitted on training text only? How can the comparison be fair?

The test set must represent unseen data. If Word2Vec or TF-IDF is fitted using both training and test messages, information from the test set enters the representation before evaluation. This is a form of data leakage and can make the test results look better than performance on genuinely unseen messages.

A fair comparison should:

1. Split the messages into training and test sets once, using stratification.
2. Train Word2Vec using only the training messages.
3. Fit the TF-IDF vectorizer using only the training messages.
4. Transform the test messages using the already fitted representations.
5. Use the same train/test split and the same classifier settings when comparing representations.

For example, comparing CBOW mean vectors plus Logistic Regression with TF-IDF plus Logistic Regression keeps the classifier fixed. This makes it easier to judge whether the difference comes from the text representation rather than from using different classifiers.

### 7. Case study: word embeddings for SMS spam detection

Joseph and Yerima (2022) studied text representation methods for SMS spam detection using the SMS Spam Collection dataset. The dataset contained 5,572 messages: 4,825 ham messages and 747 spam messages. They compared approaches including Bag of Words, n-grams, TF-IDF, Word2Vec, and Doc2Vec, using several machine-learning classifiers. For Word2Vec, they averaged the word embeddings to represent messages and evaluated them with classifiers including Random Forest. Their statistical-feature baseline included TF-IDF with tree-based classifiers (Joseph & Yerima, 2022).

For their Word2Vec approach, they trained word vectors and represented each message by averaging its word vectors. Their reported average Word2Vec with Random Forest result had 96% accuracy, 0.79 spam precision, 0.92 spam recall, and 0.85 spam F1. In the same study, TF-IDF with Extra Trees reached 98% accuracy, 0.88 spam precision, 0.99 spam recall, and 0.93 spam F1.

| Method reported in the study | Classifier | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---:|---:|---:|---:|
| Average Word2Vec | Random Forest | 0.96 | 0.79 | 0.92 | 0.85 |
| TF-IDF | Extra Trees | 0.98 | 0.88 | 0.99 | 0.93 |

In this experiment, TF-IDF with Extra Trees performed better than average Word2Vec with Random Forest on the reported measures. One limitation is that the study used different best-performing classifiers for the two representations. Therefore, the results do not isolate the effect of the representation alone. The conclusion also applies to the dataset and experimental setup used in that study; it does not prove that TF-IDF is always better than Word2Vec.

## Part B – Practical

### Dataset preparation and experiment setup

The supplied raw CSV contained the columns `label` and `text`. In this assignment script, cleaning removes rows with missing labels or messages, standardizes label spelling, trims surrounding whitespace, removes empty messages and labels outside `ham`/`spam`, then removes duplicate label-message pairs. After cleaning, the dataset contained **5,140 messages: 4,498 ham and 642 spam**. This describes the cleaning performed by `word_embeddings_practice.py`; it is not the separate course cleaning script, which also decodes HTML entities, normalizes internal whitespace, and removes duplicate message text. The counts and results below come from the assignment script's cleaned data.

A single stratified split was used with `test_size=0.2` and `random_state=7`. This produced 4,112 training messages and 1,028 test messages. Stratification kept the spam proportion close in both groups, making the evaluation more representative of the full dataset.

### Task 1 – Explore and split the data

| Item | Result |
|---|---:|
| Cleaned messages | 5,140 |
| Ham messages | 4,498 |
| Spam messages | 642 |
| Training messages | 4,112 |
| Testing messages | 1,028 |
| Spam share in training | 12.50% |
| Spam share in testing | 12.45% |

Stratification is important because the dataset contains many more ham messages than spam messages. It helps both splits keep a similar class balance.

### Task 2 – Tokenization and preprocessing

The script uses NLTK `word_tokenize()`. It converts tokens to lowercase and removes tokens that contain no letters or digits.

Example from the training data:

- Original message: `K:)all the best:)congrats...`
- Processed tokens: `['k', 'all', 'the', 'best', 'congrats']`

Lowercasing makes words with different capitalization use the same token. Punctuation-only tokens are removed, while tokens containing letters or digits are kept.

### Task 3 – Train CBOW and skip-gram

Both Word2Vec models were trained on the same training tokens with `vector_size=50`, `window=3`, `min_count=2`, `epochs=20`, `workers=1`, and `seed=7`. The `sg` setting was changed: `sg=0` for CBOW and `sg=1` for skip-gram.

| Model | Vocabulary size |
|---|---:|
| CBOW | 3,543 |
| Skip-gram | 3,543 |

The selected word was `call`. The first five vector coordinates were printed by the script for both models. The coordinates are learned values, so they are not expected to have a direct human-readable meaning.

### Task 4 – Inspect embeddings and calculate cosine similarity

The script printed five nearest neighbours for `call` under both models:

- CBOW: `arrive`, `re-schedule.`, `text`, `reply`, `live.`
- Skip-gram: `arrive`, `ring`, `match`, `08712300220`, `delivery`

The two models do not produce exactly the same neighbours because CBOW predicts a target from its context, while skip-gram predicts context words from a target. The neighbours reflect patterns in this particular training corpus and should not automatically be treated as synonyms.

The two word pairs selected by the program produced these cosine similarities:

| Word pair | CBOW | Skip-gram |
|---|---:|---:|
| `call` and `text` | 0.822274 | 0.551427 |
| `mobile` and `phone` | 0.897164 | 0.575163 |

Manual CBOW cosine calculation for `call` and `text`:

- Dot product = 31.472055
- Length of `call` vector = 6.873053
- Length of `text` vector = 5.568764

\[
\text{cosine}=\frac{31.472055}{6.873053\times5.568764}
\approx0.822274
\]

Gensim returned **0.822274**, which matches the manual calculation (the tiny difference is due to floating-point rounding). A high cosine indicates that two vectors point in similar directions and have similar context patterns in the corpus.

### Task 5 – Build message vectors

Each message was represented by averaging the known CBOW word vectors. The resulting matrix shapes were:

| Matrix | Shape |
|---|---|
| Training message vectors | (4112, 50) |
| Testing message vectors | (1028, 50) |

Five test messages had no words known to the CBOW vocabulary, so they received zero vectors. A zero vector is used when there are no known word vectors to average.

### Task 6 – Train three classifiers

The practical trained these three models using the same train/test split:

1. Mean CBOW vectors with Random Forest (`n_estimators=200`).
2. Mean CBOW vectors with Logistic Regression (`max_iter=1000`).
3. TF-IDF with Logistic Regression (`max_iter=1000`, English stop words, and unigram/bigram features).

All classifiers used `class_weight="balanced"` and `random_state=7`. The TF-IDF vectorizer and Word2Vec model were fitted on training messages only.

### Task 7 – Evaluate the models

The following scores were produced by the script on the held-out test set:

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | False alarms |
|---|---:|---:|---:|---:|---:|
| Mean CBOW + Random Forest | 0.9737 | 0.9244 | 0.8594 | 0.8907 | 9 |
| Mean CBOW + Logistic Regression | 0.9407 | 0.6982 | 0.9219 | 0.7946 | 51 |
| TF-IDF + Logistic Regression | 0.9786 | 0.9141 | 0.9141 | 0.9141 | 11 |

A false alarm is a ham message incorrectly predicted as spam.

**Confusion matrix: Mean CBOW + Logistic Regression**

Rows are actual labels; columns are predicted labels.

|  | Predicted ham | Predicted spam |
|---|---:|---:|
| Actual ham | 849 | 51 |
| Actual spam | 10 | 118 |

**Confusion matrix: TF-IDF + Logistic Regression**

|  | Predicted ham | Predicted spam |
|---|---:|---:|
| Actual ham | 889 | 11 |
| Actual spam | 11 | 117 |

When Logistic Regression is kept fixed, TF-IDF has higher accuracy and spam F1 than mean CBOW in this experiment. TF-IDF also makes far fewer false alarms. This suggests that the sparse word and phrase weights preserve useful clues for this dataset, while averaging word vectors can lose some message-specific information.

### Task 8 – Analyse mistakes made by Model 1

Model 1 is Mean CBOW + Random Forest. It missed **18 spam messages** and produced **9 false alarms** on the test set.

Examples of missed spam included messages advertising paid text services, anonymous messaging, and adult chat services. These messages may be difficult because their wording can resemble ordinary personal conversations, and averaging vectors can weaken the importance of specific phrases or details.

Examples of false alarms included short or unusual ham messages such as `:)` and `Have you heard from this week?`. Short messages provide little context, so the model may not have enough information to classify them correctly. The false alarms show why spam filtering should be evaluated carefully: incorrectly blocking a normal message can also harm the user.

### Task 9 – Effect of averaging on word order

The script used these two messages:

- Message 1: `customer account service`
- Message 2: `service account customer`

The first five values of both mean vectors were identical, and `np.allclose()` returned **True**.

This happens because averaging uses the same word vectors regardless of their order. It demonstrates that mean word embeddings do not preserve word order or sentence structure.

### Task 10 – Predict five new messages

The trained Mean CBOW + Random Forest model produced these predictions:

| New message | Prediction |
|---|---|
| Your parcel is waiting. Pay the delivery fee using this link today. | Ham |
| Congratulations, you have been selected for a cash reward. Reply now. | Spam |
| Can we meet at the library after the lecture? | Ham |
| I will call you when I reach the bus station. | Ham |
| Your account needs verification. Send your details to avoid suspension. | Spam |

The first prediction is surprising because a parcel-fee message with a link can be suspicious, but the model classified it as ham. This shows that a model can make mistakes on new wording, especially when a message contains a mix of common words and suspicious phrases. Predictions should therefore be checked rather than treated as certain decisions.

### Final model choice for a phone spam filter

For this dataset, I would choose **TF-IDF + Logistic Regression** as the main model for a phone spam filter. It achieved the highest accuracy (97.86%) and spam F1 score (0.9141) among the three models. Its spam recall was 0.9141, meaning it detected most spam messages, and it produced only 11 false alarms. Mean CBOW + Random Forest had slightly higher spam precision (0.9244) and fewer false alarms (9), but it missed more spam and had a lower spam F1 score. Since a phone spam filter should detect unwanted messages while avoiding unnecessary blocking of normal messages, TF-IDF + Logistic Regression gives the strongest overall balance in this test. The model should still be tested on more recent messages before real-world use.

## References

- Goldberg, Y., & Levy, O. (2014). *word2vec Explained: deriving Mikolov et al.'s negative-sampling word-embedding method*. arXiv:1402.3722. https://doi.org/10.48550/arXiv.1402.3722
- Gensim. (n.d.). *Word2Vec model documentation*. https://radimrehurek.com/gensim/models/word2vec.html
- Joseph, P., & Yerima, S. Y. (2022). A comparative study of word embedding techniques for SMS spam detection. In *2022 14th International Conference on Computational Intelligence and Communication Networks (CICN)*. https://doi.org/10.1109/CICN56167.2022.10008245
- Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781. https://doi.org/10.48550/arXiv.1301.3781
- NLTK. (n.d.). *NLTK tokenization API*. https://www.nltk.org/api/nltk.tokenize.html
- scikit-learn. (n.d.). *TfidfVectorizer documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- scikit-learn. (n.d.). *Classification metrics*. https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics
