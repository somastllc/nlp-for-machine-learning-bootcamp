# Assignment 5: Word Embeddings

## Part A: Research

### 1. What is a word embedding?

A word embedding is a dense numerical representation of a word in a continuous vector space. Instead of representing a word with a very large sparse vector, an embedding represents it with a relatively small number of learned numerical coordinates. The important idea is that words used in similar contexts can receive similar vector representations.

A TF-IDF document vector is different. TF-IDF usually represents a whole document or message using one coordinate for each term in the vocabulary. Most coordinates are zero, so the representation is sparse. A word embedding, in contrast, has a fixed small dimension such as 50 or 300, and most coordinates have non-zero values.

For example, if a vocabulary contains 5,000 words, a TF-IDF representation of one SMS could have 5,000 coordinates, such as:

`[0, 0, 0.42, 0, 0, ..., 0.18, ..., 0]`

A Word2Vec embedding with `vector_size=50` would represent one word with only 50 dense coordinates, such as:

`[0.12, -0.31, 0.07, ..., 0.24]`

The TF-IDF vector describes the importance of vocabulary terms in a particular document, while the word embedding represents a word based on patterns learned from its surrounding context.

---

### 2. How Word2Vec learns from surrounding words

Word2Vec learns word representations from the contexts in which words occur. The model uses nearby words to predict another word, so words that occur in similar contexts tend to receive similar vector representations.

There are two main training architectures.

#### CBOW, Continuous Bag of Words

CBOW uses surrounding words to predict the center word.

For example, consider my sentence:

`The student submitted the assignment today.`

If the target word is `assignment` and the context window includes nearby words, the input could contain:

`student, submitted, the, today`

and the target would be:

`assignment`

The model learns vectors that help it predict the target word from its context.

#### Skip-gram

Skip-gram works in the opposite direction. It uses the center word to predict nearby context words.

Using the same sentence, the input could be:

`assignment`

and possible targets could include:

`submitted`, `the`, and `today`

The main difference is therefore the direction of prediction. CBOW predicts a target word from surrounding words, while skip-gram predicts surrounding words from a target word.

---

### 3. Cosine similarity

Cosine similarity measures the angle between two vectors. It is commonly used with word embeddings because it focuses on the direction of the vectors rather than only their magnitude.

The formula is:

`cosine(A, B) = (A · B) / (||A|| ||B||)`

For two short vectors:

`A = [1, 2]`

`B = [2, 1]`

The dot product is:

`A · B = (1 × 2) + (2 × 1) = 4`

The vector lengths are:

`||A|| = sqrt(1² + 2²) = sqrt(5)`

`||B|| = sqrt(2² + 1²) = sqrt(5)`

Therefore:

`cosine(A, B) = 4 / (sqrt(5) × sqrt(5)) = 4/5 = 0.8`

A value close to 1 means the vectors point in similar directions, while a value close to 0 means they are more different.

Words with different meanings can still become nearest neighbors because Word2Vec is based on context rather than dictionary definitions. For example, two words can be unrelated in meaning but appear in very similar sentence environments in the training corpus. If the corpus is small or domain-specific, this effect can become stronger.

---

### 4. Important Word2Vec parameters

#### `vector_size`

This determines the number of dimensions in each word vector. A larger value can represent more information, but it also requires more data, memory, and training time. A small corpus may not contain enough information to make very large vectors useful.

#### `window`

This controls how many surrounding words are considered as context. A small window focuses more on local syntactic relationships. A larger window can capture broader semantic relationships.

#### `min_count`

This removes words that appear fewer times than the specified threshold. It reduces the vocabulary and avoids learning unreliable vectors for extremely rare words.

#### `epochs`

This determines how many times the model goes through the training corpus. More epochs can give the model more opportunities to learn, but they also increase training time and may overfit a small corpus.

Useful embeddings depend strongly on the corpus. A large corpus usually provides more examples of how words are used. Frequent words generally receive better estimates than very rare words. Language also matters because different languages have different morphology, word-order patterns, spelling variation, and available training data. Therefore, settings that work well for a large English corpus may not work equally well for a small corpus in another language.

---

### 5. Averaging word vectors into a message vector

A simple way to convert a message into one fixed-length vector is to average the Word2Vec vectors of the known words in that message.

For example, suppose:

`free = [1, 2]`

`prize = [3, 4]`

Then the message vector for:

`free prize`

would be:

`[(1 + 3)/2, (2 + 4)/2] = [2, 3]`

This creates one fixed-size vector regardless of the number of words in the message.

However, averaging loses word order. For example:

`dog bites man`

and

`man bites dog`

contain the same words, so simple averaging can produce the same vector even though the meanings are different.

Averaging can also weaken important individual words because every known word contributes to the same mean representation.

If a message contains no words known by the Word2Vec vocabulary, there is nothing to average. In this assignment, such a message is represented by an all-zero vector.

---

### 6. Training Word2Vec and TF-IDF only on training text

Both Word2Vec and TF-IDF should be fitted using training text only. The test set must remain unseen until final evaluation.

For TF-IDF, fitting on the complete dataset would allow information from the test set to influence the vocabulary and document-frequency statistics. For Word2Vec, training on the test messages would allow the model to learn word representations from data that should have remained unseen.

A fair comparison should keep the same train/test split and the same classifier while changing only the text representation.

In this assignment, the split is stratified with:

- `test_size=0.2`
- `random_state=7`

The Word2Vec representation is trained on the training messages, and the message vectors are created from those learned embeddings.

For the comparison between Mean CBOW and TF-IDF, Logistic Regression is kept as the classifier. Therefore, the main change is the representation rather than the classifier.

---

### 7. Case study: Word embeddings for text classification

Kim (2014) studied sentence classification using convolutional neural networks with pre-trained word vectors. The experiments covered seven benchmark datasets: movie reviews (MR), Stanford Sentiment Treebank (SST-1 and SST-2), subjectivity (Subj), question classification (TREC), customer reviews (CR), and opinion polarity (MPQA).

The model used pre-trained Word2Vec vectors trained on 100 billion words from Google News. The vectors had 300 dimensions and were trained using the CBOW architecture.

Kim compared several versions, including a model with randomly initialized word vectors, a model using fixed pre-trained vectors, a model that fine-tuned the vectors for the classification task, and a multichannel model.

The randomly initialized CNN was used as a baseline. The use of pre-trained embeddings produced clear improvements. For example, on the MR dataset, CNN-rand achieved 76.1% accuracy, while CNN-static achieved 81.0% and CNN-non-static achieved 81.5%. On the SST-2 dataset, the corresponding results were 82.7%, 86.8%, and 87.2%.

The study showed that pre-trained word vectors can provide useful features for sentence classification, especially when supervised training data is limited.

One limitation is that the embeddings were trained on a very large English corpus, so their usefulness may not transfer directly to smaller, domain-specific, or low-resource languages. Also, the experiment used a CNN architecture, so its results should not be treated as direct evidence that simple averaged word vectors will always outperform TF-IDF.

### Reference

Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification*. Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP), 1746–1751.

---

# Part B: Practical Work

## 1. Data exploration and split

**Cleaned messages:** `5151`

**Label counts:**

- Ham: `4498`
- Spam: `653`

**Train size:** `4120`

**Test size:** `1031`

**Train spam share:** `12.67%`

**Test spam share:** `12.71%`

Stratification was used so that the proportion of spam and ham messages remains approximately similar in the training and test sets. The train and test spam shares differ by only 0.04 percentage points, showing that the split preserved the class distribution well.

---

## 2. Tokenization

**Message before preprocessing:**

`I surely dont forgot to come:)i will always be in touch in with you:-)`

**Tokens after preprocessing:**

`['i', 'surely', 'dont', 'forgot', 'to', 'come', 'i', 'will', 'always', 'be', 'in', 'touch', 'in', 'with', 'you']`

The preprocessing converts the message to lowercase, applies NLTK `word_tokenize()`, and removes punctuation-only tokens.

Lowercasing makes words such as `Free` and `free` use the same representation, while removing punctuation-only tokens reduces unnecessary vocabulary items.

---

## 3. CBOW and Skip-gram

**CBOW vocabulary size:** `3340`

**Skip-gram vocabulary size:** `3340`

**Chosen inspection word:** `free`

**CBOW first five coordinates:**

`[0.1336603, -0.9269636, 0.7400029, 1.287527, -0.6897813]`

**Skip-gram first five coordinates:**

`[0.63732904, -0.35788214, 0.50801945, 0.4821097, 0.01541914]`

Both models use the same training tokens and the same settings:

- `vector_size=50`
- `window=3`
- `min_count=2`
- `epochs=20`
- `workers=1`
- `seed=7`

The difference is the training objective. CBOW predicts a word from its context, while skip-gram predicts context words from the center word.

---

## 4. Inspecting embeddings

### Nearest neighbors

**CBOW nearest neighbors of `free`:**

| Word | Similarity |
|---|---:|
| mobileupd8 | 0.9358 |
| tone | 0.9256 |
| latest | 0.9251 |
| nokia | 0.9218 |
| camera/video | 0.9198 |

**Skip-gram nearest neighbors of `free`:**

| Word | Similarity |
|---|---:|
| calls | 0.7715 |
| phones | 0.7099 |
| camera | 0.7073 |
| messages | 0.7054 |
| unlimited | 0.7052 |

The two models produced different nearest neighbors for `free`. The CBOW neighbors include mobile-related terms such as `nokia`, `tone`, and `camera/video`, while skip-gram produced words such as `calls`, `phones`, and `messages`. This difference comes from the different learning objectives used by the two Word2Vec architectures.

### Word pair 1

**Pair:** `(good, great)`

- CBOW similarity: `0.895142`
- Skip-gram similarity: `0.718858`

### Word pair 2

**Pair:** `(free, win)`

- CBOW similarity: `0.846440`
- Skip-gram similarity: `0.460298`

The `good` and `great` pair has a high similarity in both models, which is reasonable because they can occur in similar contexts. The `free` and `win` pair has a much higher similarity in CBOW than in skip-gram. This may reflect patterns in this SMS corpus, where words related to offers, prizes, and promotions can occur together.

### Manual cosine calculation

For the pair `(good, great)` using CBOW:

- Dot product: `21.914499`
- Length of `good`: `5.270154`
- Length of `great`: `4.645325`

Therefore:

`cosine = 21.914499 / (5.270154 × 4.645325)`

`cosine = 0.895142`

The Word2Vec model returned:

`0.895142`

The absolute difference was:

`0.0000000000`

The manual calculation exactly matches the model result for the printed precision, confirming that the cosine similarity calculation was implemented correctly.

---

## 5. Message vectors

**Training matrix shape:** `(4120, 50)`

**Test matrix shape:** `(1031, 50)`

**Training messages with zero vectors:** `6`

**Test messages with zero vectors:** `7`

The message vectors are created by averaging the known CBOW word vectors in each SMS.

A zero vector is used when none of the tokens in a message are present in the Word2Vec vocabulary. There were only 7 such messages in the test set, so most test messages contained at least one word known by the trained embedding model.

---

## 6. Three classification models

The three models use the same train/test messages and the same stratified split.

### Model 1

**Mean CBOW vectors + Random Forest**

- 200 trees
- `class_weight="balanced"`
- `random_state=7`

### Model 2

**Mean CBOW vectors + Logistic Regression**

- `class_weight="balanced"`
- `max_iter=1000`
- `random_state=7`

### Model 3

**TF-IDF + Logistic Regression**

- English stopwords removed
- unigrams and bigrams
- `ngram_range=(1, 2)`
- `class_weight="balanced"`
- `max_iter=1000`
- `random_state=7`

The classifier in Models 2 and 3 is intentionally the same. This makes it possible to study the effect of changing the representation from averaged Word2Vec vectors to TF-IDF.

---

## 7. Evaluation and comparison

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 | False Alarms |
|---|---:|---:|---:|---:|---:|
| Mean CBOW + Random Forest | 0.974 | 0.926 | 0.863 | 0.893 | 9 |
| Mean CBOW + Logistic Regression | 0.952 | 0.761 | 0.901 | 0.825 | 37 |
| TF-IDF + Logistic Regression | 0.979 | 0.922 | 0.908 | 0.915 | 10 |

### Model 1

Mean CBOW + Random Forest achieved:

- Accuracy: `0.974`
- Spam precision: `0.926`
- Spam recall: `0.863`
- Spam F1: `0.893`
- False alarms: `9`

Its confusion matrix was:

```text
[[113, 18],
 [  9, 891]]
```

This means the model correctly identified 113 spam messages and missed 18 spam messages. It incorrectly classified 9 ham messages as spam.

### Model 2

Mean CBOW + Logistic Regression achieved:

- Accuracy: `0.952`
- Spam precision: `0.761`
- Spam recall: `0.901`
- Spam F1: `0.825`
- False alarms: `37`

Its confusion matrix was:

```text
[[118, 13],
 [ 37, 863]]
```

The model detected 118 of the 131 spam messages, but it also incorrectly marked 37 legitimate messages as spam.

### Model 3

TF-IDF + Logistic Regression achieved:

- Accuracy: `0.979`
- Spam precision: `0.922`
- Spam recall: `0.908`
- Spam F1: `0.915`
- False alarms: `10`

Its confusion matrix was:

```text
[[119, 12],
 [ 10, 890]]
```

The model detected 119 of the 131 spam messages and missed 12. It produced only 10 false alarms.

### Effect of changing the representation

Models 2 and 3 use the same Logistic Regression classifier, so the main difference is the text representation.

Mean CBOW + Logistic Regression achieved 0.952 accuracy and 0.825 F1, while TF-IDF + Logistic Regression achieved 0.979 accuracy and 0.915 F1.

TF-IDF also reduced false alarms from 37 to 10 and improved spam recall from 0.901 to 0.908. This shows that, for this SMS dataset, the sparse TF-IDF representation preserved useful word and phrase information better than the simple averaged CBOW representation.

---

## 8. Error analysis

Model 1, Mean CBOW + Random Forest, missed 18 spam messages and produced 9 false alarms.

### Missed spam examples

Some missed spam messages included:

`This message is brought to you by GMW Ltd. and is not connected to the`

`How about getting in touch with folks waiting for company? Just txt back your NAME and AGE to opt in! Enjoy the community (150p/SMS)`

`Hi babe its Chloe, how r u? I was smashed on saturday night, it was great! How was your weekend? U been missing me? SP visionsms.com Textstop to stop 150p/text`

`Check Out Choose Your Babe Videos @ sms.shsex.netUN fgkslpoPW fgkslpo`

`1000's of girls many local 2 u who r virgins 2 this & r ready 2 4fil ur every sexual need. Can u 4fil theirs? text CUTE to 69911(£1.50p.m)`

These messages contain unusual names, URLs, abbreviations, explicit promotional language, or noisy text. Some also resemble ordinary conversational messages. Since the model uses an average of word vectors, these different signals are combined into one vector, which can make it difficult for the classifier to distinguish some spam messages from ham.

### False alarm examples

Some false alarms included:

`Now get step 2 outta the way. Congrats again.`

`Have you heard from this week?`

`The new deus ex game comin early next yr`

`Yes:)from last week itself i'm taking live call.`

`Please attend the phone:)`

Some legitimate messages contain words such as `call`, `phone`, or congratulatory language that can also appear in spam messages. The model may therefore associate these words with spam even when the complete message is legitimate.

The error analysis shows that context and phrase-level information are important. Averaging word vectors can lose some of this information.

---

## 9. Effect of averaging and word order

The script compared two messages containing the same words in different orders:

**Message 1:**

`free prize claim`

**Message 2:**

`claim prize free`

The two messages produced the same mean representation according to:

`np.allclose(message_1, message_2): True`

This demonstrates that simple averaging does not preserve word order. The same words produce the same average vector regardless of their order.

This is a limitation because word order can change meaning. For example:

`dog bites man`

and

`man bites dog`

contain the same words but describe different situations. An averaging method cannot represent this difference.

---

## 10. New message predictions

The Random Forest model was tested on five new SMS messages.

| Message | Prediction |
|---|---|
| `Congratulations! You won a free cash prize. Claim it now.` | Spam |
| `URGENT! Your mobile number has won a reward. Call now to claim.` | Spam |
| `Hi, I will call you after class.` | Ham |
| `Can you send me the assignment notes tonight?` | Ham |
| `I am on my way home, see you soon.` | Ham |

The predictions were reasonable for all five messages. The two promotional messages containing words such as `won`, `free`, `cash`, `prize`, `reward`, and `claim` were classified as spam. The three ordinary conversational or academic messages were classified as ham.

A useful observation is that the word `call` appears in both spam and legitimate messages. For example, the second message contains `Call now to claim` and was classified as spam, while `Hi, I will call you after class.` was classified as ham. This shows that the model considers the combined representation rather than treating one word as automatically determining the class.

---

## Model choice for a phone spam filter

For this experiment, I would choose **TF-IDF + Logistic Regression** for a phone spam filter.

It achieved the best overall results:

- Accuracy: `0.979`
- Spam precision: `0.922`
- Spam recall: `0.908`
- Spam F1: `0.915`
- False alarms: `10`

It detected 119 of the 131 spam messages and missed 12. It also incorrectly classified only 10 legitimate messages as spam.

Mean CBOW + Random Forest produced slightly fewer false alarms, with 9, but its spam recall was lower at 0.863, meaning it missed more spam messages. Mean CBOW + Logistic Regression had a recall of 0.901, but it produced 37 false alarms and had the lowest F1 score of 0.825.

For a phone spam filter, both types of errors matter. Missing spam allows unwanted messages to reach the user, while false alarms can incorrectly hide legitimate messages. TF-IDF + Logistic Regression provides the best balance in this experiment because it combines high spam recall with high precision and relatively few false alarms.

The results also show that simple averaged Word2Vec vectors did not outperform TF-IDF on this dataset. This does not mean word embeddings are generally worse. The Word2Vec models were trained on a relatively small SMS corpus, and averaging removes word-order and some phrase-level information. A larger pretrained embedding model or a more advanced sentence representation could potentially perform differently.

---

# References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. International Conference on Learning Representations (ICLR).  
   [https://arxiv.org/abs/1301.3781](https://arxiv.org/abs/1301.3781?utm_source=chatgpt.com)

2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality*. Advances in Neural Information Processing Systems, 26, 3111–3119.  
   [https://proceedings.neurips.cc/paper/2013/hash/9aa42b31882ec039965f3c4923ce901b-Abstract.html](https://proceedings.neurips.cc/paper/2013/hash/9aa42b31882ec039965f3c4923ce901b-Abstract.html?utm_source=chatgpt.com)

3. Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification*. Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP), 1746–1751. Association for Computational Linguistics.  
   [https://aclanthology.org/D14-1181/](https://aclanthology.org/D14-1181/?utm_source=chatgpt.com)

4. Jurafsky, D., & Martin, J. H. (2026). *Speech and Language Processing: An Introduction to Natural Language Processing, Computational Linguistics, and Speech Recognition*. 3rd ed., draft. Stanford University.  
   [https://web.stanford.edu/~jurafsky/slp3/](https://web.stanford.edu/~jurafsky/slp3/?utm_source=chatgpt.com)

5. scikit-learn developers. (2026). *TfidfVectorizer*. scikit-learn documentation.  
   [https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html?utm_source=chatgpt.com)

6. NLTK Project. (2026). *nltk.tokenize.word_tokenize*. Natural Language Toolkit documentation.  
   [https://www.nltk.org/api/nltk.tokenize.word_tokenize.html](https://www.nltk.org/api/nltk.tokenize.word_tokenize.html?utm_source=chatgpt.com)

7. Gensim Developers. (2026). *Word2Vec Model*. Gensim documentation.  
   [https://radimrehurek.com/gensim/models/word2vec.html](https://radimrehurek.com/gensim/models/word2vec.html?utm_source=chatgpt.com)

8. scikit-learn developers. (2026). *train_test_split*. scikit-learn documentation.  
   [https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html?utm_source=chatgpt.com)

9. scikit-learn developers. (2026). *LogisticRegression*. scikit-learn documentation.  
   [https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?utm_source=chatgpt.com)

10. scikit-learn developers. (2026). *RandomForestClassifier*. scikit-learn documentation.  
    [https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html?utm_source=chatgpt.com)