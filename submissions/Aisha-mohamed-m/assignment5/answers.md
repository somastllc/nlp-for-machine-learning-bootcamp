# Assignment 5 – Word Embeddings

## Part A – Research

### 1. What are word embeddings?

Word embeddings are numerical representations of words in a continuous vector space. Each word is represented by a vector of numbers, and words that occur in similar contexts tend to have similar vector representations.

For example, words such as `good`, `great`, and `excellent` may have similar vectors because they often occur in similar contexts.

Unlike simple word IDs, embeddings can capture relationships between words. However, the meaning of a vector depends on the data and training process used to learn it.

---

### 2. What is Word2Vec?

Word2Vec is a neural-network-based method for learning word embeddings from text. It learns vectors by using the surrounding context of words.

The two main Word2Vec architectures are:

- **CBOW (Continuous Bag of Words)**
- **Skip-gram**

Word2Vec does not directly provide a dictionary definition of a word. Instead, it learns representations based on how words are used in the training corpus.

---

### 3. What is CBOW?

CBOW stands for **Continuous Bag of Words**.

CBOW predicts a target word from its surrounding context words.

For example:

```text
The movie was very ___ today.
```

If the missing word is `good`, the surrounding words provide context that helps the model predict `good`.

The basic idea is:

```text
Context words → CBOW model → Target word
```

CBOW is generally efficient and works well when there are many common words in the training data.

---

### 4. What is Skip-gram?

Skip-gram works in the opposite direction from CBOW.

Instead of predicting a target word from its context, Skip-gram uses a target word to predict surrounding context words.

For example:

```text
Target word: good

Context:
very
movie
was
today
```

The basic idea is:

```text
Target word → Skip-gram model → Context words
```

Skip-gram can be useful for learning representations of less frequent words, although its behavior depends on the training data and settings.

---

### 5. CBOW vs Skip-gram

| Feature | CBOW | Skip-gram |
|---|---|---|
| Main task | Predict target from context | Predict context from target |
| Direction | Context → Target | Target → Context |
| Training | Usually faster | Usually slower |
| Common use | Efficient learning | Learning detailed word relationships |
| Output | Word vectors | Word vectors |

In this assignment, both models were trained using the same training tokens and the same main parameters. Only the `sg` parameter was changed:

```text
sg=0 → CBOW
sg=1 → Skip-gram
```

---

### 6. What is a context window?

The context window determines how many words around a target word are considered during Word2Vec training.

For example, with:

```text
window=3
```

the model considers up to three words around the target word, depending on their position in the sentence.

A larger window can capture broader relationships between words, while a smaller window focuses more on local context.

In this assignment, the Word2Vec models used:

```text
window=3
```

---

### 7. What does `vector_size` mean?

`vector_size` determines the number of dimensions in each word vector.

In this assignment:

```text
vector_size=50
```

Therefore, every known word was represented using a vector containing 50 numerical values.

For example:

```text
good → [0.12, -0.31, 0.45, ..., 0.18]
```

The vector has 50 dimensions.

A larger vector can potentially represent more information, but it also requires more computation and training data.

---

### 8. What does `min_count` mean?

`min_count` specifies the minimum number of times a word must appear in the training corpus before it is included in the Word2Vec vocabulary.

In this assignment:

```text
min_count=2
```

This means that words appearing only once were excluded from the vocabulary.

This helps reduce noise and keeps the vocabulary focused on words that occur more than once.

---

### 9. What is the difference between a word vector and a sentence vector?

A **word vector** represents one word.

For example:

```text
good → 50-dimensional vector
```

A **sentence vector** represents an entire sentence or message.

Word2Vec normally produces word vectors, not complete sentence vectors. Therefore, for this assignment, the word vectors were averaged to create one vector for each SMS message.

For a message containing known words:

```text
w1, w2, w3
```

the average vector is:

\[
v_{message} =
\frac{v_{w1}+v_{w2}+v_{w3}}{3}
\]

This creates a fixed-size 50-dimensional representation for each SMS.

---

### 10. What are averaged word embeddings?

Averaged word embeddings are created by taking the vectors of the known words in a sentence and calculating their average.

For example:

```text
Message:
free prize now
```

The message vector is:

\[
\frac{v_{free}+v_{prize}+v_{now}}{3}
\]

The advantage is that every message gets the same vector size.

However, averaging has an important limitation: it loses word-order information.

---

### 11. What is an out-of-vocabulary (OOV) word?

An out-of-vocabulary word is a word that does not exist in the trained Word2Vec vocabulary.

This can happen when:

- The word is very rare.
- The word appeared only once and was removed by `min_count=2`.
- The word was not present in the training data.
- The new message contains a word that the model has never seen.

If a message contains no known words, its average embedding may become an all-zero vector.

In this assignment, **5 test messages produced all-zero vectors**.

---

### 12. What is cosine similarity?

Cosine similarity measures the similarity between two vectors based on the angle between them.

The formula is:

\[
\text{cosine similarity}
=
\frac{A\cdot B}{||A||||B||}
\]

where:

- \(A \cdot B\) is the dot product.
- \(||A||\) is the length of vector A.
- \(||B||\) is the length of vector B.

Cosine similarity usually ranges from -1 to 1.

A value close to 1 means the vectors point in similar directions, while a value closer to 0 indicates weaker directional similarity.

In this assignment, the cosine similarity between `good` and `great` using CBOW was:

```text
0.9257
```

This indicates that the two word vectors were strongly similar in the learned embedding space.

---

### 13. Why can words become nearest neighbors?

Words can become nearest neighbors when they occur in similar contexts in the training corpus.

For example, if two words frequently appear around similar words, Word2Vec may learn similar vector representations for them.

In this assignment, the CBOW model produced the following nearest neighbors for `i`:

```text
ya        0.8285
anything  0.7954
really    0.7831
sure      0.7818
gary      0.7763
```

The similarity does not necessarily mean that the words have exactly the same dictionary meaning. It means that their learned vectors are close based on the contexts in the training data.

---

### 14. What is the difference between semantic similarity and contextual similarity?

**Semantic similarity** refers to similarity in meaning.

For example:

```text
good ↔ great
```

These words have related meanings.

**Contextual similarity** means that words occur in similar contexts, even when their meanings are not exactly the same.

Word2Vec learns from word usage and context, so a high vector similarity should not automatically be interpreted as an exact synonym relationship.

---

### 15. Why does preprocessing matter for Word2Vec?

Text preprocessing determines what tokens the model learns from.

In this assignment, the preprocessing included:

- converting text to lowercase
- removing punctuation/non-word tokens
- tokenizing the messages

For example:

```text
Original:
K:)all the best:)congrats...

After preprocessing:
['k', 'all', 'the', 'best', 'congrats']
```

Lowercasing prevents words such as:

```text
Good
good
GOOD
```

from unnecessarily becoming separate tokens.

Removing punctuation also reduces noisy tokens.

However, preprocessing should be chosen carefully because removing information can sometimes affect the meaning of a message.

---

### 16. What is tokenization?

Tokenization is the process of splitting text into smaller units called tokens.

For example:

```text
I love this phone
```

can become:

```text
['I', 'love', 'this', 'phone']
```

In this assignment, NLTK's:

```python
word_tokenize()
```

was used.

Tokenization is an important first step because Word2Vec learns representations for tokens.

---

### 17. What is the difference between Word2Vec and TF-IDF?

**Word2Vec** represents words as dense numerical vectors learned from context.

**TF-IDF** represents documents using sparse numerical features based mainly on how important words and n-grams are within the dataset.

TF-IDF can preserve information about specific words and phrases, while averaged Word2Vec vectors provide dense semantic-style representations but lose word order and some specific word-level information.

In this assignment, TF-IDF also used:

```text
ngram_range=(1,2)
```

so it represented both:

- unigrams
- bigrams

For example:

```text
free
free prize
prize
prize claim
```

This can help the classifier recognize informative phrases.

---

### 18. What is Logistic Regression in text classification?

Logistic Regression is a supervised classification algorithm that estimates the probability of a class.

For this assignment, the classes were:

```text
ham
spam
```

The model learns a relationship between the numerical text representation and the target label.

Logistic Regression can work effectively with high-dimensional text representations such as TF-IDF.

---

### 19. What is Random Forest?

Random Forest is an ensemble machine-learning algorithm that combines many decision trees.

Each tree makes a prediction, and the forest combines the predictions to produce the final result.

In this assignment, Random Forest was trained with:

```text
n_estimators=200
class_weight="balanced"
random_state=7
```

The model was trained using the averaged CBOW message vectors.

---

### 20. Why use `class_weight="balanced"`?

The SMS dataset is not evenly distributed between ham and spam.

The dataset contained:

```text
Ham:  4498
Spam:  642
```

Therefore, spam represents a much smaller part of the dataset.

Using:

```python
class_weight="balanced"
```

gives more importance to the minority class during training.

This can help the classifier pay more attention to spam messages rather than mostly predicting the majority class.

---

### 21. What is accuracy?

Accuracy measures the proportion of all predictions that are correct.

The formula is:

\[
Accuracy =
\frac{TP+TN}{TP+TN+FP+FN}
\]

where:

- TP = true positives
- TN = true negatives
- FP = false positives
- FN = false negatives

Although accuracy is useful, it should not be used alone when the classes are imbalanced.

---

### 22. What is precision?

Precision answers:

> Of the messages predicted as spam, how many were actually spam?

The formula is:

\[
Precision =
\frac{TP}{TP+FP}
\]

High precision means the model does not frequently classify legitimate messages as spam.

---

### 23. What is recall?

Recall answers:

> Of all the actual spam messages, how many did the model successfully detect?

The formula is:

\[
Recall =
\frac{TP}{TP+FN}
\]

High recall is important for a spam filter because missing spam messages can be undesirable.

---

### 24. What is F1 score?

F1 score combines precision and recall into one metric.

The formula is:

\[
F1 =
2\frac{Precision \times Recall}
{Precision + Recall}
\]

A high F1 score indicates a good balance between precision and recall.

---

### 25. What is a false alarm?

A false alarm is a legitimate ham message that the model incorrectly predicts as spam.

This is also called a **false positive (FP)**.

For a phone spam filter, false alarms are important because users do not want legitimate messages to be incorrectly placed into spam.

In this assignment:

```text
Model 1 false alarms = 13
Model 2 false alarms = 51
Model 3 false alarms = 13
```

---

### 26. What is a missed spam message?

A missed spam message is a spam message that the model incorrectly predicts as ham.

This is also called a **false negative (FN)**.

For a spam filter, missed spam messages are also important because dangerous or unwanted messages may reach the user.

---

### 27. What is a confusion matrix?

A confusion matrix summarizes classification results by comparing actual labels with predicted labels.

For binary classification, it contains:

- True Negative
- False Positive
- False Negative
- True Positive

For example, Model 3 produced:

```text
              Predicted
              ham    spam
Actual ham     887     13
Actual spam     11    117
```

Therefore:

```text
True Negatives  = 887
False Positives = 13
False Negatives = 11
True Positives  = 117
```

---

## Part B – Practical Findings

### 28. Dataset exploration

The cleaned dataset contained:

```text
Total messages: 5140
Ham:            4498
Spam:            642
Spam share:      12.49%
```

A stratified 80/20 train-test split was used.

Training set:

```text
4112 messages
514 spam
3598 ham
Spam share: 12.50%
```

Test set:

```text
1028 messages
128 spam
900 ham
Spam share: 12.45%
```

Stratification was used to keep approximately the same spam/ham proportion in both training and test sets.

---

### 29. Word2Vec training results

Both Word2Vec models used:

```text
vector_size = 50
window = 3
min_count = 2
epochs = 20
workers = 1
seed = 7
```

The vocabulary sizes were:

```text
CBOW vocabulary:       3311
Skip-gram vocabulary: 3311
```

The selected word was:

```text
i
```

The first five CBOW coordinates were:

```text
[0.3538 0.0526 0.2655 0.4563 0.0687]
```

The first five Skip-gram coordinates were:

```text
[0.3887 -0.0087 -0.1591 0.6741 0.0659]
```

Although the two models used the same vocabulary, they learned different vector representations because CBOW and Skip-gram use different training objectives.

---

### 30. Cosine similarity results

The following similarities were obtained:

| Word pair | CBOW | Skip-gram |
|---|---:|---:|
| good vs great | 0.9257 | 0.6724 |
| good vs free | 0.0130 | 0.1817 |

The `good` and `great` pair had a much stronger CBOW similarity than the `good` and `free` pair.

For `good` vs `great`, the manual cosine calculation was:

```text
Dot product:       21.535322
Length of good:     5.22598
Length of great:    4.451605
Manual cosine:      0.925693
Word2Vec cosine:    0.925693
Values match:       True
```

This confirms that the manual calculation agrees with the Word2Vec result.

---

### 31. Averaged CBOW message vectors

Each SMS was converted into a 50-dimensional vector by averaging the known word vectors.

The resulting shapes were:

```text
Training embedding shape: (4112, 50)
Test embedding shape:     (1028, 50)
```

There were:

```text
5
```

test messages whose vectors were all zero because they did not contain any words known to the CBOW vocabulary.

---

### 32. Model comparison

Three models were evaluated:

1. Random Forest + averaged CBOW
2. Logistic Regression + averaged CBOW
3. Logistic Regression + TF-IDF

Results:

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 | False Alarms |
|---|---:|---:|---:|---:|---:|
| Random Forest + CBOW | 0.9737 | 0.8976 | 0.8906 | 0.8941 | 13 |
| Logistic Regression + CBOW | 0.9407 | 0.6982 | 0.9219 | 0.7946 | 51 |
| Logistic Regression + TF-IDF | **0.9767** | **0.9000** | **0.9141** | **0.9070** | **13** |

Model 3 achieved the best overall results.

---

### 33. Why did Model 2 and Model 3 perform differently?

Model 2 and Model 3 both used Logistic Regression, so the main difference was the text representation.

Model 2 used:

```text
Averaged CBOW embeddings
```

Model 3 used:

```text
TF-IDF unigram + bigram features
```

Model 3 performed better:

```text
Accuracy: 0.9767
F1:       0.9070
```

compared with Model 2:

```text
Accuracy: 0.9407
F1:       0.7946
```

This shows that the representation of text can have a major effect on classification performance, even when the same classifier is used.

---

### 34. Error analysis

The Random Forest + CBOW model missed spam messages such as messages containing:

- promotional language
- websites
- short commands
- conversational wording
- unusual formatting

Examples of missed spam included messages containing phrases such as:

```text
Send CHAT
Reply G
free anonymous and masked messages
Text stop
Ringtone
```

These messages can be difficult for an averaged embedding model because their overall vector may resemble vectors of legitimate messages.

The model also produced false alarms for some ham messages.

Examples included:

```text
Have you heard from this week?
:)
hanks lotsly!
```

Some legitimate messages contained unusual wording, numbers, instructions, or patterns that may have caused them to look similar to spam in the learned representation.

---

### 35. Word-order experiment

Two messages were tested:

```text
free prize claim now
now claim prize free
```

The messages contained exactly the same words but in different orders.

The resulting averaged vectors were identical:

```text
Are the two vectors equal?
True
```

This demonstrates that averaging word vectors loses word-order information.

Therefore, averaged Word2Vec representations cannot distinguish between different sequences containing the same set of words.

---

### 36. User-written message experiment

Five new messages were tested using Model 1:

```text
1. Congratulations! You won a free prize. Claim now.
2. URGENT! You have won 1000 pounds. Call now.
3. Can you send me the notes from today's class?
4. I will call you when I reach home.
5. Free entry in our competition. Text WIN now.
```

The model predicted:

```text
1 → ham
2 → ham
3 → ham
4 → ham
5 → ham
```

Therefore:

```text
Predicted spam: 0
Predicted ham:  5
```

The three spam-like messages were surprising because they contained strong spam-related language such as prizes, urgency, money, free entry, and winning.

This demonstrates that strong performance on a held-out test set does not guarantee perfect performance on manually created messages.

---

## 37. Final model choice

For a practical phone SMS spam filter, **Model 3 – Logistic Regression with TF-IDF** would be the preferred model among the three tested models.

It achieved:

```text
Accuracy:       97.67%
Spam precision: 90.00%
Spam recall:    91.41%
Spam F1:        90.70%
False alarms:   13
```

It had the highest accuracy and F1 score and achieved strong spam precision and recall while producing only 13 false alarms.

Model 2 had slightly higher spam recall:

```text
92.19%
```

but it produced many more false alarms:

```text
51
```

Therefore, Model 3 provides the best overall balance between detecting spam and avoiding incorrect classification of legitimate messages.

However, the manual-message experiment showed that further testing and improvement would be useful before deploying the model in a real phone spam-filtering system.

---

## 38. Main limitations of averaged Word2Vec

The practical experiment demonstrated several limitations:

1. Averaging loses word order.
2. Important individual words can be diluted by averaging.
3. Unknown words cannot contribute their learned vectors.
4. Messages containing no known words can become all-zero vectors.
5. Context and phrase-level information can be lost.
6. Different messages can receive similar or identical representations.

These limitations help explain why TF-IDF performed better for this particular SMS classification task.

---

## 39. Conclusion

This assignment demonstrated how Word2Vec can learn numerical representations of words using CBOW and Skip-gram. The learned embeddings were inspected using nearest neighbors and cosine similarity, and the results showed that words appearing in similar contexts can have similar vector representations.

The embeddings were then averaged to represent complete SMS messages and used with machine-learning classifiers. The experiments showed that averaged CBOW embeddings can support effective spam classification, but they lose word-order and some word-specific information.

Among the three tested models, Logistic Regression with TF-IDF achieved the strongest overall performance, with 97.67% accuracy and an F1 score of 90.70%. The results demonstrate that choosing an appropriate text representation is an important part of an NLP classification system.