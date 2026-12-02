# Assignment 5: Word Embeddings

**Student:** atikamTech  
**Topic:** Word2Vec, CBOW, Skip-gram, and text classification

## Part A — Research and understanding

### 1. What is a word embedding?

A word embedding represents a word as a dense list of numbers (a vector). The values are learned from how words appear in context. Words used in similar contexts can have vectors pointing in similar directions.

TF-IDF usually creates sparse vectors with many dimensions, where each dimension represents a word or term and most values are zero. In an embedding, each dimension is a learned feature; it usually does not have a simple, individually readable meaning. The relationships between vectors are more useful than interpreting one coordinate alone.

### 2. How Word2Vec learns: CBOW and Skip-gram

Word2Vec learns from nearby words in a sentence.

- **CBOW** uses surrounding context words to predict the missing/center word. For example, in “please call me tomorrow”, nearby words such as “please”, “me”, and “tomorrow” help predict “call”.
- **Skip-gram** uses the center word to predict surrounding context words. In the same example, “call” is used to predict words such as “please”, “me”, and “tomorrow”.

Both learn word vectors from repeated context patterns, but they use opposite prediction directions.

### 3. Cosine similarity

Cosine similarity compares the direction of two vectors:

`cosine(v1, v2) = dot(v1, v2) / (length(v1) * length(v2))`

A value near 1 means the vectors point in similar directions; a value near 0 means they are close to perpendicular; a negative value means they point in opposing directions.

For the trained CBOW model, the manual calculation for `good` and `nice` was:

- Dot product: 15.1706
- Length of `good`: 5.9533
- Length of `nice`: 3.0615
- Cosine similarity: `15.1706 / (5.9533 * 3.0615) = 0.8324`

Words that are nearest neighbors are not always true synonyms. Word2Vec learns context and co-occurrence, so words can be close because they appear in similar topics or situations. A small SMS dataset can also produce unusual associations.

### 4. Important Word2Vec parameters

- `vector_size=50`: each word is represented by 50 numbers.
- `window=3`: the model considers nearby words within a context window of three.
- `min_count=2`: words appearing fewer than two times are excluded from the vocabulary.
- `epochs=20`: the training data is processed 20 times.

Results depend on corpus size, word frequency, language, spelling, and domain. A small or informal dataset may not contain enough examples to learn reliable representations for rare words.

### 5. Averaging word vectors into a message vector

For each message, I selected the words present in the Word2Vec vocabulary and averaged their vectors. This produces one fixed-size vector for each message. If no words are known, the function returns a zero vector.

Averaging loses word order and sentence structure. For example, “good morning friend” and “friend morning good” produce effectively the same mean vector because they contain the same words.

### 6. Preventing data leakage and making a fair comparison

The train/test split must happen before fitting representations. Word2Vec and TF-IDF must be fitted using training text only; the test text is transformed using the already-fitted representation. Otherwise, information from the test set leaks into training.

For a fair comparison, I used the same stratified train/test split and the same Logistic Regression settings for mean-CBOW and TF-IDF. I also tested Random Forest with mean-CBOW as an additional model.

### 7. Example application and limitation

Word embeddings can represent messages for spam classification. A model can learn that words appearing in similar message contexts have related vectors, then use a classifier to predict spam or ham. In this assignment, I compared mean-CBOW vectors with TF-IDF features on the same SMS dataset and held-out test set.

A limitation is that averaging ignores word order and can blur important phrases. Word2Vec also needs enough training examples; rare words and short messages may have weak or missing vectors.

## Part B — Practical work

### 1. Dataset and split

The cleaned SMS dataset contained **5,140 messages**: 4,498 ham and 642 spam. I used one stratified split with `test_size=0.2` and `random_state=7`.

- Training set: 4,112 messages (3,598 ham and 514 spam)
- Test set: 1,028 messages (900 ham and 128 spam)
- Spam share: 12.50% in training and approximately 12.45% in testing

Stratification keeps approximately the same class proportions in both sets, which is important because spam is the minority class.

### 2. Tokenization

I converted messages to lowercase and used NLTK `word_tokenize()`. Tokenization separates text into words and punctuation. Lowercasing makes words such as “FREE” and “free” use the same token. Punctuation and emoticons can still become separate tokens and may carry useful information.

### 3. CBOW and Skip-gram training

Both models used the same training tokens and parameters: `vector_size=50`, `window=3`, `min_count=2`, `epochs=20`, `workers=1`, and `seed=7`. CBOW used `sg=0`; Skip-gram used `sg=1`.

Both models learned a vocabulary of **3,366 words**. The first five coordinates of the vector for `good` were different between the models because they learn using different prediction objectives.

### 4. Neighbors and similarity

For `good`, the CBOW model's nearest neighbors included `returns`, `nice`, `evenings`, `well`, and `morning`. Skip-gram's included `warm`, `great`, `blessings`, `pie`, and `journey`.

The CBOW similarity was **0.8324** for `good` and `nice`, and **-0.0273** for `good` and `free`. This shows that `good` and `nice` had similar vector directions in this model, while `good` and `free` did not. The neighbors reflect patterns in this SMS corpus, not guaranteed dictionary meanings.

### 5. Message vectors

I averaged the known CBOW word vectors in each message. The training matrix had shape **(4112, 50)** and the test matrix had shape **(1028, 50)**. Two test messages had no known vocabulary words and therefore received zero vectors.

### 6–7. Classifier results

All models used the same train/test split. Spam is treated as the positive class for precision, recall, and F1.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | False alarms |
|---|---:|---:|---:|---:|---:|
| Mean CBOW + Random Forest | 0.9796 | 0.9573 | 0.8750 | 0.9143 | 5 |
| Mean CBOW + Logistic Regression | 0.9514 | 0.7468 | 0.9219 | 0.8252 | 40 |
| TF-IDF + Logistic Regression | 0.9767 | 0.9000 | 0.9141 | 0.9070 | 13 |

Confusion matrices use the order `[[ham predicted ham, ham predicted spam], [spam predicted ham, spam predicted spam]]`.

**Mean CBOW + Logistic Regression:**

```text
[[860, 40],
 [ 10, 118]]
```

**TF-IDF + Logistic Regression:**

```text
[[887, 13],
 [ 11, 117]]
```

Random Forest with mean-CBOW had the highest accuracy and spam precision, and the fewest false alarms. Mean-CBOW with Logistic Regression caught the most spam but incorrectly flagged more ham messages. TF-IDF with Logistic Regression gave a strong balance between catching spam and avoiding false alarms.

### 8. Error analysis

Some missed spam messages were written in conversational or personal language, which made them resemble normal messages. Some still contained clues such as premium reply charges, promotional offers, URLs, or instructions to text STOP.

False alarms included a web address, formal business wording, a security warning, and unusual symbols. This suggests the model sometimes treats links, formal language, or unusual text patterns as spam even when the message is legitimate.

### 9. Word-order experiment

I compared “good morning friend” with “friend morning good”. The mean vectors were equal within floating-point tolerance (`np.allclose` returned `True`). This demonstrates that averaging word vectors does not preserve word order or sentence structure.

### 10. My own message predictions

The Random Forest model predicted:

| Message | Prediction |
|---|---|
| Hello friend how are you today | HAM |
| I will meet you tomorrow morning | HAM |
| Thank you for helping me with my work | HAM |
| Congratulations you have won a free prize call now | SPAM |
| URGENT claim your cash reward by texting STOP | SPAM |

These predictions are reasonable for these examples: ordinary personal messages were classified as ham, while prize and cash-reward messages were classified as spam. Five examples are only a small demonstration and do not prove general performance.

## Conclusion

For a phone spam filter, I would choose **TF-IDF + Logistic Regression** as a balanced option from these results. It caught 117 of 128 spam messages and made 13 false alarms. Mean-CBOW + Random Forest made fewer false alarms (5) and had higher precision, but missed more spam (16). The best choice depends on whether avoiding false alarms or catching as much spam as possible is more important. The test results are specific to this dataset and split, so they should be checked on more real messages before deployment.
