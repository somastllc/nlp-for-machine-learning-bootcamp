# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Word embeddings and sparse TF-IDF vectors

A **word embedding** is a learned numerical representation of a word. It places a word in a dense, fixed-length vector space. Words that occur in similar surrounding contexts often receive vectors pointing in similar directions. The coordinates are learned from the training corpus; an individual coordinate usually does not have a simple human-readable meaning such as “positive” or “negative.”

A **TF-IDF document vector** is different. It represents a whole document or message using a sparse vector whose positions correspond to terms in a vocabulary. Most entries are zero because a short message contains only a small part of the vocabulary. TF-IDF gives greater importance to terms that occur in a document but are less common across the collection.

| Feature | Dense word embedding | Sparse TF-IDF document vector |
|---|---|---|
| Main unit | A word | A complete message/document |
| Shape | Fixed number of coordinates per word, such as 50 | One coordinate for each vocabulary term |
| Typical values | Most coordinates are non-zero | Most coordinates are zero |
| Example coordinate | Coordinate 1 of the learned vector for `free` is a learned numeric value; it is not normally a named feature | The `free` coordinate is the TF-IDF weight of the word `free` in that particular message |

For example, a 50-dimensional Word2Vec model represents each known word with 50 learned numbers. A TF-IDF model with a vocabulary of 30,789 terms represents each SMS with up to 30,789 term positions, most of which are zero. TF-IDF keeps direct information about which terms appear in a message, whereas an embedding learns relationships from the contexts in which words occur.

### 2. How Word2Vec learns from surrounding words

Word2Vec learns word representations by training a neural model to predict words from nearby words, or nearby words from a target word. A **context window** determines how many positions around a word are considered. The training targets are taken from the text itself, so Word2Vec can learn from an unlabelled corpus. This is commonly described as self-supervised learning.

Consider this original sentence:

> Please send your free voucher today.

Assume a context window of two and focus on the target word `free`.

- **CBOW (Continuous Bag of Words):** the input is the surrounding context words `send`, `your`, `voucher`, and `today`; the model tries to predict the missing target word `free`.
- **Skip-gram:** the input is the target word `free`; the model tries to predict nearby words such as `your` and `voucher` (and, within the selected window, the other surrounding words).

The two methods learn from the same type of contextual evidence but reverse the prediction direction. In Gensim, `sg=0` selects CBOW and `sg=1` selects skip-gram. Because words appearing in similar contexts receive related training signals, their learned vectors can become close in the vector space.

### 3. Cosine similarity

**Cosine similarity** measures the angle between two non-zero vectors. It is calculated by dividing their dot product by the product of their Euclidean lengths:

\[
\operatorname{cosine}(A,B)=\frac{A\cdot B}{\|A\|\|B\|}
\]

A value near 1 means that the vectors point in similar directions; 0 means they are perpendicular; and a value near -1 means they point in opposite directions.

**Worked calculation**

Let \(A=(1,2)\) and \(B=(2,4)\).

- Dot product: \(A\cdot B=(1\times2)+(2\times4)=10\)
- Length of \(A\): \(\sqrt{1^2+2^2}=\sqrt5\)
- Length of \(B\): \(\sqrt{2^2+4^2}=\sqrt{20}\)
- Cosine similarity: \(10/(\sqrt5\times\sqrt{20})=10/10=1\)

The two vectors point in exactly the same direction, so their cosine similarity is 1.

Words with different dictionary meanings can still become nearest neighbours because Word2Vec learns from usage, not from a dictionary definition. For example, words that often occur in the same SMS promotions, instructions, or personal conversations may have similar context patterns. Nearest neighbours can therefore include words that are associated by topic or situation rather than exact synonyms. A word can also have several meanings, but a basic Word2Vec model normally learns one vector for that word, combining evidence from all its uses in the corpus.

### 4. Word2Vec training settings and useful vocabulary

| Setting | Value in this assignment | What it controls |
|---|---:|---|
| `vector_size` | 50 | Number of coordinates in each word vector |
| `window` | 3 | Maximum context distance around a target word |
| `min_count` | 2 | Words appearing fewer times than this are ignored |
| `epochs` | 20 | Number of passes over the training sentences |

A larger `vector_size` allows the model to represent more patterns, but it also increases the number of parameters and the amount of data needed. A wider `window` includes more distant context and may emphasize broader topic relationships, while a smaller window focuses more on nearby context. A higher `min_count` removes rare terms and reduces vocabulary size, but words that might be useful for a particular task can be lost. More epochs give the model more training passes, although too many passes on a small corpus can encourage it to fit the training data too closely.

Corpus size and word frequency matter because Word2Vec learns from repeated context examples. A frequent word normally has more evidence from which to learn a stable vector. Rare words may not have enough examples; with `min_count=2`, a word seen only once is excluded. The language also matters. Different languages have different word forms, spelling conventions, token boundaries, morphology, and scripts. An unsuitable tokenizer can split words incorrectly or treat different forms as unrelated. A small collection of short SMS messages is useful for this exercise, but it cannot provide the same broad range of contexts as a much larger general-language corpus.

### 5. Averaging word vectors into a message vector

A message can contain a different number of words from another message, but a classifier needs a fixed number of input features. One simple approach is to retrieve the vector for every known word and calculate the coordinate-wise mean:

\[
\mathbf{m}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{w}_i
\]

Here, \(\mathbf{w}_i\) is a known word vector and \(N\) is the number of known word occurrences in the message.

For a small example, suppose:

- `nice` has vector \((1,0)\)
- `service` has vector \((0,2)\)

The mean message vector for “nice service” is:

\[
((1+0)/2,\ (0+2)/2)=(0.5,1)
\]

Averaging gives one fixed-size vector, but it loses word order. “nice service” and “service nice” produce the same mean when they contain the same words. It can also lose the effect of negation: “good” and “not good” may have similar averages if the contribution of `not` does not adequately represent the change in meaning. Every word occurrence contributes to the mean, so an important word can be diluted by other words.

This assignment skips tokens that are not in the Word2Vec vocabulary. If a message has no known words, the script uses an all-zero vector of length 50. This keeps the matrix shape consistent, although the zero vector contains no useful word information. A production system could also add a separate feature indicating that no known tokens were found.

### 6. Why both representations must be fitted on training text

Word2Vec and TF-IDF should be fitted using the training messages only. Word2Vec learns its vocabulary and word-context relationships from the text it receives. TF-IDF learns its vocabulary and inverse-document-frequency weights from the documents it receives. If test messages are included during fitting, information about the held-out data influences the representation before evaluation. This is a form of data leakage and can make the test result less independent.

A fair representation comparison uses one fixed, stratified train/test split and then fits each representation on the training portion only. To isolate the effect of the representation, the classifier should be kept the same. In this assignment, Model 2 and Model 3 both use balanced Logistic Regression with `max_iter=1000` and `random_state=7`; Model 2 receives mean CBOW vectors, while Model 3 receives TF-IDF features. Their performance can therefore be compared to see how changing the representation affects the same classifier. The separate Random Forest model is useful as another practical option, but comparing it with Logistic Regression changes both the representation and the classifier.

### 7. Case study: Word2Vec for SMS spam classification

Ballı and Karasoy (2019) studied a content-based SMS classification application using Word2Vec-based feature extraction. They used the SMS Spam Collection dataset, reporting 5,574 messages: 4,827 ham and 747 spam. Their approach first prepared the messages and identified structural properties such as message length, uppercase-letter frequency, URL presence, emoji use, and a spam-message word score. They trained a Word2Vec model with Gensim and represented messages using two aggregate features based on the distances of message words to spam-related and ham-related words. They also tested versions that included the structural features.

The authors compared Random Forest, multilayer perceptron (MLP), support vector machine (SVM), Logistic Regression, and Naive Bayes. With Word2Vec-only features, the reported Random Forest accuracy was 99.1029% and the MLP accuracy was 99.6411%. With structural features added to Word2Vec, Random Forest reached 99.6411% accuracy. The article also lists earlier SMS Spam Collection results, including an SVM result of 97.5%, as comparison context.

One limitation is that this is not a fully controlled comparison against a TF-IDF baseline using the exact same split and preprocessing. The researchers also add hand-designed message-structure features, so the reported improvement cannot be attributed to Word2Vec alone. Their split and feature-engineering procedure also differ from the settings in this assignment. The study is useful as an example of combining word embeddings with message-level features, but its reported accuracy should not be treated as a result that every SMS dataset or model will reproduce.

---

## Part B – Practical

### Dataset and experiment setup

The uploaded raw CSV contained 5,582 rows with the columns `label` and `text`. Cleaning removed missing text and labels, normalized label spelling and case, decoded HTML entities, normalized whitespace, and removed duplicate messages. The resulting cleaned file contained **5,140 unique SMS messages**: **4,498 ham** and **642 spam**.

The assignment's required split was used throughout: `test_size=0.2`, `random_state=7`, and stratification on the label. There were 4,112 training messages and 1,028 test messages. The training set contained 514 spam messages (12.50%), while the test set contained 128 spam messages (12.45%). Stratification preserves approximately the same class proportions in both subsets.

### Task 1 – Explore and split

The cleaned dataset contains 5,140 messages: 4,498 ham and 642 spam. The split produced 4,112 training messages and 1,028 test messages. The spam shares were 12.50% in training and 12.45% in testing. These proportions are close because stratification keeps the class balance similar when dividing the data.

### Task 2 – Tokenize

The script uses NLTK's `word_tokenize()` after converting each SMS to lowercase. It then keeps tokens that begin with a letter, digit, or underscore. For example, `Claim your FREE prize now!` becomes `['claim', 'your', 'free', 'prize', 'now']`. Lowercasing treats different capitalizations as the same form, and the filtering rule removes punctuation tokens such as `!`.

### Task 3 – Train CBOW and skip-gram

Both Word2Vec models were fitted on the same training tokens with `vector_size=50`, `window=3`, `min_count=2`, `epochs=20`, `workers=1`, and `seed=7`. CBOW used `sg=0`; skip-gram used `sg=1`. Both models learned a vocabulary of 3,524 words. For the word `free`, the first five CBOW coordinates were approximately `[1.0359, -0.2643, -0.9896, 0.1587, -0.8365]`; the first five skip-gram coordinates were approximately `[0.7443, 0.1401, 0.0843, -0.5011, -0.6105]`.

### Task 4 – Inspect the embeddings

For `free`, CBOW's nearest neighbours included `reply`, `claim`, `mins`, `86888`, and `nokia`. Skip-gram's nearest neighbours included `bluetooth`, `camcorder`, `sms`, `unlimited`, and `1st`. These are corpus-specific associations rather than dictionary definitions.

The two word pairs produced the following cosine similarities:

| Word pair | CBOW | Skip-gram |
|---|---:|---:|
| `good` and `great` | 0.879767 | 0.704941 |
| `free` and `win` | 0.889196 | 0.476222 |

For the CBOW pair `good` and `great`, the dot product was 18.23259544, and the vector lengths were 4.95723915 and 4.18062210. Therefore, cosine similarity was `18.23259544 / (4.95723915 × 4.18062210) = 0.87976709`. Gensim returned 0.87976712, so the manual calculation matches to rounding precision.

### Task 5 – Build message vectors

The script averaged the known CBOW word vectors for each SMS. The training matrix had shape **(4112, 50)** and the test matrix had shape **(1028, 50)**. Five test messages contained no tokens known to the CBOW vocabulary, so they received all-zero 50-dimensional vectors.

### Task 6 – Train three models

Three classifiers were trained using the same train/test messages. Model 1 used mean CBOW vectors with a balanced Random Forest containing 200 trees. Model 2 used mean CBOW vectors with balanced Logistic Regression (`max_iter=1000`). Model 3 used TF-IDF with English stop words and unigram/bigram features, followed by the same balanced Logistic Regression settings. Each representation was fitted on training data only.

### Task 7 – Evaluate and compare

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | False alarms |
|---|---:|---:|---:|---:|---:|
| Mean CBOW + Random Forest | 0.9728 | 0.9310 | 0.8438 | 0.8852 | 8 |
| Mean CBOW + Logistic Regression | 0.9348 | 0.6763 | 0.9141 | 0.7774 | 56 |
| TF-IDF + Logistic Regression | **0.9767** | 0.9000 | 0.9141 | **0.9070** | 13 |

**Model 2 confusion matrix** (rows are actual classes; columns are predictions):

| Actual / Predicted | Predicted ham | Predicted spam |
|---|---:|---:|
| Actual ham | 844 | 56 |
| Actual spam | 11 | 117 |

**Model 3 confusion matrix:**

| Actual / Predicted | Predicted ham | Predicted spam |
|---|---:|---:|
| Actual ham | 887 | 13 |
| Actual spam | 11 | 117 |

When Logistic Regression was kept fixed and the representation changed from mean CBOW to TF-IDF, spam recall remained 0.9141, but precision increased from 0.6763 to 0.9000 and F1 increased from 0.7774 to 0.9070. False alarms fell from 56 to 13. In this experiment, TF-IDF gave Logistic Regression a much better precision/false-alarm trade-off while maintaining the same spam recall.

### Task 8 – Analyze mistakes

Model 1 missed 20 spam messages and produced 8 false alarms. Among the missed spam examples were promotional messages, a ringtone message, a sports update, and a message written in a conversational style. The examples suggest that spam can be difficult to identify when its wording resembles ordinary conversation or does not use common prize-related terms. One source message contained explicit adult wording and has been redacted in the output file.

The false alarms included very short or unusual messages, an emoticon, a playful number-selection message, and an instruction-like message. These examples suggest that the model can sometimes treat unusual wording or message patterns as spam even when the actual message is legitimate.

### Task 9 – Inspect the effect of averaging

The two messages were `free prize claim now` and `now claim prize free`. They contain the same known words in a different order. The script printed both 50-dimensional mean vectors and `np.allclose()` returned **True**. This shows that simple averaging represents the words present but does not preserve their order. A classifier using only these averages cannot distinguish two messages solely because the same words have been rearranged.

### Task 10 – Predict new messages

Model 1 predicted the three promotional examples as spam and the two ordinary personal examples as ham:

| New message (short description) | Model 1 prediction |
|---|---|
| Won a free cash prize; claim now | spam |
| Claim a free reward today | spam |
| Call now for a special bonus | spam |
| Meeting at the library after class | ham |
| Bring a notebook tomorrow | ham |

The third message was the most surprising because it did not use the most obvious `free prize` wording, but the model still classified it as spam. This illustrates that the classifier uses combinations of learned word patterns, not only one keyword. These are predictions on five hand-written examples, not a separate statistical evaluation.

### Model choice for a phone's spam filter

For this experiment, I would choose **Model 3, TF-IDF with balanced Logistic Regression**. It achieved the highest accuracy (0.9767) and spam F1 (0.9070), with spam recall of 0.9141. It caught 117 of the 128 spam messages and missed 11, while incorrectly flagging 13 ham messages. Model 1 had fewer false alarms (8), but it missed 20 spam messages and had lower spam recall (0.8438). Model 2 had the same spam recall as Model 3 but produced 56 false alarms and much lower precision. A phone filter should avoid hiding legitimate personal messages, so false alarms matter; missed spam also matters because unwanted messages can still reach the inbox. Model 3 offers the strongest overall balance in these results. In a real phone, suspicious messages should be placed in a recoverable spam folder rather than permanently deleted.

---

## References

1. Ballı, S., & Karasoy, O. (2019). Development of content-based SMS classification application by using Word2Vec-based feature extraction. *IET Software, 13*(4), 295–304. https://doi.org/10.1049/iet-sen.2018.5046
2. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. International Conference on Learning Representations. https://arxiv.org/abs/1301.3781
3. Řehůřek, R., & Sojka, P. (2010). *Software Framework for Topic Modelling with Large Corpora*. Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks. Gensim documentation: https://radimrehurek.com/gensim/models/word2vec.html
4. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media. NLTK word-tokenizer documentation: https://www.nltk.org/api/nltk.tokenize.word_tokenize.html
5. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. https://nlp.stanford.edu/IR-book/
6. scikit-learn developers. (n.d.). *TfidfVectorizer*. scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
7. Google for Developers. (n.d.). *Measuring similarity from embeddings*. https://developers.google.com/machine-learning/clustering/dnn-clustering/supervised-similarity
