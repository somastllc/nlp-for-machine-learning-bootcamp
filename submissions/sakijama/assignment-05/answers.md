# Assignment 5 — Word Embeddings

## Part A — Research

### 1. Word embeddings and sparse TF-IDF

A **word embedding** represents a vocabulary word as a dense vector of learned numerical coordinates. Methods such as Word2Vec learn these coordinates from word usage in a corpus, so words that appear in related contexts can acquire similar representations [1, 3]. A **TF-IDF document vector**, by contrast, has a separate coordinate for each vocabulary term and records how strongly that term characterizes the document [4, 5].

| Property | Sparse TF-IDF document vector | Dense Word2Vec word vector |
|---|---|---|
| Represents | An entire text/document | One vocabulary word |
| Dimensions | Usually the number of selected vocabulary terms | A chosen number, such as 50 or 300 |
| Coordinate example | The column for `prize` is its TF-IDF weight in an SMS | The fifth coordinate of `prize` is a learned number, not a named feature |
| Typical values | Mostly zero | Usually many nonzero values |

A TF-IDF coordinate has a recognizable word attached to it, while an individual embedding coordinate generally has no fixed human-readable interpretation. Meaningful relationships arise from comparing complete word vectors, not interpreting one coordinate in isolation.

### 2. How Word2Vec learns: CBOW and skip-gram

Word2Vec learns from the words occurring around a target word. Its learning objective is **self-supervised**: input-target pairs come from the text itself, without requiring spam/ham annotations. Words that occur in overlapping contexts can develop related vectors [1, 2].

For the original sentence **“Students share useful notes after class”**, with the target `useful` and a two-word context window:

| Method | Input | Prediction target |
|---|---|---|
| **CBOW** | `students`, `share`, `notes`, `after` | `useful` |
| **Skip-gram** | `useful` | Each nearby word, such as `share` or `notes` |

CBOW combines surrounding information to predict the middle word; skip-gram learns by predicting surrounding words from the middle word. Both use context but reverse the prediction direction. Their vectors are not expected to be identical, especially with a small training corpus [1, 3].

### 3. Cosine similarity and surprising neighbors

**Cosine similarity** compares the direction of two nonzero vectors by dividing their dot product by the product of their Euclidean lengths [8]:

\[
\cos(\mathbf a,\mathbf b)=\frac{\mathbf a\cdot\mathbf b}{\|\mathbf a\|\|\mathbf b\|}
\]

Let **a = (1, 2)** and **b = (2, 1)**. Their dot product is `1×2 + 2×1 = 4`; each has length `√5`, so the cosine is `4 / (√5 × √5) = 0.8`. Higher similarity means that the vectors point in more similar directions; it is not a measured probability that the words have the same meaning.

Different or opposing words can be neighbors because they appear in similar contexts. For example, `hot` and `cold` can both occur before `weather`, `water`, or `day`. Word2Vec learns contextual association rather than a dictionary judgment that two words are synonyms [1, 4].

### 4. Word2Vec settings and vocabulary coverage

| Parameter | Meaning | Practical trade-off |
|---|---|---|
| `vector_size` | Number of coordinates in each word vector | More dimensions can express richer patterns but require more data and computation |
| `window` | Maximum context distance around a target word | Smaller windows emphasize local usage; larger windows include broader context |
| `min_count` | Minimum corpus frequency required to include a word | Higher thresholds reduce noise but exclude rare terms |
| `epochs` | Number of passes through the training corpus | More passes can help learning but cannot replace missing data |

Frequency and corpus size strongly affect vector quality. A frequent word is observed in many contexts, while a rare word may be excluded or have an unstable vector. Language matters too: Somali morphology and spelling variation can produce many word forms, and a model trained on a small English SMS corpus will not automatically provide good coverage for Somali text. Representative training data and an appropriate tokenizer are therefore essential [1, 3, 4].

### 5. Averaging word vectors into message vectors

For a message with *k* known word vectors, the simplest document representation is their coordinate-wise arithmetic mean:

\[
\mathbf m=\frac{1}{k}\sum_{i=1}^{k}\mathbf v_i.
\]

For an illustrative example, vectors **(2, 0)** and **(0, 4)** average to **(1, 2)**. Averaging supplies one fixed-size vector regardless of message length, but it loses word order, often weakens important rare words, and does not represent grammatical relationships. For instance, **“dogs chase cats”** and **“cats chase dogs”** contain the same words and therefore have identical simple mean vectors despite reversing who is chasing whom. Unknown words can be skipped; if no known words remain, an all-zero vector maintains the expected input shape but provides no lexical evidence to the classifier [3, 4].

### 6. Training-only fitting and a controlled representation comparison

Both Word2Vec and TF-IDF learn properties of their input corpus. Word2Vec learns vocabulary and contextual relationships, while TF-IDF learns vocabulary and document-frequency statistics. Including test messages in either fitting stage exposes information from the held-out set and creates **data leakage**, even if their labels are not supplied [3, 5, 6].

A controlled comparison should make one train/test split, fit both representations using **training text only**, and keep the downstream classifier and evaluation procedure identical. For example, compare **mean CBOW + balanced Logistic Regression** with **TF-IDF + balanced Logistic Regression**, using the same training labels, test messages, classifier settings, and metrics. That isolates the effect of the text representation more effectively than comparing Word2Vec + Random Forest directly against TF-IDF + Logistic Regression, where two components change together [5, 6].

### 7. Case study: Pre-trained word vectors for sentence classification

Kim (2014) evaluated sentence-classification models on several public datasets, including the **MR movie-review dataset** (10,662 short reviews with positive/negative labels) and the **SST-2** sentiment dataset. The experiment used **300-dimensional pre-trained Word2Vec vectors** from Google News as inputs to a convolutional neural network (CNN). It compared a CNN with randomly initialized embeddings (**CNN-rand**), fixed pre-trained vectors (**CNN-static**), and pre-trained vectors fine-tuned during classification (**CNN-non-static**) [7].

| Dataset | CNN-rand accuracy | CNN-static accuracy | CNN-non-static accuracy |
|---|---:|---:|---:|
| MR | 76.1% | 81.0% | 81.5% |
| SST-2 | 82.7% | 86.8% | 87.2% |

The results show that pre-trained word vectors improved these CNN models compared with random initialization. The paper also compared its models with earlier methods, including **Multinomial Naive Bayes and Naive Bayes–SVM with unigram/bigram features**. A limitation is that this study used a CNN and large externally trained embeddings, not locally trained mean Word2Vec vectors and a Random Forest; its performance gains therefore cannot be assumed to apply to an SMS spam filter. The results also differ by dataset and configuration [7].

---

## Part B — Practical

### Task 1 — Explore and split

The cleaned corpus contains **5,140 SMS messages: 4,498 ham and 642 spam**. An 80/20 stratified split with `random_state=7` produced **4,112 training** and **1,028 test** messages. Spam made up **12.50%** of training and **12.45%** of testing; stratification kept the label proportions nearly equal.

### Task 2 — Tokenization

The example message was `K:)all the best:)congrats...`, which became `['k', 'all', 'the', 'best', 'congrats']`. Lowercasing removes capitalization differences, and NLTK tokenization separates punctuation. Keeping tokens beginning with a word character discards punctuation-only tokens but retains ordinary words and many numbers.

### Task 3 — CBOW and skip-gram training

Both models used **50 dimensions**, **window=3**, **min_count=2**, **20 epochs**, **one worker**, and **seed=7**, differing only in `sg`. Each learned **3,524 words** in this run. The printed coordinates for `free` differ because CBOW and skip-gram learn with different prediction objectives.

### Task 4 — Neighbors and cosine similarity

CBOW placed `reply`, `claim`, `mins`, `86888`, and `nokia` among the nearest neighbors of `free`, which is consistent with promotional language in the SMS corpus. Skip-gram's nearest neighbors were different, including `bluetooth`, `camcorder`, and `sms`; the associations reflect surrounding usage rather than guaranteed synonymy. The observed cosine similarities were:

| Word pair | CBOW cosine | Skip-gram cosine |
|---|---:|---:|
| `good` / `great` | 0.8798 | 0.7049 |
| `free` / `win` | 0.8892 | 0.4762 |

**Manual CBOW cosine for `good` and `great`:**

```text
Dot product                     = 18.232595
Length of 'good'                = 4.957239
Length of 'great'               = 4.180622
Cosine = 18.232595 / (4.957239 × 4.180622)
       ≈ 0.879767
Model result                    ≈ 0.879767
Absolute difference             ≈ 0.000000029
```

### Task 5 — Message vectors

Averaging the known CBOW word vectors yielded matrices of shape **(4,112, 50)** for training and **(1,028, 50)** for testing. **Five** test messages had no known words and therefore received 50-dimensional zero vectors. Such messages cannot be distinguished by their actual words using this representation.

### Task 6 — Three classifiers

The three models were **mean CBOW + balanced Random Forest (200 trees)**, **mean CBOW + balanced Logistic Regression**, and **TF-IDF + balanced Logistic Regression**. All used the same stratified split, with vector representations fitted only to training messages. The TF-IDF representation included **30,789 features** in this run.

### Task 7 — Evaluation and representation comparison

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | False alarms |
|---|---:|---:|---:|---:|---:|
| 1. CBOW + Random Forest | 0.973 | 0.931 | 0.844 | 0.885 | 8 |
| 2. CBOW + Logistic Regression | 0.935 | 0.676 | 0.914 | 0.777 | 56 |
| 3. TF-IDF + Logistic Regression | 0.977 | 0.900 | 0.914 | 0.907 | 13 |

**Model 2 — CBOW + Logistic Regression confusion matrix**

| Actual / predicted | Spam | Ham |
|---|---:|---:|
| Spam | TP = 117 | FN = 11 |
| Ham | FP = 56 | TN = 844 |

**Model 3 — TF-IDF + Logistic Regression confusion matrix**

| Actual / predicted | Spam | Ham |
|---|---:|---:|
| Spam | TP = 117 | FN = 11 |
| Ham | FP = 13 | TN = 887 |

Switching from mean CBOW to TF-IDF while keeping balanced Logistic Regression fixed preserved spam recall (**0.914**) but reduced false alarms from **56 to 13** and raised spam F1 from **0.777 to 0.907**. On this corpus and split, the sparse TF-IDF representation worked better for this classifier than averaging locally trained word embeddings.

### Task 8 — Error analysis

The CBOW + Random Forest model missed **20 spam messages** and produced **8 false alarms**. Some missed spam resembled sports commentary or conversational invitations, while others contained unusual marketing abbreviations, ringtone offers, or short-code charges that were harder to capture through averaged word vectors. The five printed false alarms included informal jokes, short fragments, and symbol-heavy texts; the model had little conventional context in those messages, illustrating a weakness of the representation on unusual SMS content.

### Task 9 — Averaging and word order

The two messages were `free prize claim` and `claim prize free`. Their printed 50-dimensional mean vectors were identical, and `np.allclose()` returned **True**. Averaging can therefore hide differences in word order; a classifier receiving only this mean vector cannot distinguish these two sequences.

### Task 10 — Five new messages

| Intended label | Message | Predicted label |
|---|---|---|
| Spam | URGENT! Claim your free cash prize today. Call now! | **ham** |
| Spam | Congratulations! You won a reward. Reply WIN to collect it. | spam |
| Ham | Can you send me the homework after class? | ham |
| Ham | Are we meeting for lunch tomorrow afternoon? | ham |
| Ham | I will be home late; please save dinner for me. | ham |

The most surprising prediction was the first promotional SMS, which was classified as **ham** despite containing phrases such as `free cash prize` and `claim`. This mistake suggests that averaging locally learned vectors can dilute distinctive spam terms; the result is evidence about this fitted model, not a guarantee about all Word2Vec classifiers.

### Model choice for a phone spam filter

For a phone spam filter where incorrectly blocking legitimate messages is especially costly, I would provisionally choose **CBOW + Random Forest** among these three: its **8 false alarms** were lower than TF-IDF + Logistic Regression's **13**, and its spam precision was higher (**0.931** versus **0.900**). This choice comes with an important cost: it caught **108 of 128 spam messages**, compared with **117** for TF-IDF + Logistic Regression, and its spam F1 was lower (**0.885** versus **0.907**). If stronger spam detection is more important than avoiding false alarms, the TF-IDF model is preferable. A real phone filter would require independent validation, user review of filtered messages, and threshold testing before deployment.

---

## References

[1] Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. https://arxiv.org/abs/1301.3781

[2] Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality*. https://arxiv.org/abs/1310.4546

[3] Gensim developers. *Word2Vec: Word embeddings (documentation)*. https://radimrehurek.com/gensim/models/word2vec.html

[4] Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (3rd ed., online draft). Stanford University. https://web.stanford.edu/~jurafsky/slp3/

[5] scikit-learn developers. *TfidfVectorizer documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

[6] scikit-learn developers. *Common pitfalls and recommended practices: Data leakage*. https://scikit-learn.org/stable/common_pitfalls.html

[7] Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification*. Proceedings of EMNLP 2014, 1746–1751. Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1181

[8] scikit-learn developers. *cosine_similarity documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html
