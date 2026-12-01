# Assignment 5 – Word Embeddings

## Part A – Research

### 1. What is a word embedding?

A **word embedding** is a numerical representation of a word as a relatively short, dense vector of real numbers. The values are learned from text rather than being assigned one independent coordinate for every word. During training, words that occur in similar contexts can develop vectors that are close to one another in the embedding space.

A dense embedding and a sparse TF-IDF vector represent text differently:

| Feature | Dense word embedding | Sparse TF-IDF document vector |
|---|---|---|
| What it represents | A word's learned position in a continuous vector space | The importance of vocabulary terms in a particular document/message |
| Dimensions | Usually a small fixed number, such as 50 or 300 | One dimension for each vocabulary feature, potentially thousands |
| Values | Most coordinates are non-zero real numbers | Most coordinates are zero because a message uses only a small part of the vocabulary |
| Example coordinate | Coordinate 7 is one learned numerical component of the word `king`; it does not have a simple human-readable label | The coordinate for `prize` contains the TF-IDF weight of `prize` in this message |

For example, Word2Vec may represent `prize` using 50 learned values. A TF-IDF vector may have a coordinate for `prize`, another for `free`, and thousands of other vocabulary coordinates. TF-IDF makes the contribution of a particular term visible, while an embedding can place related words near each other even if they are not the same spelling. The embedding coordinates usually cannot be interpreted individually as clear concepts.

### 2. How Word2Vec learns from surrounding words

Word2Vec learns word vectors by using a prediction task based on nearby words. It scans a training corpus and uses a context window to create examples. The model adjusts its word vectors so that it becomes better at predicting the words that appear in the relevant context. The two common architectures are Continuous Bag of Words (CBOW) and skip-gram (Mikolov et al., 2013).

Consider this sentence I created:

> The customer received a free prize today.

Assume the target word is **prize** and the context window includes two words on either side.

- **CBOW:** The input is the surrounding context words `received`, `a`, `free`, and `today`. The prediction target is the centre word `prize`. In simple terms, CBOW asks: “Given these nearby words, which word belongs in the middle?”
- **Skip-gram:** The input is the centre word `prize`. The prediction targets are the surrounding words `received`, `a`, `free`, and `today`. It asks: “Given this word, which words are likely to appear around it?”

CBOW combines context information to predict a word. Skip-gram uses a word to predict its context. Both learn vectors from word-context relationships, but they reverse the direction of the prediction task.

### 3. Cosine similarity

**Cosine similarity** measures the angle between two non-zero vectors. It is calculated by dividing their dot product by the product of their lengths:

\[
\operatorname{cosine}(A,B)=\frac{A\cdot B}{\|A\|\|B\|}
\]

A value closer to 1 means the vectors point in a similar direction; a value near 0 means they are approximately perpendicular; and a value closer to -1 means they point in opposite directions.

Example using two short vectors:

\[
A=[1,2],\quad B=[2,1]
\]

\[
A\cdot B=(1\times2)+(2\times1)=4
\]

\[
\|A\|=\sqrt{1^2+2^2}=\sqrt5,\quad
\|B\|=\sqrt{2^2+1^2}=\sqrt5
\]

\[
\operatorname{cosine}(A,B)=\frac{4}{\sqrt5\times\sqrt5}=\frac45=0.8
\]

Words with different meanings can become nearest neighbours because Word2Vec learns from context, not from a dictionary definition. For example, `doctor` and `hospital` may occur in similar surrounding contexts, so their vectors can be close even though one is a person and the other is a place. Similarity therefore indicates related usage patterns, not necessarily identical meanings or synonyms. A word can also have different meanings in different contexts, but standard Word2Vec assigns it one static vector.

### 4. Word2Vec parameters and useful vocabulary

| Parameter | Meaning | Effect |
|---|---|---|
| `vector_size` | Number of dimensions in each word vector | Larger vectors can represent more relationships but require more data, memory, and computation |
| `window` | Maximum context distance around a target word | A smaller window emphasizes nearby context; a larger window includes broader context |
| `min_count` | Minimum frequency required for a word to enter the vocabulary | Rare words below this count are ignored |
| `epochs` | Number of passes over the training corpus | More epochs provide more training updates, but too many can overfit a small corpus or waste time |

Corpus size matters because Word2Vec needs repeated word-context examples to learn stable vectors. A large and varied corpus normally provides more evidence about how words are used. Frequent words receive more training examples, while rare words may have unreliable vectors or be removed by `min_count`. However, frequency alone does not guarantee a useful representation: very common words may carry little information for a particular classification task.

Language also matters. Different languages have different spelling systems, word forms, morphology, token boundaries, and amounts of available digital text. A tokenizer that works for English may not correctly split Somali or another language. A small corpus may not contain enough examples of less common words, dialects, slang, or spelling variations. Consequently, the learned vectors reflect the language and topics represented in the training corpus; they should not automatically be assumed to work equally well for every language or domain.

### 5. Averaging word vectors into a message vector

To create one vector for an SMS, first find the words that exist in the Word2Vec vocabulary. Then add their vectors and divide by the number of known words:

\[
\mathbf{m}=\frac{1}{n}\sum_{i=1}^{n}\mathbf{w_i}
\]

For example, suppose the known word vectors in `free prize today` are:

\[
free=[1,0],\quad prize=[0,2],\quad today=[2,1]
\]

The mean message vector is:

\[
\mathbf{m}=([1,0]+[0,2]+[2,1])/3=[1,1]
\]

Averaging is simple and produces a fixed-size vector regardless of message length. However, it loses word order and much of the structure of the message. The messages `free prize today` and `today prize free` receive the same mean vector if they contain the same known words. Averaging can also weaken the effect of a critical word because every word contributes to the same mean. It does not directly represent negation or phrase order, for example the difference between `not approved` and `approved`.

If a message has no known words, there is nothing to average. In this practical, the script assigns a zero vector of the required embedding size (50). It also counts how many test messages receive this fallback. A production system could additionally flag these messages for a fallback text representation or manual review.

### 6. Fitting Word2Vec and TF-IDF without data leakage

The train/test split must happen before fitting text representations. Word2Vec should learn its vocabulary and word-context relationships from the training messages only. TF-IDF should also learn its vocabulary and inverse-document-frequency values from the training messages only. The test messages must be transformed using the fitted training representation, not used to learn it.

If test text is used during fitting, information from the evaluation set influences the representation. This is a form of data leakage and can make the test score less trustworthy because the model has indirectly seen information about the held-out data.

To measure the effect of changing the representation, keep the split, labels, classifier type, classifier parameters, and evaluation metrics the same. For example, fit one Logistic Regression classifier on mean Word2Vec message vectors and another Logistic Regression classifier on TF-IDF features. Compare accuracy, spam precision, spam recall, spam F1, and false alarms on exactly the same test messages. In this assignment, both Logistic Regression models use `class_weight="balanced"` and `random_state=7`; the TF-IDF model uses English stop words and unigrams plus bigrams. The representation is the main planned difference, although the two representations still have different feature dimensions and learning procedures.

### 7. Case study: word embeddings for SMS spam classification

Ababneh and Bani Younes (2026) studied the effect of text feature extraction on SMS spam detection. They used the UCI SMS Spam Collection as the in-domain training/evaluation benchmark and also tested generalization on a merged unseen dataset assembled from other SMS sources. The UCI dataset contains 5,574 English messages labelled as ham or spam. Their comparison included classical TF-IDF features, static GloVe word embeddings, and more advanced contextual representations. They tested several traditional classifiers, including Random Forest, Support Vector Machine, K-Nearest Neighbours, and Logistic Regression.

For the static embedding experiment, the researchers used pre-trained GloVe vectors with dimensions of 50, 100, 200, and 300. On the UCI dataset, GloVe with Random Forest reached approximately 98–99% accuracy at 200 and 300 dimensions. Their summary table reports the best GloVe configuration as 300 dimensions with KNN, with 95% accuracy, 81% precision, 87% recall, and 84% F1. On the merged unseen dataset, GloVe-based models showed better generalization than TF-IDF in recall and F1, although accuracy was lower, around 70–77% for the best Logistic Regression and SVM configurations. The study also found that contextual and retrieval-oriented embeddings performed better overall, especially on unseen data.

One limitation is that the study compares several representation methods alongside different classifier choices and configurations. Therefore, the best reported score for each representation does not isolate the effect of the representation alone. Also, the external merged dataset has a different source and distribution from the UCI benchmark, so the out-of-domain results measure both representation quality and domain shift. This case study is useful because it demonstrates why a high in-domain score does not guarantee performance on new spam patterns.

**References**

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781. https://arxiv.org/abs/1301.3781
2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G. S., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality*. Advances in Neural Information Processing Systems 26. https://papers.nips.cc/paper/5021-distributed-representations-of-words-and-phrases-and-their-compositionality
3. Jurafsky, D., & Martin, J. H. (2026 draft). *Speech and Language Processing*, Chapter 5: Embeddings. https://www.web.stanford.edu/~jurafsky/slp3/5.pdf
4. Ababneh, A., & Bani Younes, M. (2026). ML-Based SMS Messaging Spam Detection: Impacts of Text Feature Extraction Techniques. *Journal of Cybersecurity and Privacy, 6*(4), 125. https://doi.org/10.3390/jcp6040125

