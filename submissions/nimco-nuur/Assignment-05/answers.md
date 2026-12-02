
# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Define a Word Embedding

A **word embedding** is a numerical representation of a word as a vector of real numbers. It allows computers to process words mathematically and learn relationships between words based on their surrounding contexts. Words that appear in similar contexts can have similar vector representations.

A **dense word embedding**, such as Word2Vec, represents each word using a relatively small number of learned numerical values. For example, when `vector_size=50`, each word is represented by 50 coordinates. These coordinates are learned during training, and each coordinate does not normally have an individual human-readable meaning.

In contrast, a **sparse TF-IDF document vector** represents a document using a vocabulary of terms. Each coordinate corresponds to a specific vocabulary term, and its value indicates how important that term is in the document relative to the collection of documents. Most coordinates are zero because a document contains only a small portion of the entire vocabulary.

| Feature | Dense Word Embedding | Sparse TF-IDF Document Vector |
|---|---|---|
| Representation | Dense numerical vector | Sparse numerical vector |
| Coordinates | Learned numerical features | Individual vocabulary terms |
| Example | A word represented by 50 numbers | A document represented by thousands of vocabulary columns |
| Nonzero values | Usually all coordinates | Usually only a few coordinates |
| Main purpose | Capture relationships between words | Measure the importance of terms in documents |

**Example:** In Word2Vec, the word `free` might have a vector such as `[0.25, 0.81, 0.42, 0.63, ...]`. Each coordinate represents a learned numerical feature. In TF-IDF, a document containing the word `free` may have a nonzero value in the coordinate assigned to `free`, representing its TF-IDF weight.

Therefore, Word2Vec focuses on learning word representations from context, while TF-IDF focuses on measuring the importance of words in documents.

---

### 2. Explain How Word2Vec Learns from Surrounding Words

Word2Vec is a machine learning technique that learns numerical word representations by predicting words based on their surrounding context. It uses the distributional hypothesis, which suggests that words appearing in similar contexts tend to have related meanings or uses.

Word2Vec has two main architectures: Continuous Bag of Words (CBOW) and Skip-gram.

**Continuous Bag of Words (CBOW)**

CBOW predicts a target word using the surrounding words as input. It combines the context words to predict the missing center word.

**Skip-gram**

Skip-gram works in the opposite direction. It takes the center word as input and predicts the surrounding context words.

**Example sentence:**

"The student reads an interesting book."

Assume that the target word is `interesting` and the context window contains two words on each side.

| Method | Input | Prediction Target |
|---|---|---|
| CBOW | `student`, `reads`, `an`, `book` | `interesting` |
| Skip-gram | `interesting` | `student`, `reads`, `an`, `book` |

During training, Word2Vec adjusts its internal numerical parameters to improve its word predictions. Words that frequently appear in similar contexts can develop similar vector representations.

The two architectures therefore learn word relationships using different prediction directions. CBOW predicts a word from its context, while Skip-gram predicts the context from a word.

**Conclusion:** Both methods learn from the surrounding words, but they use different training objectives to produce word embeddings.

---

### 3. Define Cosine Similarity

**Cosine similarity** is a mathematical measure used to calculate how similar two nonzero vectors are by comparing the angle between them. It is commonly used in NLP to measure the similarity between word embeddings.

The formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- \(A\cdot B\) is the dot product of the two vectors.
- \(\|A\|\) is the length (magnitude) of vector A.
- \(\|B\|\) is the length (magnitude) of vector B.

The similarity score generally ranges from -1 to 1:

| Score | Meaning |
|---|---|
| 1 | Same direction; maximum similarity |
| 0 | Perpendicular vectors; no directional similarity |
| -1 | Opposite directions |

**Worked Example**

Consider two vectors:

\[
A=(1,2), \quad B=(2,4)
\]

**Step 1: Calculate the dot product.**

\[
A\cdot B=(1\times2)+(2\times4)
\]

\[
=2+8=10
\]

**Step 2: Calculate the magnitude of A.**

\[
\|A\|=\sqrt{1^2+2^2}
=\sqrt{5}
\]

**Step 3: Calculate the magnitude of B.**

\[
\|B\|=\sqrt{2^2+4^2}
=\sqrt{20}
\]

**Step 4: Apply the formula.**

\[
\text{Cosine Similarity}=
\frac{10}{\sqrt{5}\times\sqrt{20}}
\]

\[
=\frac{10}{\sqrt{100}}
=\frac{10}{10}=1
\]

Therefore, the cosine similarity is **1**, meaning that the two vectors point in exactly the same direction.

**Why can words with different meanings become nearest neighbors?**

Word2Vec learns relationships from surrounding contexts, not only from dictionary definitions. Therefore, two words do not need to be synonyms to have similar vectors.

For example, in promotional SMS messages, the words `free` and `win` may frequently appear near words such as `prize`, `claim`, and `offer`. As a result, their vectors may become similar even though they have different meanings.

This shows that Word2Vec can capture contextual associations, not just synonyms.

**Conclusion:** Cosine similarity helps identify words with similar vector directions. However, a high similarity score does not always mean that two words have exactly the same meaning.

---

### 4. Explain Word2Vec Parameters

Word2Vec has several important parameters that control how word embeddings are learned during training.

| Parameter | Meaning | Project Value |
|---|---|---:|
| `vector_size` | Determines the number of numerical coordinates in each word vector. | 50 |
| `window` | Determines the maximum distance between a target word and surrounding context words. | 3 |
| `min_count` | Sets the minimum number of times a word must appear to be included in the vocabulary. | 2 |
| `epochs` | Determines how many times the model processes the entire training corpus. | 20 |

**1. vector_size**

The `vector_size` parameter controls the dimensionality of each word vector. For example, `vector_size=50` means that every known word is represented by 50 numerical coordinates.

A larger vector size can capture more information, but it also requires more memory and training time.

**2. window**

The `window` parameter controls how many surrounding word positions are considered when learning context relationships.

For example, with `window=3`, Word2Vec can examine up to three words before and three words after a target word.

**3. min_count**

The `min_count` parameter determines the minimum frequency required for a word to enter the vocabulary.

For example, with `min_count=2`, a word must appear at least twice in the training corpus to receive a vector. Words appearing only once are excluded.

**4. epochs**

The `epochs` parameter determines how many complete passes the model makes over the training data.

For example, `epochs=20` means the model processes the training examples 20 times to learn its word representations.

**How Corpus Size, Word Frequency, and Language Affect Word Vectors**

- **Corpus size:** A larger corpus provides more examples of how words are used in different contexts. This can help the model learn more useful and reliable vectors.
- **Word frequency:** Frequently occurring words have more training examples. Rare words may not receive enough contextual information to develop reliable vectors. If a word appears fewer times than `min_count`, it will not receive a vector.
- **Language:** Different languages have different vocabulary structures, grammar rules, and word forms. Languages with rich morphology may contain many variations of the same basic word. Tokenization and preprocessing can therefore affect vocabulary coverage and embedding quality.

For example, the English words `play`, `plays`, and `playing` may be treated as separate tokens unless additional preprocessing is applied.

**Conclusion:** The quality of Word2Vec embeddings depends on appropriate parameter settings and the amount, frequency, and language characteristics of the training text.

---

### 5. Explain How to Average Word Vectors

Word2Vec produces a separate vector for each known word. However, a machine learning classifier needs one fixed-size numerical representation for each SMS message.

One solution is to average all the known word vectors in a message to produce a single message vector.

The formula is:

\[
\text{Message Vector}=
\frac{v_1+v_2+\cdots+v_n}{n}
\]

Where:

- \(v_1,v_2,\ldots,v_n\) are the word vectors.
- \(n\) is the number of known word vectors.

**Example**

Suppose we have two word vectors:

\[
v_{\text{good}}=(2,0,4)
\]

\[
v_{\text{great}}=(0,2,2)
\]

Their average is:

\[
\frac{(2,0,4)+(0,2,2)}{2}
\]

\[
=\frac{(2,2,6)}{2}
\]

\[
=(1,1,3)
\]

Therefore, the resulting message vector is:

\[
(1,1,3)
\]

**What Information Does Averaging Lose?**

Averaging loses word order because it treats the message as an unordered collection of word vectors.

For example:

- Message 1: `good not bad`
- Message 2: `bad not good`

Both messages contain the same words. Therefore, averaging their word vectors produces the same message vector, even though word order can affect interpretation.

Averaging can also dilute the contribution of important words. For example, a strong spam-related word may have less influence when combined with many ordinary words.

**How to Handle Messages with No Known Words**

Sometimes all the words in a message are absent from the Word2Vec vocabulary. This is called an out-of-vocabulary problem.

In this situation, I would return a zero vector with the same dimensionality as the Word2Vec embeddings.

For example, if `vector_size=50`, the message would receive a vector containing 50 zeros.

This keeps the input dimensions consistent for the classifier. However, the zero vector contains no useful word information, so the prediction may be less reliable.

**Conclusion:** Averaging provides a simple way to convert messages of different lengths into fixed-size vectors, but it loses word order and some important contextual information.

---

### 6. Why Should Word2Vec and TF-IDF Be Fitted on Training Text?

Word2Vec and TF-IDF should both be fitted using training text only to prevent **data leakage**.

Data leakage occurs when information from the test dataset influences the model during training. This can make evaluation results appear better than the model's actual performance on unseen data.

**Why Fit Word2Vec on Training Text Only?**

Word2Vec learns word representations from the surrounding words in its training corpus. If test messages are included, their vocabulary and word relationships can influence the learned embeddings.

Therefore, Word2Vec should be trained using only the training messages. The same fitted word vectors should then be used to transform both training and test messages.

**Why Fit TF-IDF on Training Text Only?**

TF-IDF learns its vocabulary and document-frequency statistics from the documents used during fitting.

If the test messages are included during fitting, information about the test vocabulary and term frequencies can influence the representation.

Therefore, the correct process is:

1. Fit TF-IDF using the training text.
2. Transform the training text.
3. Transform the test text using the same fitted vectorizer.

**How to Design a Fair Comparison**

To measure the effect of changing the text representation while keeping the classifier fixed, I would use the same training and test split and the same classification algorithm for both representations.

For example:

| Experiment | Text Representation | Classifier |
|---|---|---|
| Model A | Mean Word2Vec CBOW vectors | Logistic Regression |
| Model B | TF-IDF | Logistic Regression |

Both models should use:

- The same training messages.
- The same test messages.
- The same labels.
- The same Logistic Regression settings.
- The same evaluation metrics.

For this assignment, `class_weight="balanced"` and `random_state=7` should be used for both Logistic Regression models.

The results can then be compared using accuracy, spam precision, spam recall, spam F1, and false alarms.

If the results are different, the difference provides evidence about how the two text representations perform with the same classifier and evaluation data.

**Conclusion:** Fitting representations on training data only prevents data leakage, while keeping the classifier fixed provides a fairer comparison of TF-IDF and Word2Vec representations.

---

### 7. Case Study: Word Embeddings for Sentiment Classification

**Research Paper:**

Michel, P., Ravichander, A., and Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.*

**Dataset**

The researchers used the IMDb Movie Reviews Dataset for document-level binary sentiment classification. The task was to classify movie reviews as positive or negative.

**Embedding Method**

The researchers used pretrained Word2Vec embeddings trained on the Google News dataset. They represented each document by averaging the word vectors belonging to that document. This representation was called Average Word2Vec (Aw2v).

They also investigated Persistent Homology (PH), a method for representing the geometric structure of word vectors within documents.

**Baseline and Experimental Comparison**

The researchers compared several approaches, including average Word2Vec representations, Persistent Homology representations, their combination, and a Paragraph Vector approach.

The reported IMDb accuracy results were:

| Model | Accuracy |
|---|---:|
| Paragraph Vector | 92.58% |
| Persistent Homology + Logistic Regression | 53.16% |
| Average Word2Vec + Logistic Regression | 82.94% |
| Average Word2Vec + Persistent Homology + Logistic Regression | 83.08% |

**Results and Interpretation**

Average Word2Vec with Logistic Regression achieved 82.94% accuracy, showing that averaged word embeddings can provide useful information for sentiment classification.

The combination of Average Word2Vec and Persistent Homology achieved 83.08%, which was only a small improvement over Average Word2Vec alone.

The Paragraph Vector approach achieved the highest reported accuracy of 92.58%. Persistent Homology alone performed poorly, with an accuracy of 53.16%.

These results suggest that averaged word embeddings can be useful for document classification, but adding more complex document representations does not necessarily improve performance.

**One Limitation of the Comparison**

One limitation is that the study focused on movie-review sentiment classification rather than SMS spam detection. Movie reviews are generally longer and contain different language patterns from short SMS messages. Therefore, the results cannot automatically be applied to spam classification.

Additionally, the Paragraph Vector result is a comparison with a different document representation approach, rather than a fully controlled comparison using the same classifier and experimental settings.

**Conclusion**

This case study demonstrates that Word2Vec can be used to transform words into document representations for text classification. However, its effectiveness depends on the dataset, the classification task, and the representation method used.

---

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781. https://arxiv.org/abs/1301.3781

2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* Advances in Neural Information Processing Systems (NeurIPS), 26. https://arxiv.org/abs/1310.4546

3. Michel, P., Ravichander, A., & Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.* Proceedings of the 2nd Workshop on Representation Learning for NLP, 235–240. https://aclanthology.org/W17-2628/

4. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, 142–150. https://aclanthology.org/P11-1015/

5. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press. https://nlp.stanford.edu/IR-book/

6. Scikit-learn Developers. *TfidfVectorizer Documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Define a Word Embedding

A **word embedding** is a numerical representation of a word as a vector of real numbers. It allows computers to process words mathematically and learn relationships between words based on their surrounding contexts. Words that appear in similar contexts can have similar vector representations.

A **dense word embedding**, such as Word2Vec, represents each word using a relatively small number of learned numerical values. For example, when `vector_size=50`, each word is represented by 50 coordinates. These coordinates are learned during training, and each coordinate does not normally have an individual human-readable meaning.

In contrast, a **sparse TF-IDF document vector** represents a document using a vocabulary of terms. Each coordinate corresponds to a specific vocabulary term, and its value indicates how important that term is in the document relative to the collection of documents. Most coordinates are zero because a document contains only a small portion of the entire vocabulary.

| Feature | Dense Word Embedding | Sparse TF-IDF Document Vector |
|---|---|---|
| Representation | Dense numerical vector | Sparse numerical vector |
| Coordinates | Learned numerical features | Individual vocabulary terms |
| Example | A word represented by 50 numbers | A document represented by thousands of vocabulary columns |
| Nonzero values | Usually all coordinates | Usually only a few coordinates |
| Main purpose | Capture relationships between words | Measure the importance of terms in documents |

**Example:** In Word2Vec, the word `free` might have a vector such as `[0.25, 0.81, 0.42, 0.63, ...]`. Each coordinate represents a learned numerical feature. In TF-IDF, a document containing the word `free` may have a nonzero value in the coordinate assigned to `free`, representing its TF-IDF weight.

Therefore, Word2Vec focuses on learning word representations from context, while TF-IDF focuses on measuring the importance of words in documents.

---

### 2. Explain How Word2Vec Learns from Surrounding Words

Word2Vec is a machine learning technique that learns numerical word representations by predicting words based on their surrounding context. It uses the distributional hypothesis, which suggests that words appearing in similar contexts tend to have related meanings or uses.

Word2Vec has two main architectures: Continuous Bag of Words (CBOW) and Skip-gram.

**Continuous Bag of Words (CBOW)**

CBOW predicts a target word using the surrounding words as input. It combines the context words to predict the missing center word.

**Skip-gram**

Skip-gram works in the opposite direction. It takes the center word as input and predicts the surrounding context words.

**Example sentence:**

"The student reads an interesting book."

Assume that the target word is `interesting` and the context window contains two words on each side.

| Method | Input | Prediction Target |
|---|---|---|
| CBOW | `student`, `reads`, `an`, `book` | `interesting` |
| Skip-gram | `interesting` | `student`, `reads`, `an`, `book` |

During training, Word2Vec adjusts its internal numerical parameters to improve its word predictions. Words that frequently appear in similar contexts can develop similar vector representations.

The two architectures therefore learn word relationships using different prediction directions. CBOW predicts a word from its context, while Skip-gram predicts the context from a word.

**Conclusion:** Both methods learn from the surrounding words, but they use different training objectives to produce word embeddings.

---

### 3. Define Cosine Similarity

**Cosine similarity** is a mathematical measure used to calculate how similar two nonzero vectors are by comparing the angle between them. It is commonly used in NLP to measure the similarity between word embeddings.

The formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- \(A\cdot B\) is the dot product of the two vectors.
- \(\|A\|\) is the length (magnitude) of vector A.
- \(\|B\|\) is the length (magnitude) of vector B.

The similarity score generally ranges from -1 to 1:

| Score | Meaning |
|---|---|
| 1 | Same direction; maximum similarity |
| 0 | Perpendicular vectors; no directional similarity |
| -1 | Opposite directions |

**Worked Example**

Consider two vectors:

\[
A=(1,2), \quad B=(2,4)
\]

**Step 1: Calculate the dot product.**

\[
A\cdot B=(1\times2)+(2\times4)
\]

\[
=2+8=10
\]

**Step 2: Calculate the magnitude of A.**

\[
\|A\|=\sqrt{1^2+2^2}
=\sqrt{5}
\]

**Step 3: Calculate the magnitude of B.**

\[
\|B\|=\sqrt{2^2+4^2}
=\sqrt{20}
\]

**Step 4: Apply the formula.**

\[
\text{Cosine Similarity}=
\frac{10}{\sqrt{5}\times\sqrt{20}}
\]

\[
=\frac{10}{\sqrt{100}}
=\frac{10}{10}=1
\]

Therefore, the cosine similarity is **1**, meaning that the two vectors point in exactly the same direction.

**Why can words with different meanings become nearest neighbors?**

Word2Vec learns relationships from surrounding contexts, not only from dictionary definitions. Therefore, two words do not need to be synonyms to have similar vectors.

For example, in promotional SMS messages, the words `free` and `win` may frequently appear near words such as `prize`, `claim`, and `offer`. As a result, their vectors may become similar even though they have different meanings.

This shows that Word2Vec can capture contextual associations, not just synonyms.

**Conclusion:** Cosine similarity helps identify words with similar vector directions. However, a high similarity score does not always mean that two words have exactly the same meaning.

---

### 4. Explain Word2Vec Parameters

Word2Vec has several important parameters that control how word embeddings are learned during training.

| Parameter | Meaning | Project Value |
|---|---|---:|
| `vector_size` | Determines the number of numerical coordinates in each word vector. | 50 |
| `window` | Determines the maximum distance between a target word and surrounding context words. | 3 |
| `min_count` | Sets the minimum number of times a word must appear to be included in the vocabulary. | 2 |
| `epochs` | Determines how many times the model processes the entire training corpus. | 20 |

**1. vector_size**

The `vector_size` parameter controls the dimensionality of each word vector. For example, `vector_size=50` means that every known word is represented by 50 numerical coordinates.

A larger vector size can capture more information, but it also requires more memory and training time.

**2. window**

The `window` parameter controls how many surrounding word positions are considered when learning context relationships.

For example, with `window=3`, Word2Vec can examine up to three words before and three words after a target word.

**3. min_count**

The `min_count` parameter determines the minimum frequency required for a word to enter the vocabulary.

For example, with `min_count=2`, a word must appear at least twice in the training corpus to receive a vector. Words appearing only once are excluded.

**4. epochs**

The `epochs` parameter determines how many complete passes the model makes over the training data.

For example, `epochs=20` means the model processes the training examples 20 times to learn its word representations.

**How Corpus Size, Word Frequency, and Language Affect Word Vectors**

- **Corpus size:** A larger corpus provides more examples of how words are used in different contexts. This can help the model learn more useful and reliable vectors.
- **Word frequency:** Frequently occurring words have more training examples. Rare words may not receive enough contextual information to develop reliable vectors. If a word appears fewer times than `min_count`, it will not receive a vector.
- **Language:** Different languages have different vocabulary structures, grammar rules, and word forms. Languages with rich morphology may contain many variations of the same basic word. Tokenization and preprocessing can therefore affect vocabulary coverage and embedding quality.

For example, the English words `play`, `plays`, and `playing` may be treated as separate tokens unless additional preprocessing is applied.

**Conclusion:** The quality of Word2Vec embeddings depends on appropriate parameter settings and the amount, frequency, and language characteristics of the training text.

---

### 5. Explain How to Average Word Vectors

Word2Vec produces a separate vector for each known word. However, a machine learning classifier needs one fixed-size numerical representation for each SMS message.

One solution is to average all the known word vectors in a message to produce a single message vector.

The formula is:

\[
\text{Message Vector}=
\frac{v_1+v_2+\cdots+v_n}{n}
\]

Where:

- \(v_1,v_2,\ldots,v_n\) are the word vectors.
- \(n\) is the number of known word vectors.

**Example**

Suppose we have two word vectors:

\[
v_{\text{good}}=(2,0,4)
\]

\[
v_{\text{great}}=(0,2,2)
\]

Their average is:

\[
\frac{(2,0,4)+(0,2,2)}{2}
\]

\[
=\frac{(2,2,6)}{2}
\]

\[
=(1,1,3)
\]

Therefore, the resulting message vector is:

\[
(1,1,3)
\]

**What Information Does Averaging Lose?**

Averaging loses word order because it treats the message as an unordered collection of word vectors.

For example:

- Message 1: `good not bad`
- Message 2: `bad not good`

Both messages contain the same words. Therefore, averaging their word vectors produces the same message vector, even though word order can affect interpretation.

Averaging can also dilute the contribution of important words. For example, a strong spam-related word may have less influence when combined with many ordinary words.

**How to Handle Messages with No Known Words**

Sometimes all the words in a message are absent from the Word2Vec vocabulary. This is called an out-of-vocabulary problem.

In this situation, I would return a zero vector with the same dimensionality as the Word2Vec embeddings.

For example, if `vector_size=50`, the message would receive a vector containing 50 zeros.

This keeps the input dimensions consistent for the classifier. However, the zero vector contains no useful word information, so the prediction may be less reliable.

**Conclusion:** Averaging provides a simple way to convert messages of different lengths into fixed-size vectors, but it loses word order and some important contextual information.

---

### 6. Why Should Word2Vec and TF-IDF Be Fitted on Training Text?

Word2Vec and TF-IDF should both be fitted using training text only to prevent **data leakage**.

Data leakage occurs when information from the test dataset influences the model during training. This can make evaluation results appear better than the model's actual performance on unseen data.

**Why Fit Word2Vec on Training Text Only?**

Word2Vec learns word representations from the surrounding words in its training corpus. If test messages are included, their vocabulary and word relationships can influence the learned embeddings.

Therefore, Word2Vec should be trained using only the training messages. The same fitted word vectors should then be used to transform both training and test messages.

**Why Fit TF-IDF on Training Text Only?**

TF-IDF learns its vocabulary and document-frequency statistics from the documents used during fitting.

If the test messages are included during fitting, information about the test vocabulary and term frequencies can influence the representation.

Therefore, the correct process is:

1. Fit TF-IDF using the training text.
2. Transform the training text.
3. Transform the test text using the same fitted vectorizer.

**How to Design a Fair Comparison**

To measure the effect of changing the text representation while keeping the classifier fixed, I would use the same training and test split and the same classification algorithm for both representations.

For example:

| Experiment | Text Representation | Classifier |
|---|---|---|
| Model A | Mean Word2Vec CBOW vectors | Logistic Regression |
| Model B | TF-IDF | Logistic Regression |

Both models should use:

- The same training messages.
- The same test messages.
- The same labels.
- The same Logistic Regression settings.
- The same evaluation metrics.

For this assignment, `class_weight="balanced"` and `random_state=7` should be used for both Logistic Regression models.

The results can then be compared using accuracy, spam precision, spam recall, spam F1, and false alarms.

If the results are different, the difference provides evidence about how the two text representations perform with the same classifier and evaluation data.

**Conclusion:** Fitting representations on training data only prevents data leakage, while keeping the classifier fixed provides a fairer comparison of TF-IDF and Word2Vec representations.

---

### 7. Case Study: Word Embeddings for Sentiment Classification

**Research Paper:**

Michel, P., Ravichander, A., and Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.*

**Dataset**

The researchers used the IMDb Movie Reviews Dataset for document-level binary sentiment classification. The task was to classify movie reviews as positive or negative.

**Embedding Method**

The researchers used pretrained Word2Vec embeddings trained on the Google News dataset. They represented each document by averaging the word vectors belonging to that document. This representation was called Average Word2Vec (Aw2v).

They also investigated Persistent Homology (PH), a method for representing the geometric structure of word vectors within documents.

**Baseline and Experimental Comparison**

The researchers compared several approaches, including average Word2Vec representations, Persistent Homology representations, their combination, and a Paragraph Vector approach.

The reported IMDb accuracy results were:

| Model | Accuracy |
|---|---:|
| Paragraph Vector | 92.58% |
| Persistent Homology + Logistic Regression | 53.16% |
| Average Word2Vec + Logistic Regression | 82.94% |
| Average Word2Vec + Persistent Homology + Logistic Regression | 83.08% |

**Results and Interpretation**

Average Word2Vec with Logistic Regression achieved 82.94% accuracy, showing that averaged word embeddings can provide useful information for sentiment classification.

The combination of Average Word2Vec and Persistent Homology achieved 83.08%, which was only a small improvement over Average Word2Vec alone.

The Paragraph Vector approach achieved the highest reported accuracy of 92.58%. Persistent Homology alone performed poorly, with an accuracy of 53.16%.

These results suggest that averaged word embeddings can be useful for document classification, but adding more complex document representations does not necessarily improve performance.

**One Limitation of the Comparison**

One limitation is that the study focused on movie-review sentiment classification rather than SMS spam detection. Movie reviews are generally longer and contain different language patterns from short SMS messages. Therefore, the results cannot automatically be applied to spam classification.

Additionally, the Paragraph Vector result is a comparison with a different document representation approach, rather than a fully controlled comparison using the same classifier and experimental settings.

**Conclusion**

This case study demonstrates that Word2Vec can be used to transform words into document representations for text classification. However, its effectiveness depends on the dataset, the classification task, and the representation method used.

---

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781. https://arxiv.org/abs/1301.3781

2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* Advances in Neural Information Processing Systems (NeurIPS), 26. https://arxiv.org/abs/1310.4546

3. Michel, P., Ravichander, A., & Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.* Proceedings of the 2nd Workshop on Representation Learning for NLP, 235–240. https://aclanthology.org/W17-2628/

4. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, 142–150. https://aclanthology.org/P11-1015/

5. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press. https://nlp.stanford.edu/IR-book/

6. Scikit-learn Developers. *TfidfVectorizer Documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Define a Word Embedding

A **word embedding** is a numerical representation of a word as a vector of real numbers. It allows computers to process words mathematically and learn relationships between words based on their surrounding contexts. Words that appear in similar contexts can have similar vector representations.

A **dense word embedding**, such as Word2Vec, represents each word using a relatively small number of learned numerical values. For example, when `vector_size=50`, each word is represented by 50 coordinates. These coordinates are learned during training, and each coordinate does not normally have an individual human-readable meaning.

In contrast, a **sparse TF-IDF document vector** represents a document using a vocabulary of terms. Each coordinate corresponds to a specific vocabulary term, and its value indicates how important that term is in the document relative to the collection of documents. Most coordinates are zero because a document contains only a small portion of the entire vocabulary.

| Feature | Dense Word Embedding | Sparse TF-IDF Document Vector |
|---|---|---|
| Representation | Dense numerical vector | Sparse numerical vector |
| Coordinates | Learned numerical features | Individual vocabulary terms |
| Example | A word represented by 50 numbers | A document represented by thousands of vocabulary columns |
| Nonzero values | Usually all coordinates | Usually only a few coordinates |
| Main purpose | Capture relationships between words | Measure the importance of terms in documents |

**Example:** In Word2Vec, the word `free` might have a vector such as `[0.25, 0.81, 0.42, 0.63, ...]`. Each coordinate represents a learned numerical feature. In TF-IDF, a document containing the word `free` may have a nonzero value in the coordinate assigned to `free`, representing its TF-IDF weight.

Therefore, Word2Vec focuses on learning word representations from context, while TF-IDF focuses on measuring the importance of words in documents.

---

### 2. Explain How Word2Vec Learns from Surrounding Words

Word2Vec is a machine learning technique that learns numerical word representations by predicting words based on their surrounding context. It uses the distributional hypothesis, which suggests that words appearing in similar contexts tend to have related meanings or uses.

Word2Vec has two main architectures: Continuous Bag of Words (CBOW) and Skip-gram.

**Continuous Bag of Words (CBOW)**

CBOW predicts a target word using the surrounding words as input. It combines the context words to predict the missing center word.

**Skip-gram**

Skip-gram works in the opposite direction. It takes the center word as input and predicts the surrounding context words.

**Example sentence:**

"The student reads an interesting book."

Assume that the target word is `interesting` and the context window contains two words on each side.

| Method | Input | Prediction Target |
|---|---|---|
| CBOW | `student`, `reads`, `an`, `book` | `interesting` |
| Skip-gram | `interesting` | `student`, `reads`, `an`, `book` |

During training, Word2Vec adjusts its internal numerical parameters to improve its word predictions. Words that frequently appear in similar contexts can develop similar vector representations.

The two architectures therefore learn word relationships using different prediction directions. CBOW predicts a word from its context, while Skip-gram predicts the context from a word.

**Conclusion:** Both methods learn from the surrounding words, but they use different training objectives to produce word embeddings.

---

### 3. Define Cosine Similarity

**Cosine similarity** is a mathematical measure used to calculate how similar two nonzero vectors are by comparing the angle between them. It is commonly used in NLP to measure the similarity between word embeddings.

The formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- \(A\cdot B\) is the dot product of the two vectors.
- \(\|A\|\) is the length (magnitude) of vector A.
- \(\|B\|\) is the length (magnitude) of vector B.

The similarity score generally ranges from -1 to 1:

| Score | Meaning |
|---|---|
| 1 | Same direction; maximum similarity |
| 0 | Perpendicular vectors; no directional similarity |
| -1 | Opposite directions |

**Worked Example**

Consider two vectors:

\[
A=(1,2), \quad B=(2,4)
\]

**Step 1: Calculate the dot product.**

\[
A\cdot B=(1\times2)+(2\times4)
\]

\[
=2+8=10
\]

**Step 2: Calculate the magnitude of A.**

\[
\|A\|=\sqrt{1^2+2^2}
=\sqrt{5}
\]

**Step 3: Calculate the magnitude of B.**

\[
\|B\|=\sqrt{2^2+4^2}
=\sqrt{20}
\]

**Step 4: Apply the formula.**

\[
\text{Cosine Similarity}=
\frac{10}{\sqrt{5}\times\sqrt{20}}
\]

\[
=\frac{10}{\sqrt{100}}
=\frac{10}{10}=1
\]

Therefore, the cosine similarity is **1**, meaning that the two vectors point in exactly the same direction.

**Why can words with different meanings become nearest neighbors?**

Word2Vec learns relationships from surrounding contexts, not only from dictionary definitions. Therefore, two words do not need to be synonyms to have similar vectors.

For example, in promotional SMS messages, the words `free` and `win` may frequently appear near words such as `prize`, `claim`, and `offer`. As a result, their vectors may become similar even though they have different meanings.

This shows that Word2Vec can capture contextual associations, not just synonyms.

**Conclusion:** Cosine similarity helps identify words with similar vector directions. However, a high similarity score does not always mean that two words have exactly the same meaning.

---

### 4. Explain Word2Vec Parameters

Word2Vec has several important parameters that control how word embeddings are learned during training.

| Parameter | Meaning | Project Value |
|---|---|---:|
| `vector_size` | Determines the number of numerical coordinates in each word vector. | 50 |
| `window` | Determines the maximum distance between a target word and surrounding context words. | 3 |
| `min_count` | Sets the minimum number of times a word must appear to be included in the vocabulary. | 2 |
| `epochs` | Determines how many times the model processes the entire training corpus. | 20 |

**1. vector_size**

The `vector_size` parameter controls the dimensionality of each word vector. For example, `vector_size=50` means that every known word is represented by 50 numerical coordinates.

A larger vector size can capture more information, but it also requires more memory and training time.

**2. window**

The `window` parameter controls how many surrounding word positions are considered when learning context relationships.

For example, with `window=3`, Word2Vec can examine up to three words before and three words after a target word.

**3. min_count**

The `min_count` parameter determines the minimum frequency required for a word to enter the vocabulary.

For example, with `min_count=2`, a word must appear at least twice in the training corpus to receive a vector. Words appearing only once are excluded.

**4. epochs**

The `epochs` parameter determines how many complete passes the model makes over the training data.

For example, `epochs=20` means the model processes the training examples 20 times to learn its word representations.

**How Corpus Size, Word Frequency, and Language Affect Word Vectors**

- **Corpus size:** A larger corpus provides more examples of how words are used in different contexts. This can help the model learn more useful and reliable vectors.
- **Word frequency:** Frequently occurring words have more training examples. Rare words may not receive enough contextual information to develop reliable vectors. If a word appears fewer times than `min_count`, it will not receive a vector.
- **Language:** Different languages have different vocabulary structures, grammar rules, and word forms. Languages with rich morphology may contain many variations of the same basic word. Tokenization and preprocessing can therefore affect vocabulary coverage and embedding quality.

For example, the English words `play`, `plays`, and `playing` may be treated as separate tokens unless additional preprocessing is applied.

**Conclusion:** The quality of Word2Vec embeddings depends on appropriate parameter settings and the amount, frequency, and language characteristics of the training text.

---

### 5. Explain How to Average Word Vectors

Word2Vec produces a separate vector for each known word. However, a machine learning classifier needs one fixed-size numerical representation for each SMS message.

One solution is to average all the known word vectors in a message to produce a single message vector.

The formula is:

\[
\text{Message Vector}=
\frac{v_1+v_2+\cdots+v_n}{n}
\]

Where:

- \(v_1,v_2,\ldots,v_n\) are the word vectors.
- \(n\) is the number of known word vectors.

**Example**

Suppose we have two word vectors:

\[
v_{\text{good}}=(2,0,4)
\]

\[
v_{\text{great}}=(0,2,2)
\]

Their average is:

\[
\frac{(2,0,4)+(0,2,2)}{2}
\]

\[
=\frac{(2,2,6)}{2}
\]

\[
=(1,1,3)
\]

Therefore, the resulting message vector is:

\[
(1,1,3)
\]

**What Information Does Averaging Lose?**

Averaging loses word order because it treats the message as an unordered collection of word vectors.

For example:

- Message 1: `good not bad`
- Message 2: `bad not good`

Both messages contain the same words. Therefore, averaging their word vectors produces the same message vector, even though word order can affect interpretation.

Averaging can also dilute the contribution of important words. For example, a strong spam-related word may have less influence when combined with many ordinary words.

**How to Handle Messages with No Known Words**

Sometimes all the words in a message are absent from the Word2Vec vocabulary. This is called an out-of-vocabulary problem.

In this situation, I would return a zero vector with the same dimensionality as the Word2Vec embeddings.

For example, if `vector_size=50`, the message would receive a vector containing 50 zeros.

This keeps the input dimensions consistent for the classifier. However, the zero vector contains no useful word information, so the prediction may be less reliable.

**Conclusion:** Averaging provides a simple way to convert messages of different lengths into fixed-size vectors, but it loses word order and some important contextual information.

---

### 6. Why Should Word2Vec and TF-IDF Be Fitted on Training Text?

Word2Vec and TF-IDF should both be fitted using training text only to prevent **data leakage**.

Data leakage occurs when information from the test dataset influences the model during training. This can make evaluation results appear better than the model's actual performance on unseen data.

**Why Fit Word2Vec on Training Text Only?**

Word2Vec learns word representations from the surrounding words in its training corpus. If test messages are included, their vocabulary and word relationships can influence the learned embeddings.

Therefore, Word2Vec should be trained using only the training messages. The same fitted word vectors should then be used to transform both training and test messages.

**Why Fit TF-IDF on Training Text Only?**

TF-IDF learns its vocabulary and document-frequency statistics from the documents used during fitting.

If the test messages are included during fitting, information about the test vocabulary and term frequencies can influence the representation.

Therefore, the correct process is:

1. Fit TF-IDF using the training text.
2. Transform the training text.
3. Transform the test text using the same fitted vectorizer.

**How to Design a Fair Comparison**

To measure the effect of changing the text representation while keeping the classifier fixed, I would use the same training and test split and the same classification algorithm for both representations.

For example:

| Experiment | Text Representation | Classifier |
|---|---|---|
| Model A | Mean Word2Vec CBOW vectors | Logistic Regression |
| Model B | TF-IDF | Logistic Regression |

Both models should use:

- The same training messages.
- The same test messages.
- The same labels.
- The same Logistic Regression settings.
- The same evaluation metrics.

For this assignment, `class_weight="balanced"` and `random_state=7` should be used for both Logistic Regression models.

The results can then be compared using accuracy, spam precision, spam recall, spam F1, and false alarms.

If the results are different, the difference provides evidence about how the two text representations perform with the same classifier and evaluation data.

**Conclusion:** Fitting representations on training data only prevents data leakage, while keeping the classifier fixed provides a fairer comparison of TF-IDF and Word2Vec representations.

---

### 7. Case Study: Word Embeddings for Sentiment Classification

**Research Paper:**

Michel, P., Ravichander, A., and Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.*

**Dataset**

The researchers used the IMDb Movie Reviews Dataset for document-level binary sentiment classification. The task was to classify movie reviews as positive or negative.

**Embedding Method**

The researchers used pretrained Word2Vec embeddings trained on the Google News dataset. They represented each document by averaging the word vectors belonging to that document. This representation was called Average Word2Vec (Aw2v).

They also investigated Persistent Homology (PH), a method for representing the geometric structure of word vectors within documents.

**Baseline and Experimental Comparison**

The researchers compared several approaches, including average Word2Vec representations, Persistent Homology representations, their combination, and a Paragraph Vector approach.

The reported IMDb accuracy results were:

| Model | Accuracy |
|---|---:|
| Paragraph Vector | 92.58% |
| Persistent Homology + Logistic Regression | 53.16% |
| Average Word2Vec + Logistic Regression | 82.94% |
| Average Word2Vec + Persistent Homology + Logistic Regression | 83.08% |

**Results and Interpretation**

Average Word2Vec with Logistic Regression achieved 82.94% accuracy, showing that averaged word embeddings can provide useful information for sentiment classification.

The combination of Average Word2Vec and Persistent Homology achieved 83.08%, which was only a small improvement over Average Word2Vec alone.

The Paragraph Vector approach achieved the highest reported accuracy of 92.58%. Persistent Homology alone performed poorly, with an accuracy of 53.16%.

These results suggest that averaged word embeddings can be useful for document classification, but adding more complex document representations does not necessarily improve performance.

**One Limitation of the Comparison**

One limitation is that the study focused on movie-review sentiment classification rather than SMS spam detection. Movie reviews are generally longer and contain different language patterns from short SMS messages. Therefore, the results cannot automatically be applied to spam classification.

Additionally, the Paragraph Vector result is a comparison with a different document representation approach, rather than a fully controlled comparison using the same classifier and experimental settings.

**Conclusion**

This case study demonstrates that Word2Vec can be used to transform words into document representations for text classification. However, its effectiveness depends on the dataset, the classification task, and the representation method used.

---

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781. https://arxiv.org/abs/1301.3781

2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* Advances in Neural Information Processing Systems (NeurIPS), 26. https://arxiv.org/abs/1310.4546

3. Michel, P., Ravichander, A., & Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.* Proceedings of the 2nd Workshop on Representation Learning for NLP, 235–240. https://aclanthology.org/W17-2628/

4. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, 142–150. https://aclanthology.org/P11-1015/

5. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press. https://nlp.stanford.edu/IR-book/

6. Scikit-learn Developers. *TfidfVectorizer Documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Define a Word Embedding

A **word embedding** is a numerical representation of a word as a vector of real numbers. It allows computers to process words mathematically and learn relationships between words based on their surrounding contexts. Words that appear in similar contexts can have similar vector representations.

A **dense word embedding**, such as Word2Vec, represents each word using a relatively small number of learned numerical values. For example, when `vector_size=50`, each word is represented by 50 coordinates. These coordinates are learned during training, and each coordinate does not normally have an individual human-readable meaning.

In contrast, a **sparse TF-IDF document vector** represents a document using a vocabulary of terms. Each coordinate corresponds to a specific vocabulary term, and its value indicates how important that term is in the document relative to the collection of documents. Most coordinates are zero because a document contains only a small portion of the entire vocabulary.

| Feature | Dense Word Embedding | Sparse TF-IDF Document Vector |
|---|---|---|
| Representation | Dense numerical vector | Sparse numerical vector |
| Coordinates | Learned numerical features | Individual vocabulary terms |
| Example | A word represented by 50 numbers | A document represented by thousands of vocabulary columns |
| Nonzero values | Usually all coordinates | Usually only a few coordinates |
| Main purpose | Capture relationships between words | Measure the importance of terms in documents |

**Example:** In Word2Vec, the word `free` might have a vector such as `[0.25, 0.81, 0.42, 0.63, ...]`. Each coordinate represents a learned numerical feature. In TF-IDF, a document containing the word `free` may have a nonzero value in the coordinate assigned to `free`, representing its TF-IDF weight.

Therefore, Word2Vec focuses on learning word representations from context, while TF-IDF focuses on measuring the importance of words in documents.

---

### 2. Explain How Word2Vec Learns from Surrounding Words

Word2Vec is a machine learning technique that learns numerical word representations by predicting words based on their surrounding context. It uses the distributional hypothesis, which suggests that words appearing in similar contexts tend to have related meanings or uses.

Word2Vec has two main architectures: Continuous Bag of Words (CBOW) and Skip-gram.

**Continuous Bag of Words (CBOW)**

CBOW predicts a target word using the surrounding words as input. It combines the context words to predict the missing center word.

**Skip-gram**

Skip-gram works in the opposite direction. It takes the center word as input and predicts the surrounding context words.

**Example sentence:**

"The student reads an interesting book."

Assume that the target word is `interesting` and the context window contains two words on each side.

| Method | Input | Prediction Target |
|---|---|---|
| CBOW | `student`, `reads`, `an`, `book` | `interesting` |
| Skip-gram | `interesting` | `student`, `reads`, `an`, `book` |

During training, Word2Vec adjusts its internal numerical parameters to improve its word predictions. Words that frequently appear in similar contexts can develop similar vector representations.

The two architectures therefore learn word relationships using different prediction directions. CBOW predicts a word from its context, while Skip-gram predicts the context from a word.

**Conclusion:** Both methods learn from the surrounding words, but they use different training objectives to produce word embeddings.

---

### 3. Define Cosine Similarity

**Cosine similarity** is a mathematical measure used to calculate how similar two nonzero vectors are by comparing the angle between them. It is commonly used in NLP to measure the similarity between word embeddings.

The formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- \(A\cdot B\) is the dot product of the two vectors.
- \(\|A\|\) is the length (magnitude) of vector A.
- \(\|B\|\) is the length (magnitude) of vector B.

The similarity score generally ranges from -1 to 1:

| Score | Meaning |
|---|---|
| 1 | Same direction; maximum similarity |
| 0 | Perpendicular vectors; no directional similarity |
| -1 | Opposite directions |

**Worked Example**

Consider two vectors:

\[
A=(1,2), \quad B=(2,4)
\]

**Step 1: Calculate the dot product.**

\[
A\cdot B=(1\times2)+(2\times4)
\]

\[
=2+8=10
\]

**Step 2: Calculate the magnitude of A.**

\[
\|A\|=\sqrt{1^2+2^2}
=\sqrt{5}
\]

**Step 3: Calculate the magnitude of B.**

\[
\|B\|=\sqrt{2^2+4^2}
=\sqrt{20}
\]

**Step 4: Apply the formula.**

\[
\text{Cosine Similarity}=
\frac{10}{\sqrt{5}\times\sqrt{20}}
\]

\[
=\frac{10}{\sqrt{100}}
=\frac{10}{10}=1
\]

Therefore, the cosine similarity is **1**, meaning that the two vectors point in exactly the same direction.

**Why can words with different meanings become nearest neighbors?**

Word2Vec learns relationships from surrounding contexts, not only from dictionary definitions. Therefore, two words do not need to be synonyms to have similar vectors.

For example, in promotional SMS messages, the words `free` and `win` may frequently appear near words such as `prize`, `claim`, and `offer`. As a result, their vectors may become similar even though they have different meanings.

This shows that Word2Vec can capture contextual associations, not just synonyms.

**Conclusion:** Cosine similarity helps identify words with similar vector directions. However, a high similarity score does not always mean that two words have exactly the same meaning.

---

### 4. Explain Word2Vec Parameters

Word2Vec has several important parameters that control how word embeddings are learned during training.

| Parameter | Meaning | Project Value |
|---|---|---:|
| `vector_size` | Determines the number of numerical coordinates in each word vector. | 50 |
| `window` | Determines the maximum distance between a target word and surrounding context words. | 3 |
| `min_count` | Sets the minimum number of times a word must appear to be included in the vocabulary. | 2 |
| `epochs` | Determines how many times the model processes the entire training corpus. | 20 |

**1. vector_size**

The `vector_size` parameter controls the dimensionality of each word vector. For example, `vector_size=50` means that every known word is represented by 50 numerical coordinates.

A larger vector size can capture more information, but it also requires more memory and training time.

**2. window**

The `window` parameter controls how many surrounding word positions are considered when learning context relationships.

For example, with `window=3`, Word2Vec can examine up to three words before and three words after a target word.

**3. min_count**

The `min_count` parameter determines the minimum frequency required for a word to enter the vocabulary.

For example, with `min_count=2`, a word must appear at least twice in the training corpus to receive a vector. Words appearing only once are excluded.

**4. epochs**

The `epochs` parameter determines how many complete passes the model makes over the training data.

For example, `epochs=20` means the model processes the training examples 20 times to learn its word representations.

**How Corpus Size, Word Frequency, and Language Affect Word Vectors**

- **Corpus size:** A larger corpus provides more examples of how words are used in different contexts. This can help the model learn more useful and reliable vectors.
- **Word frequency:** Frequently occurring words have more training examples. Rare words may not receive enough contextual information to develop reliable vectors. If a word appears fewer times than `min_count`, it will not receive a vector.
- **Language:** Different languages have different vocabulary structures, grammar rules, and word forms. Languages with rich morphology may contain many variations of the same basic word. Tokenization and preprocessing can therefore affect vocabulary coverage and embedding quality.

For example, the English words `play`, `plays`, and `playing` may be treated as separate tokens unless additional preprocessing is applied.

**Conclusion:** The quality of Word2Vec embeddings depends on appropriate parameter settings and the amount, frequency, and language characteristics of the training text.

---

### 5. Explain How to Average Word Vectors

Word2Vec produces a separate vector for each known word. However, a machine learning classifier needs one fixed-size numerical representation for each SMS message.

One solution is to average all the known word vectors in a message to produce a single message vector.

The formula is:

\[
\text{Message Vector}=
\frac{v_1+v_2+\cdots+v_n}{n}
\]

Where:

- \(v_1,v_2,\ldots,v_n\) are the word vectors.
- \(n\) is the number of known word vectors.

**Example**

Suppose we have two word vectors:

\[
v_{\text{good}}=(2,0,4)
\]

\[
v_{\text{great}}=(0,2,2)
\]

Their average is:

\[
\frac{(2,0,4)+(0,2,2)}{2}
\]

\[
=\frac{(2,2,6)}{2}
\]

\[
=(1,1,3)
\]

Therefore, the resulting message vector is:

\[
(1,1,3)
\]

**What Information Does Averaging Lose?**

Averaging loses word order because it treats the message as an unordered collection of word vectors.

For example:

- Message 1: `good not bad`
- Message 2: `bad not good`

Both messages contain the same words. Therefore, averaging their word vectors produces the same message vector, even though word order can affect interpretation.

Averaging can also dilute the contribution of important words. For example, a strong spam-related word may have less influence when combined with many ordinary words.

**How to Handle Messages with No Known Words**

Sometimes all the words in a message are absent from the Word2Vec vocabulary. This is called an out-of-vocabulary problem.

In this situation, I would return a zero vector with the same dimensionality as the Word2Vec embeddings.

For example, if `vector_size=50`, the message would receive a vector containing 50 zeros.

This keeps the input dimensions consistent for the classifier. However, the zero vector contains no useful word information, so the prediction may be less reliable.

**Conclusion:** Averaging provides a simple way to convert messages of different lengths into fixed-size vectors, but it loses word order and some important contextual information.

---

### 6. Why Should Word2Vec and TF-IDF Be Fitted on Training Text?

Word2Vec and TF-IDF should both be fitted using training text only to prevent **data leakage**.

Data leakage occurs when information from the test dataset influences the model during training. This can make evaluation results appear better than the model's actual performance on unseen data.

**Why Fit Word2Vec on Training Text Only?**

Word2Vec learns word representations from the surrounding words in its training corpus. If test messages are included, their vocabulary and word relationships can influence the learned embeddings.

Therefore, Word2Vec should be trained using only the training messages. The same fitted word vectors should then be used to transform both training and test messages.

**Why Fit TF-IDF on Training Text Only?**

TF-IDF learns its vocabulary and document-frequency statistics from the documents used during fitting.

If the test messages are included during fitting, information about the test vocabulary and term frequencies can influence the representation.

Therefore, the correct process is:

1. Fit TF-IDF using the training text.
2. Transform the training text.
3. Transform the test text using the same fitted vectorizer.

**How to Design a Fair Comparison**

To measure the effect of changing the text representation while keeping the classifier fixed, I would use the same training and test split and the same classification algorithm for both representations.

For example:

| Experiment | Text Representation | Classifier |
|---|---|---|
| Model A | Mean Word2Vec CBOW vectors | Logistic Regression |
| Model B | TF-IDF | Logistic Regression |

Both models should use:

- The same training messages.
- The same test messages.
- The same labels.
- The same Logistic Regression settings.
- The same evaluation metrics.

For this assignment, `class_weight="balanced"` and `random_state=7` should be used for both Logistic Regression models.

The results can then be compared using accuracy, spam precision, spam recall, spam F1, and false alarms.

If the results are different, the difference provides evidence about how the two text representations perform with the same classifier and evaluation data.

**Conclusion:** Fitting representations on training data only prevents data leakage, while keeping the classifier fixed provides a fairer comparison of TF-IDF and Word2Vec representations.

---

### 7. Case Study: Word Embeddings for Sentiment Classification

**Research Paper:**

Michel, P., Ravichander, A., and Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.*

**Dataset**

The researchers used the IMDb Movie Reviews Dataset for document-level binary sentiment classification. The task was to classify movie reviews as positive or negative.

**Embedding Method**

The researchers used pretrained Word2Vec embeddings trained on the Google News dataset. They represented each document by averaging the word vectors belonging to that document. This representation was called Average Word2Vec (Aw2v).

They also investigated Persistent Homology (PH), a method for representing the geometric structure of word vectors within documents.

**Baseline and Experimental Comparison**

The researchers compared several approaches, including average Word2Vec representations, Persistent Homology representations, their combination, and a Paragraph Vector approach.

The reported IMDb accuracy results were:

| Model | Accuracy |
|---|---:|
| Paragraph Vector | 92.58% |
| Persistent Homology + Logistic Regression | 53.16% |
| Average Word2Vec + Logistic Regression | 82.94% |
| Average Word2Vec + Persistent Homology + Logistic Regression | 83.08% |

**Results and Interpretation**

Average Word2Vec with Logistic Regression achieved 82.94% accuracy, showing that averaged word embeddings can provide useful information for sentiment classification.

The combination of Average Word2Vec and Persistent Homology achieved 83.08%, which was only a small improvement over Average Word2Vec alone.

The Paragraph Vector approach achieved the highest reported accuracy of 92.58%. Persistent Homology alone performed poorly, with an accuracy of 53.16%.

These results suggest that averaged word embeddings can be useful for document classification, but adding more complex document representations does not necessarily improve performance.

**One Limitation of the Comparison**

One limitation is that the study focused on movie-review sentiment classification rather than SMS spam detection. Movie reviews are generally longer and contain different language patterns from short SMS messages. Therefore, the results cannot automatically be applied to spam classification.

Additionally, the Paragraph Vector result is a comparison with a different document representation approach, rather than a fully controlled comparison using the same classifier and experimental settings.

**Conclusion**

This case study demonstrates that Word2Vec can be used to transform words into document representations for text classification. However, its effectiveness depends on the dataset, the classification task, and the representation method used.

---

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781. https://arxiv.org/abs/1301.3781

2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* Advances in Neural Information Processing Systems (NeurIPS), 26. https://arxiv.org/abs/1310.4546

3. Michel, P., Ravichander, A., & Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.* Proceedings of the 2nd Workshop on Representation Learning for NLP, 235–240. https://aclanthology.org/W17-2628/

4. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, 142–150. https://aclanthology.org/P11-1015/

5. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press. https://nlp.stanford.edu/IR-book/

6. Scikit-learn Developers. *TfidfVectorizer Documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Define a Word Embedding

A **word embedding** is a numerical representation of a word as a vector of real numbers. It allows computers to process words mathematically and learn relationships between words based on their surrounding contexts. Words that appear in similar contexts can have similar vector representations.

A **dense word embedding**, such as Word2Vec, represents each word using a relatively small number of learned numerical values. For example, when `vector_size=50`, each word is represented by 50 coordinates. These coordinates are learned during training, and each coordinate does not normally have an individual human-readable meaning.

In contrast, a **sparse TF-IDF document vector** represents a document using a vocabulary of terms. Each coordinate corresponds to a specific vocabulary term, and its value indicates how important that term is in the document relative to the collection of documents. Most coordinates are zero because a document contains only a small portion of the entire vocabulary.

| Feature | Dense Word Embedding | Sparse TF-IDF Document Vector |
|---|---|---|
| Representation | Dense numerical vector | Sparse numerical vector |
| Coordinates | Learned numerical features | Individual vocabulary terms |
| Example | A word represented by 50 numbers | A document represented by thousands of vocabulary columns |
| Nonzero values | Usually all coordinates | Usually only a few coordinates |
| Main purpose | Capture relationships between words | Measure the importance of terms in documents |

**Example:** In Word2Vec, the word `free` might have a vector such as `[0.25, 0.81, 0.42, 0.63, ...]`. Each coordinate represents a learned numerical feature. In TF-IDF, a document containing the word `free` may have a nonzero value in the coordinate assigned to `free`, representing its TF-IDF weight.

Therefore, Word2Vec focuses on learning word representations from context, while TF-IDF focuses on measuring the importance of words in documents.

---

### 2. Explain How Word2Vec Learns from Surrounding Words

Word2Vec is a machine learning technique that learns numerical word representations by predicting words based on their surrounding context. It uses the distributional hypothesis, which suggests that words appearing in similar contexts tend to have related meanings or uses.

Word2Vec has two main architectures: Continuous Bag of Words (CBOW) and Skip-gram.

**Continuous Bag of Words (CBOW)**

CBOW predicts a target word using the surrounding words as input. It combines the context words to predict the missing center word.

**Skip-gram**

Skip-gram works in the opposite direction. It takes the center word as input and predicts the surrounding context words.

**Example sentence:**

"The student reads an interesting book."

Assume that the target word is `interesting` and the context window contains two words on each side.

| Method | Input | Prediction Target |
|---|---|---|
| CBOW | `student`, `reads`, `an`, `book` | `interesting` |
| Skip-gram | `interesting` | `student`, `reads`, `an`, `book` |

During training, Word2Vec adjusts its internal numerical parameters to improve its word predictions. Words that frequently appear in similar contexts can develop similar vector representations.

The two architectures therefore learn word relationships using different prediction directions. CBOW predicts a word from its context, while Skip-gram predicts the context from a word.

**Conclusion:** Both methods learn from the surrounding words, but they use different training objectives to produce word embeddings.

---

### 3. Define Cosine Similarity

**Cosine similarity** is a mathematical measure used to calculate how similar two nonzero vectors are by comparing the angle between them. It is commonly used in NLP to measure the similarity between word embeddings.

The formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- \(A\cdot B\) is the dot product of the two vectors.
- \(\|A\|\) is the length (magnitude) of vector A.
- \(\|B\|\) is the length (magnitude) of vector B.

The similarity score generally ranges from -1 to 1:

| Score | Meaning |
|---|---|
| 1 | Same direction; maximum similarity |
| 0 | Perpendicular vectors; no directional similarity |
| -1 | Opposite directions |

**Worked Example**

Consider two vectors:

\[
A=(1,2), \quad B=(2,4)
\]

**Step 1: Calculate the dot product.**

\[
A\cdot B=(1\times2)+(2\times4)
\]

\[
=2+8=10
\]

**Step 2: Calculate the magnitude of A.**

\[
\|A\|=\sqrt{1^2+2^2}
=\sqrt{5}
\]

**Step 3: Calculate the magnitude of B.**

\[
\|B\|=\sqrt{2^2+4^2}
=\sqrt{20}
\]

**Step 4: Apply the formula.**

\[
\text{Cosine Similarity}=
\frac{10}{\sqrt{5}\times\sqrt{20}}
\]

\[
=\frac{10}{\sqrt{100}}
=\frac{10}{10}=1
\]

Therefore, the cosine similarity is **1**, meaning that the two vectors point in exactly the same direction.

**Why can words with different meanings become nearest neighbors?**

Word2Vec learns relationships from surrounding contexts, not only from dictionary definitions. Therefore, two words do not need to be synonyms to have similar vectors.

For example, in promotional SMS messages, the words `free` and `win` may frequently appear near words such as `prize`, `claim`, and `offer`. As a result, their vectors may become similar even though they have different meanings.

This shows that Word2Vec can capture contextual associations, not just synonyms.

**Conclusion:** Cosine similarity helps identify words with similar vector directions. However, a high similarity score does not always mean that two words have exactly the same meaning.

---

### 4. Explain Word2Vec Parameters

Word2Vec has several important parameters that control how word embeddings are learned during training.

| Parameter | Meaning | Project Value |
|---|---|---:|
| `vector_size` | Determines the number of numerical coordinates in each word vector. | 50 |
| `window` | Determines the maximum distance between a target word and surrounding context words. | 3 |
| `min_count` | Sets the minimum number of times a word must appear to be included in the vocabulary. | 2 |
| `epochs` | Determines how many times the model processes the entire training corpus. | 20 |

**1. vector_size**

The `vector_size` parameter controls the dimensionality of each word vector. For example, `vector_size=50` means that every known word is represented by 50 numerical coordinates.

A larger vector size can capture more information, but it also requires more memory and training time.

**2. window**

The `window` parameter controls how many surrounding word positions are considered when learning context relationships.

For example, with `window=3`, Word2Vec can examine up to three words before and three words after a target word.

**3. min_count**

The `min_count` parameter determines the minimum frequency required for a word to enter the vocabulary.

For example, with `min_count=2`, a word must appear at least twice in the training corpus to receive a vector. Words appearing only once are excluded.

**4. epochs**

The `epochs` parameter determines how many complete passes the model makes over the training data.

For example, `epochs=20` means the model processes the training examples 20 times to learn its word representations.

**How Corpus Size, Word Frequency, and Language Affect Word Vectors**

- **Corpus size:** A larger corpus provides more examples of how words are used in different contexts. This can help the model learn more useful and reliable vectors.
- **Word frequency:** Frequently occurring words have more training examples. Rare words may not receive enough contextual information to develop reliable vectors. If a word appears fewer times than `min_count`, it will not receive a vector.
- **Language:** Different languages have different vocabulary structures, grammar rules, and word forms. Languages with rich morphology may contain many variations of the same basic word. Tokenization and preprocessing can therefore affect vocabulary coverage and embedding quality.

For example, the English words `play`, `plays`, and `playing` may be treated as separate tokens unless additional preprocessing is applied.

**Conclusion:** The quality of Word2Vec embeddings depends on appropriate parameter settings and the amount, frequency, and language characteristics of the training text.

---

### 5. Explain How to Average Word Vectors

Word2Vec produces a separate vector for each known word. However, a machine learning classifier needs one fixed-size numerical representation for each SMS message.

One solution is to average all the known word vectors in a message to produce a single message vector.

The formula is:

\[
\text{Message Vector}=
\frac{v_1+v_2+\cdots+v_n}{n}
\]

Where:

- \(v_1,v_2,\ldots,v_n\) are the word vectors.
- \(n\) is the number of known word vectors.

**Example**

Suppose we have two word vectors:

\[
v_{\text{good}}=(2,0,4)
\]

\[
v_{\text{great}}=(0,2,2)
\]

Their average is:

\[
\frac{(2,0,4)+(0,2,2)}{2}
\]

\[
=\frac{(2,2,6)}{2}
\]

\[
=(1,1,3)
\]

Therefore, the resulting message vector is:

\[
(1,1,3)
\]

**What Information Does Averaging Lose?**

Averaging loses word order because it treats the message as an unordered collection of word vectors.

For example:

- Message 1: `good not bad`
- Message 2: `bad not good`

Both messages contain the same words. Therefore, averaging their word vectors produces the same message vector, even though word order can affect interpretation.

Averaging can also dilute the contribution of important words. For example, a strong spam-related word may have less influence when combined with many ordinary words.

**How to Handle Messages with No Known Words**

Sometimes all the words in a message are absent from the Word2Vec vocabulary. This is called an out-of-vocabulary problem.

In this situation, I would return a zero vector with the same dimensionality as the Word2Vec embeddings.

For example, if `vector_size=50`, the message would receive a vector containing 50 zeros.

This keeps the input dimensions consistent for the classifier. However, the zero vector contains no useful word information, so the prediction may be less reliable.

**Conclusion:** Averaging provides a simple way to convert messages of different lengths into fixed-size vectors, but it loses word order and some important contextual information.

---

### 6. Why Should Word2Vec and TF-IDF Be Fitted on Training Text?

Word2Vec and TF-IDF should both be fitted using training text only to prevent **data leakage**.

Data leakage occurs when information from the test dataset influences the model during training. This can make evaluation results appear better than the model's actual performance on unseen data.

**Why Fit Word2Vec on Training Text Only?**

Word2Vec learns word representations from the surrounding words in its training corpus. If test messages are included, their vocabulary and word relationships can influence the learned embeddings.

Therefore, Word2Vec should be trained using only the training messages. The same fitted word vectors should then be used to transform both training and test messages.

**Why Fit TF-IDF on Training Text Only?**

TF-IDF learns its vocabulary and document-frequency statistics from the documents used during fitting.

If the test messages are included during fitting, information about the test vocabulary and term frequencies can influence the representation.

Therefore, the correct process is:

1. Fit TF-IDF using the training text.
2. Transform the training text.
3. Transform the test text using the same fitted vectorizer.

**How to Design a Fair Comparison**

To measure the effect of changing the text representation while keeping the classifier fixed, I would use the same training and test split and the same classification algorithm for both representations.

For example:

| Experiment | Text Representation | Classifier |
|---|---|---|
| Model A | Mean Word2Vec CBOW vectors | Logistic Regression |
| Model B | TF-IDF | Logistic Regression |

Both models should use:

- The same training messages.
- The same test messages.
- The same labels.
- The same Logistic Regression settings.
- The same evaluation metrics.

For this assignment, `class_weight="balanced"` and `random_state=7` should be used for both Logistic Regression models.

The results can then be compared using accuracy, spam precision, spam recall, spam F1, and false alarms.

If the results are different, the difference provides evidence about how the two text representations perform with the same classifier and evaluation data.

**Conclusion:** Fitting representations on training data only prevents data leakage, while keeping the classifier fixed provides a fairer comparison of TF-IDF and Word2Vec representations.

---

### 7. Case Study: Word Embeddings for Sentiment Classification

**Research Paper:**

Michel, P., Ravichander, A., and Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.*

**Dataset**

The researchers used the IMDb Movie Reviews Dataset for document-level binary sentiment classification. The task was to classify movie reviews as positive or negative.

**Embedding Method**

The researchers used pretrained Word2Vec embeddings trained on the Google News dataset. They represented each document by averaging the word vectors belonging to that document. This representation was called Average Word2Vec (Aw2v).

They also investigated Persistent Homology (PH), a method for representing the geometric structure of word vectors within documents.

**Baseline and Experimental Comparison**

The researchers compared several approaches, including average Word2Vec representations, Persistent Homology representations, their combination, and a Paragraph Vector approach.

The reported IMDb accuracy results were:

| Model | Accuracy |
|---|---:|
| Paragraph Vector | 92.58% |
| Persistent Homology + Logistic Regression | 53.16% |
| Average Word2Vec + Logistic Regression | 82.94% |
| Average Word2Vec + Persistent Homology + Logistic Regression | 83.08% |

**Results and Interpretation**

Average Word2Vec with Logistic Regression achieved 82.94% accuracy, showing that averaged word embeddings can provide useful information for sentiment classification.

The combination of Average Word2Vec and Persistent Homology achieved 83.08%, which was only a small improvement over Average Word2Vec alone.

The Paragraph Vector approach achieved the highest reported accuracy of 92.58%. Persistent Homology alone performed poorly, with an accuracy of 53.16%.

These results suggest that averaged word embeddings can be useful for document classification, but adding more complex document representations does not necessarily improve performance.

**One Limitation of the Comparison**

One limitation is that the study focused on movie-review sentiment classification rather than SMS spam detection. Movie reviews are generally longer and contain different language patterns from short SMS messages. Therefore, the results cannot automatically be applied to spam classification.

Additionally, the Paragraph Vector result is a comparison with a different document representation approach, rather than a fully controlled comparison using the same classifier and experimental settings.

**Conclusion**

This case study demonstrates that Word2Vec can be used to transform words into document representations for text classification. However, its effectiveness depends on the dataset, the classification task, and the representation method used.

---

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781. https://arxiv.org/abs/1301.3781

2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* Advances in Neural Information Processing Systems (NeurIPS), 26. https://arxiv.org/abs/1310.4546

3. Michel, P., Ravichander, A., & Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.* Proceedings of the 2nd Workshop on Representation Learning for NLP, 235–240. https://aclanthology.org/W17-2628/

4. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, 142–150. https://aclanthology.org/P11-1015/

5. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press. https://nlp.stanford.edu/IR-book/

6. Scikit-learn Developers. *TfidfVectorizer Documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Define a Word Embedding

A **word embedding** is a numerical representation of a word as a vector of real numbers. It allows computers to process words mathematically and learn relationships between words based on their surrounding contexts. Words that appear in similar contexts can have similar vector representations.

A **dense word embedding**, such as Word2Vec, represents each word using a relatively small number of learned numerical values. For example, when `vector_size=50`, each word is represented by 50 coordinates. These coordinates are learned during training, and each coordinate does not normally have an individual human-readable meaning.

In contrast, a **sparse TF-IDF document vector** represents a document using a vocabulary of terms. Each coordinate corresponds to a specific vocabulary term, and its value indicates how important that term is in the document relative to the collection of documents. Most coordinates are zero because a document contains only a small portion of the entire vocabulary.

| Feature | Dense Word Embedding | Sparse TF-IDF Document Vector |
|---|---|---|
| Representation | Dense numerical vector | Sparse numerical vector |
| Coordinates | Learned numerical features | Individual vocabulary terms |
| Example | A word represented by 50 numbers | A document represented by thousands of vocabulary columns |
| Nonzero values | Usually all coordinates | Usually only a few coordinates |
| Main purpose | Capture relationships between words | Measure the importance of terms in documents |

**Example:** In Word2Vec, the word `free` might have a vector such as `[0.25, 0.81, 0.42, 0.63, ...]`. Each coordinate represents a learned numerical feature. In TF-IDF, a document containing the word `free` may have a nonzero value in the coordinate assigned to `free`, representing its TF-IDF weight.

Therefore, Word2Vec focuses on learning word representations from context, while TF-IDF focuses on measuring the importance of words in documents.

---

### 2. Explain How Word2Vec Learns from Surrounding Words

Word2Vec is a machine learning technique that learns numerical word representations by predicting words based on their surrounding context. It uses the distributional hypothesis, which suggests that words appearing in similar contexts tend to have related meanings or uses.

Word2Vec has two main architectures: Continuous Bag of Words (CBOW) and Skip-gram.

**Continuous Bag of Words (CBOW)**

CBOW predicts a target word using the surrounding words as input. It combines the context words to predict the missing center word.

**Skip-gram**

Skip-gram works in the opposite direction. It takes the center word as input and predicts the surrounding context words.

**Example sentence:**

"The student reads an interesting book."

Assume that the target word is `interesting` and the context window contains two words on each side.

| Method | Input | Prediction Target |
|---|---|---|
| CBOW | `student`, `reads`, `an`, `book` | `interesting` |
| Skip-gram | `interesting` | `student`, `reads`, `an`, `book` |

During training, Word2Vec adjusts its internal numerical parameters to improve its word predictions. Words that frequently appear in similar contexts can develop similar vector representations.

The two architectures therefore learn word relationships using different prediction directions. CBOW predicts a word from its context, while Skip-gram predicts the context from a word.

**Conclusion:** Both methods learn from the surrounding words, but they use different training objectives to produce word embeddings.

---

### 3. Define Cosine Similarity

**Cosine similarity** is a mathematical measure used to calculate how similar two nonzero vectors are by comparing the angle between them. It is commonly used in NLP to measure the similarity between word embeddings.

The formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- \(A\cdot B\) is the dot product of the two vectors.
- \(\|A\|\) is the length (magnitude) of vector A.
- \(\|B\|\) is the length (magnitude) of vector B.

The similarity score generally ranges from -1 to 1:

| Score | Meaning |
|---|---|
| 1 | Same direction; maximum similarity |
| 0 | Perpendicular vectors; no directional similarity |
| -1 | Opposite directions |

**Worked Example**

Consider two vectors:

\[
A=(1,2), \quad B=(2,4)
\]

**Step 1: Calculate the dot product.**

\[
A\cdot B=(1\times2)+(2\times4)
\]

\[
=2+8=10
\]

**Step 2: Calculate the magnitude of A.**

\[
\|A\|=\sqrt{1^2+2^2}
=\sqrt{5}
\]

**Step 3: Calculate the magnitude of B.**

\[
\|B\|=\sqrt{2^2+4^2}
=\sqrt{20}
\]

**Step 4: Apply the formula.**

\[
\text{Cosine Similarity}=
\frac{10}{\sqrt{5}\times\sqrt{20}}
\]

\[
=\frac{10}{\sqrt{100}}
=\frac{10}{10}=1
\]

Therefore, the cosine similarity is **1**, meaning that the two vectors point in exactly the same direction.

**Why can words with different meanings become nearest neighbors?**

Word2Vec learns relationships from surrounding contexts, not only from dictionary definitions. Therefore, two words do not need to be synonyms to have similar vectors.

For example, in promotional SMS messages, the words `free` and `win` may frequently appear near words such as `prize`, `claim`, and `offer`. As a result, their vectors may become similar even though they have different meanings.

This shows that Word2Vec can capture contextual associations, not just synonyms.

**Conclusion:** Cosine similarity helps identify words with similar vector directions. However, a high similarity score does not always mean that two words have exactly the same meaning.

---

### 4. Explain Word2Vec Parameters

Word2Vec has several important parameters that control how word embeddings are learned during training.

| Parameter | Meaning | Project Value |
|---|---|---:|
| `vector_size` | Determines the number of numerical coordinates in each word vector. | 50 |
| `window` | Determines the maximum distance between a target word and surrounding context words. | 3 |
| `min_count` | Sets the minimum number of times a word must appear to be included in the vocabulary. | 2 |
| `epochs` | Determines how many times the model processes the entire training corpus. | 20 |

**1. vector_size**

The `vector_size` parameter controls the dimensionality of each word vector. For example, `vector_size=50` means that every known word is represented by 50 numerical coordinates.

A larger vector size can capture more information, but it also requires more memory and training time.

**2. window**

The `window` parameter controls how many surrounding word positions are considered when learning context relationships.

For example, with `window=3`, Word2Vec can examine up to three words before and three words after a target word.

**3. min_count**

The `min_count` parameter determines the minimum frequency required for a word to enter the vocabulary.

For example, with `min_count=2`, a word must appear at least twice in the training corpus to receive a vector. Words appearing only once are excluded.

**4. epochs**

The `epochs` parameter determines how many complete passes the model makes over the training data.

For example, `epochs=20` means the model processes the training examples 20 times to learn its word representations.

**How Corpus Size, Word Frequency, and Language Affect Word Vectors**

- **Corpus size:** A larger corpus provides more examples of how words are used in different contexts. This can help the model learn more useful and reliable vectors.
- **Word frequency:** Frequently occurring words have more training examples. Rare words may not receive enough contextual information to develop reliable vectors. If a word appears fewer times than `min_count`, it will not receive a vector.
- **Language:** Different languages have different vocabulary structures, grammar rules, and word forms. Languages with rich morphology may contain many variations of the same basic word. Tokenization and preprocessing can therefore affect vocabulary coverage and embedding quality.

For example, the English words `play`, `plays`, and `playing` may be treated as separate tokens unless additional preprocessing is applied.

**Conclusion:** The quality of Word2Vec embeddings depends on appropriate parameter settings and the amount, frequency, and language characteristics of the training text.

---

### 5. Explain How to Average Word Vectors

Word2Vec produces a separate vector for each known word. However, a machine learning classifier needs one fixed-size numerical representation for each SMS message.

One solution is to average all the known word vectors in a message to produce a single message vector.

The formula is:

\[
\text{Message Vector}=
\frac{v_1+v_2+\cdots+v_n}{n}
\]

Where:

- \(v_1,v_2,\ldots,v_n\) are the word vectors.
- \(n\) is the number of known word vectors.

**Example**

Suppose we have two word vectors:

\[
v_{\text{good}}=(2,0,4)
\]

\[
v_{\text{great}}=(0,2,2)
\]

Their average is:

\[
\frac{(2,0,4)+(0,2,2)}{2}
\]

\[
=\frac{(2,2,6)}{2}
\]

\[
=(1,1,3)
\]

Therefore, the resulting message vector is:

\[
(1,1,3)
\]

**What Information Does Averaging Lose?**

Averaging loses word order because it treats the message as an unordered collection of word vectors.

For example:

- Message 1: `good not bad`
- Message 2: `bad not good`

Both messages contain the same words. Therefore, averaging their word vectors produces the same message vector, even though word order can affect interpretation.

Averaging can also dilute the contribution of important words. For example, a strong spam-related word may have less influence when combined with many ordinary words.

**How to Handle Messages with No Known Words**

Sometimes all the words in a message are absent from the Word2Vec vocabulary. This is called an out-of-vocabulary problem.

In this situation, I would return a zero vector with the same dimensionality as the Word2Vec embeddings.

For example, if `vector_size=50`, the message would receive a vector containing 50 zeros.

This keeps the input dimensions consistent for the classifier. However, the zero vector contains no useful word information, so the prediction may be less reliable.

**Conclusion:** Averaging provides a simple way to convert messages of different lengths into fixed-size vectors, but it loses word order and some important contextual information.

---

### 6. Why Should Word2Vec and TF-IDF Be Fitted on Training Text?

Word2Vec and TF-IDF should both be fitted using training text only to prevent **data leakage**.

Data leakage occurs when information from the test dataset influences the model during training. This can make evaluation results appear better than the model's actual performance on unseen data.

**Why Fit Word2Vec on Training Text Only?**

Word2Vec learns word representations from the surrounding words in its training corpus. If test messages are included, their vocabulary and word relationships can influence the learned embeddings.

Therefore, Word2Vec should be trained using only the training messages. The same fitted word vectors should then be used to transform both training and test messages.

**Why Fit TF-IDF on Training Text Only?**

TF-IDF learns its vocabulary and document-frequency statistics from the documents used during fitting.

If the test messages are included during fitting, information about the test vocabulary and term frequencies can influence the representation.

Therefore, the correct process is:

1. Fit TF-IDF using the training text.
2. Transform the training text.
3. Transform the test text using the same fitted vectorizer.

**How to Design a Fair Comparison**

To measure the effect of changing the text representation while keeping the classifier fixed, I would use the same training and test split and the same classification algorithm for both representations.

For example:

| Experiment | Text Representation | Classifier |
|---|---|---|
| Model A | Mean Word2Vec CBOW vectors | Logistic Regression |
| Model B | TF-IDF | Logistic Regression |

Both models should use:

- The same training messages.
- The same test messages.
- The same labels.
- The same Logistic Regression settings.
- The same evaluation metrics.

For this assignment, `class_weight="balanced"` and `random_state=7` should be used for both Logistic Regression models.

The results can then be compared using accuracy, spam precision, spam recall, spam F1, and false alarms.

If the results are different, the difference provides evidence about how the two text representations perform with the same classifier and evaluation data.

**Conclusion:** Fitting representations on training data only prevents data leakage, while keeping the classifier fixed provides a fairer comparison of TF-IDF and Word2Vec representations.

---

### 7. Case Study: Word Embeddings for Sentiment Classification

**Research Paper:**

Michel, P., Ravichander, A., and Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.*

**Dataset**

The researchers used the IMDb Movie Reviews Dataset for document-level binary sentiment classification. The task was to classify movie reviews as positive or negative.

**Embedding Method**

The researchers used pretrained Word2Vec embeddings trained on the Google News dataset. They represented each document by averaging the word vectors belonging to that document. This representation was called Average Word2Vec (Aw2v).

They also investigated Persistent Homology (PH), a method for representing the geometric structure of word vectors within documents.

**Baseline and Experimental Comparison**

The researchers compared several approaches, including average Word2Vec representations, Persistent Homology representations, their combination, and a Paragraph Vector approach.

The reported IMDb accuracy results were:

| Model | Accuracy |
|---|---:|
| Paragraph Vector | 92.58% |
| Persistent Homology + Logistic Regression | 53.16% |
| Average Word2Vec + Logistic Regression | 82.94% |
| Average Word2Vec + Persistent Homology + Logistic Regression | 83.08% |

**Results and Interpretation**

Average Word2Vec with Logistic Regression achieved 82.94% accuracy, showing that averaged word embeddings can provide useful information for sentiment classification.

The combination of Average Word2Vec and Persistent Homology achieved 83.08%, which was only a small improvement over Average Word2Vec alone.

The Paragraph Vector approach achieved the highest reported accuracy of 92.58%. Persistent Homology alone performed poorly, with an accuracy of 53.16%.

These results suggest that averaged word embeddings can be useful for document classification, but adding more complex document representations does not necessarily improve performance.

**One Limitation of the Comparison**

One limitation is that the study focused on movie-review sentiment classification rather than SMS spam detection. Movie reviews are generally longer and contain different language patterns from short SMS messages. Therefore, the results cannot automatically be applied to spam classification.

Additionally, the Paragraph Vector result is a comparison with a different document representation approach, rather than a fully controlled comparison using the same classifier and experimental settings.

**Conclusion**

This case study demonstrates that Word2Vec can be used to transform words into document representations for text classification. However, its effectiveness depends on the dataset, the classification task, and the representation method used.

---

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781. https://arxiv.org/abs/1301.3781

2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* Advances in Neural Information Processing Systems (NeurIPS), 26. https://arxiv.org/abs/1310.4546

3. Michel, P., Ravichander, A., & Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.* Proceedings of the 2nd Workshop on Representation Learning for NLP, 235–240. https://aclanthology.org/W17-2628/

4. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, 142–150. https://aclanthology.org/P11-1015/

5. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press. https://nlp.stanford.edu/IR-book/

6. Scikit-learn Developers. *TfidfVectorizer Documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Define a Word Embedding

A **word embedding** is a numerical representation of a word as a vector of real numbers. It allows computers to process words mathematically and learn relationships between words based on their surrounding contexts. Words that appear in similar contexts can have similar vector representations.

A **dense word embedding**, such as Word2Vec, represents each word using a relatively small number of learned numerical values. For example, when `vector_size=50`, each word is represented by 50 coordinates. These coordinates are learned during training, and each coordinate does not normally have an individual human-readable meaning.

In contrast, a **sparse TF-IDF document vector** represents a document using a vocabulary of terms. Each coordinate corresponds to a specific vocabulary term, and its value indicates how important that term is in the document relative to the collection of documents. Most coordinates are zero because a document contains only a small portion of the entire vocabulary.

| Feature | Dense Word Embedding | Sparse TF-IDF Document Vector |
|---|---|---|
| Representation | Dense numerical vector | Sparse numerical vector |
| Coordinates | Learned numerical features | Individual vocabulary terms |
| Example | A word represented by 50 numbers | A document represented by thousands of vocabulary columns |
| Nonzero values | Usually all coordinates | Usually only a few coordinates |
| Main purpose | Capture relationships between words | Measure the importance of terms in documents |

**Example:** In Word2Vec, the word `free` might have a vector such as `[0.25, 0.81, 0.42, 0.63, ...]`. Each coordinate represents a learned numerical feature. In TF-IDF, a document containing the word `free` may have a nonzero value in the coordinate assigned to `free`, representing its TF-IDF weight.

Therefore, Word2Vec focuses on learning word representations from context, while TF-IDF focuses on measuring the importance of words in documents.

---

### 2. Explain How Word2Vec Learns from Surrounding Words

Word2Vec is a machine learning technique that learns numerical word representations by predicting words based on their surrounding context. It uses the distributional hypothesis, which suggests that words appearing in similar contexts tend to have related meanings or uses.

Word2Vec has two main architectures: Continuous Bag of Words (CBOW) and Skip-gram.

**Continuous Bag of Words (CBOW)**

CBOW predicts a target word using the surrounding words as input. It combines the context words to predict the missing center word.

**Skip-gram**

Skip-gram works in the opposite direction. It takes the center word as input and predicts the surrounding context words.

**Example sentence:**

"The student reads an interesting book."

Assume that the target word is `interesting` and the context window contains two words on each side.

| Method | Input | Prediction Target |
|---|---|---|
| CBOW | `student`, `reads`, `an`, `book` | `interesting` |
| Skip-gram | `interesting` | `student`, `reads`, `an`, `book` |

During training, Word2Vec adjusts its internal numerical parameters to improve its word predictions. Words that frequently appear in similar contexts can develop similar vector representations.

The two architectures therefore learn word relationships using different prediction directions. CBOW predicts a word from its context, while Skip-gram predicts the context from a word.

**Conclusion:** Both methods learn from the surrounding words, but they use different training objectives to produce word embeddings.

---

### 3. Define Cosine Similarity

**Cosine similarity** is a mathematical measure used to calculate how similar two nonzero vectors are by comparing the angle between them. It is commonly used in NLP to measure the similarity between word embeddings.

The formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- \(A\cdot B\) is the dot product of the two vectors.
- \(\|A\|\) is the length (magnitude) of vector A.
- \(\|B\|\) is the length (magnitude) of vector B.

The similarity score generally ranges from -1 to 1:

| Score | Meaning |
|---|---|
| 1 | Same direction; maximum similarity |
| 0 | Perpendicular vectors; no directional similarity |
| -1 | Opposite directions |

**Worked Example**

Consider two vectors:

\[
A=(1,2), \quad B=(2,4)
\]

**Step 1: Calculate the dot product.**

\[
A\cdot B=(1\times2)+(2\times4)
\]

\[
=2+8=10
\]

**Step 2: Calculate the magnitude of A.**

\[
\|A\|=\sqrt{1^2+2^2}
=\sqrt{5}
\]

**Step 3: Calculate the magnitude of B.**

\[
\|B\|=\sqrt{2^2+4^2}
=\sqrt{20}
\]

**Step 4: Apply the formula.**

\[
\text{Cosine Similarity}=
\frac{10}{\sqrt{5}\times\sqrt{20}}
\]

\[
=\frac{10}{\sqrt{100}}
=\frac{10}{10}=1
\]

Therefore, the cosine similarity is **1**, meaning that the two vectors point in exactly the same direction.

**Why can words with different meanings become nearest neighbors?**

Word2Vec learns relationships from surrounding contexts, not only from dictionary definitions. Therefore, two words do not need to be synonyms to have similar vectors.

For example, in promotional SMS messages, the words `free` and `win` may frequently appear near words such as `prize`, `claim`, and `offer`. As a result, their vectors may become similar even though they have different meanings.

This shows that Word2Vec can capture contextual associations, not just synonyms.

**Conclusion:** Cosine similarity helps identify words with similar vector directions. However, a high similarity score does not always mean that two words have exactly the same meaning.

---

### 4. Explain Word2Vec Parameters

Word2Vec has several important parameters that control how word embeddings are learned during training.

| Parameter | Meaning | Project Value |
|---|---|---:|
| `vector_size` | Determines the number of numerical coordinates in each word vector. | 50 |
| `window` | Determines the maximum distance between a target word and surrounding context words. | 3 |
| `min_count` | Sets the minimum number of times a word must appear to be included in the vocabulary. | 2 |
| `epochs` | Determines how many times the model processes the entire training corpus. | 20 |

**1. vector_size**

The `vector_size` parameter controls the dimensionality of each word vector. For example, `vector_size=50` means that every known word is represented by 50 numerical coordinates.

A larger vector size can capture more information, but it also requires more memory and training time.

**2. window**

The `window` parameter controls how many surrounding word positions are considered when learning context relationships.

For example, with `window=3`, Word2Vec can examine up to three words before and three words after a target word.

**3. min_count**

The `min_count` parameter determines the minimum frequency required for a word to enter the vocabulary.

For example, with `min_count=2`, a word must appear at least twice in the training corpus to receive a vector. Words appearing only once are excluded.

**4. epochs**

The `epochs` parameter determines how many complete passes the model makes over the training data.

For example, `epochs=20` means the model processes the training examples 20 times to learn its word representations.

**How Corpus Size, Word Frequency, and Language Affect Word Vectors**

- **Corpus size:** A larger corpus provides more examples of how words are used in different contexts. This can help the model learn more useful and reliable vectors.
- **Word frequency:** Frequently occurring words have more training examples. Rare words may not receive enough contextual information to develop reliable vectors. If a word appears fewer times than `min_count`, it will not receive a vector.
- **Language:** Different languages have different vocabulary structures, grammar rules, and word forms. Languages with rich morphology may contain many variations of the same basic word. Tokenization and preprocessing can therefore affect vocabulary coverage and embedding quality.

For example, the English words `play`, `plays`, and `playing` may be treated as separate tokens unless additional preprocessing is applied.

**Conclusion:** The quality of Word2Vec embeddings depends on appropriate parameter settings and the amount, frequency, and language characteristics of the training text.

---

### 5. Explain How to Average Word Vectors

Word2Vec produces a separate vector for each known word. However, a machine learning classifier needs one fixed-size numerical representation for each SMS message.

One solution is to average all the known word vectors in a message to produce a single message vector.

The formula is:

\[
\text{Message Vector}=
\frac{v_1+v_2+\cdots+v_n}{n}
\]

Where:

- \(v_1,v_2,\ldots,v_n\) are the word vectors.
- \(n\) is the number of known word vectors.

**Example**

Suppose we have two word vectors:

\[
v_{\text{good}}=(2,0,4)
\]

\[
v_{\text{great}}=(0,2,2)
\]

Their average is:

\[
\frac{(2,0,4)+(0,2,2)}{2}
\]

\[
=\frac{(2,2,6)}{2}
\]

\[
=(1,1,3)
\]

Therefore, the resulting message vector is:

\[
(1,1,3)
\]

**What Information Does Averaging Lose?**

Averaging loses word order because it treats the message as an unordered collection of word vectors.

For example:

- Message 1: `good not bad`
- Message 2: `bad not good`

Both messages contain the same words. Therefore, averaging their word vectors produces the same message vector, even though word order can affect interpretation.

Averaging can also dilute the contribution of important words. For example, a strong spam-related word may have less influence when combined with many ordinary words.

**How to Handle Messages with No Known Words**

Sometimes all the words in a message are absent from the Word2Vec vocabulary. This is called an out-of-vocabulary problem.

In this situation, I would return a zero vector with the same dimensionality as the Word2Vec embeddings.

For example, if `vector_size=50`, the message would receive a vector containing 50 zeros.

This keeps the input dimensions consistent for the classifier. However, the zero vector contains no useful word information, so the prediction may be less reliable.

**Conclusion:** Averaging provides a simple way to convert messages of different lengths into fixed-size vectors, but it loses word order and some important contextual information.

---

### 6. Why Should Word2Vec and TF-IDF Be Fitted on Training Text?

Word2Vec and TF-IDF should both be fitted using training text only to prevent **data leakage**.

Data leakage occurs when information from the test dataset influences the model during training. This can make evaluation results appear better than the model's actual performance on unseen data.

**Why Fit Word2Vec on Training Text Only?**

Word2Vec learns word representations from the surrounding words in its training corpus. If test messages are included, their vocabulary and word relationships can influence the learned embeddings.

Therefore, Word2Vec should be trained using only the training messages. The same fitted word vectors should then be used to transform both training and test messages.

**Why Fit TF-IDF on Training Text Only?**

TF-IDF learns its vocabulary and document-frequency statistics from the documents used during fitting.

If the test messages are included during fitting, information about the test vocabulary and term frequencies can influence the representation.

Therefore, the correct process is:

1. Fit TF-IDF using the training text.
2. Transform the training text.
3. Transform the test text using the same fitted vectorizer.

**How to Design a Fair Comparison**

To measure the effect of changing the text representation while keeping the classifier fixed, I would use the same training and test split and the same classification algorithm for both representations.

For example:

| Experiment | Text Representation | Classifier |
|---|---|---|
| Model A | Mean Word2Vec CBOW vectors | Logistic Regression |
| Model B | TF-IDF | Logistic Regression |

Both models should use:

- The same training messages.
- The same test messages.
- The same labels.
- The same Logistic Regression settings.
- The same evaluation metrics.

For this assignment, `class_weight="balanced"` and `random_state=7` should be used for both Logistic Regression models.

The results can then be compared using accuracy, spam precision, spam recall, spam F1, and false alarms.

If the results are different, the difference provides evidence about how the two text representations perform with the same classifier and evaluation data.

**Conclusion:** Fitting representations on training data only prevents data leakage, while keeping the classifier fixed provides a fairer comparison of TF-IDF and Word2Vec representations.

---

### 7. Case Study: Word Embeddings for Sentiment Classification

**Research Paper:**

Michel, P., Ravichander, A., and Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.*

**Dataset**

The researchers used the IMDb Movie Reviews Dataset for document-level binary sentiment classification. The task was to classify movie reviews as positive or negative.

**Embedding Method**

The researchers used pretrained Word2Vec embeddings trained on the Google News dataset. They represented each document by averaging the word vectors belonging to that document. This representation was called Average Word2Vec (Aw2v).

They also investigated Persistent Homology (PH), a method for representing the geometric structure of word vectors within documents.

**Baseline and Experimental Comparison**

The researchers compared several approaches, including average Word2Vec representations, Persistent Homology representations, their combination, and a Paragraph Vector approach.

The reported IMDb accuracy results were:

| Model | Accuracy |
|---|---:|
| Paragraph Vector | 92.58% |
| Persistent Homology + Logistic Regression | 53.16% |
| Average Word2Vec + Logistic Regression | 82.94% |
| Average Word2Vec + Persistent Homology + Logistic Regression | 83.08% |

**Results and Interpretation**

Average Word2Vec with Logistic Regression achieved 82.94% accuracy, showing that averaged word embeddings can provide useful information for sentiment classification.

The combination of Average Word2Vec and Persistent Homology achieved 83.08%, which was only a small improvement over Average Word2Vec alone.

The Paragraph Vector approach achieved the highest reported accuracy of 92.58%. Persistent Homology alone performed poorly, with an accuracy of 53.16%.

These results suggest that averaged word embeddings can be useful for document classification, but adding more complex document representations does not necessarily improve performance.

**One Limitation of the Comparison**

One limitation is that the study focused on movie-review sentiment classification rather than SMS spam detection. Movie reviews are generally longer and contain different language patterns from short SMS messages. Therefore, the results cannot automatically be applied to spam classification.

Additionally, the Paragraph Vector result is a comparison with a different document representation approach, rather than a fully controlled comparison using the same classifier and experimental settings.

**Conclusion**

This case study demonstrates that Word2Vec can be used to transform words into document representations for text classification. However, its effectiveness depends on the dataset, the classification task, and the representation method used.

---

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781. https://arxiv.org/abs/1301.3781

2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* Advances in Neural Information Processing Systems (NeurIPS), 26. https://arxiv.org/abs/1310.4546

3. Michel, P., Ravichander, A., & Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.* Proceedings of the 2nd Workshop on Representation Learning for NLP, 235–240. https://aclanthology.org/W17-2628/

4. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, 142–150. https://aclanthology.org/P11-1015/

5. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press. https://nlp.stanford.edu/IR-book/

6. Scikit-learn Developers. *TfidfVectorizer Documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Define a Word Embedding

A **word embedding** is a numerical representation of a word as a vector of real numbers. It allows computers to process words mathematically and learn relationships between words based on their surrounding contexts. Words that appear in similar contexts can have similar vector representations.

A **dense word embedding**, such as Word2Vec, represents each word using a relatively small number of learned numerical values. For example, when `vector_size=50`, each word is represented by 50 coordinates. These coordinates are learned during training, and each coordinate does not normally have an individual human-readable meaning.

In contrast, a **sparse TF-IDF document vector** represents a document using a vocabulary of terms. Each coordinate corresponds to a specific vocabulary term, and its value indicates how important that term is in the document relative to the collection of documents. Most coordinates are zero because a document contains only a small portion of the entire vocabulary.

| Feature | Dense Word Embedding | Sparse TF-IDF Document Vector |
|---|---|---|
| Representation | Dense numerical vector | Sparse numerical vector |
| Coordinates | Learned numerical features | Individual vocabulary terms |
| Example | A word represented by 50 numbers | A document represented by thousands of vocabulary columns |
| Nonzero values | Usually all coordinates | Usually only a few coordinates |
| Main purpose | Capture relationships between words | Measure the importance of terms in documents |

**Example:** In Word2Vec, the word `free` might have a vector such as `[0.25, 0.81, 0.42, 0.63, ...]`. Each coordinate represents a learned numerical feature. In TF-IDF, a document containing the word `free` may have a nonzero value in the coordinate assigned to `free`, representing its TF-IDF weight.

Therefore, Word2Vec focuses on learning word representations from context, while TF-IDF focuses on measuring the importance of words in documents.

---

### 2. Explain How Word2Vec Learns from Surrounding Words

Word2Vec is a machine learning technique that learns numerical word representations by predicting words based on their surrounding context. It uses the distributional hypothesis, which suggests that words appearing in similar contexts tend to have related meanings or uses.

Word2Vec has two main architectures: Continuous Bag of Words (CBOW) and Skip-gram.

**Continuous Bag of Words (CBOW)**

CBOW predicts a target word using the surrounding words as input. It combines the context words to predict the missing center word.

**Skip-gram**

Skip-gram works in the opposite direction. It takes the center word as input and predicts the surrounding context words.

**Example sentence:**

"The student reads an interesting book."

Assume that the target word is `interesting` and the context window contains two words on each side.

| Method | Input | Prediction Target |
|---|---|---|
| CBOW | `student`, `reads`, `an`, `book` | `interesting` |
| Skip-gram | `interesting` | `student`, `reads`, `an`, `book` |

During training, Word2Vec adjusts its internal numerical parameters to improve its word predictions. Words that frequently appear in similar contexts can develop similar vector representations.

The two architectures therefore learn word relationships using different prediction directions. CBOW predicts a word from its context, while Skip-gram predicts the context from a word.

**Conclusion:** Both methods learn from the surrounding words, but they use different training objectives to produce word embeddings.

---

### 3. Define Cosine Similarity

**Cosine similarity** is a mathematical measure used to calculate how similar two nonzero vectors are by comparing the angle between them. It is commonly used in NLP to measure the similarity between word embeddings.

The formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:

- \(A\cdot B\) is the dot product of the two vectors.
- \(\|A\|\) is the length (magnitude) of vector A.
- \(\|B\|\) is the length (magnitude) of vector B.

The similarity score generally ranges from -1 to 1:

| Score | Meaning |
|---|---|
| 1 | Same direction; maximum similarity |
| 0 | Perpendicular vectors; no directional similarity |
| -1 | Opposite directions |

**Worked Example**

Consider two vectors:

\[
A=(1,2), \quad B=(2,4)
\]

**Step 1: Calculate the dot product.**

\[
A\cdot B=(1\times2)+(2\times4)
\]

\[
=2+8=10
\]

**Step 2: Calculate the magnitude of A.**

\[
\|A\|=\sqrt{1^2+2^2}
=\sqrt{5}
\]

**Step 3: Calculate the magnitude of B.**

\[
\|B\|=\sqrt{2^2+4^2}
=\sqrt{20}
\]

**Step 4: Apply the formula.**

\[
\text{Cosine Similarity}=
\frac{10}{\sqrt{5}\times\sqrt{20}}
\]

\[
=\frac{10}{\sqrt{100}}
=\frac{10}{10}=1
\]

Therefore, the cosine similarity is **1**, meaning that the two vectors point in exactly the same direction.

**Why can words with different meanings become nearest neighbors?**

Word2Vec learns relationships from surrounding contexts, not only from dictionary definitions. Therefore, two words do not need to be synonyms to have similar vectors.

For example, in promotional SMS messages, the words `free` and `win` may frequently appear near words such as `prize`, `claim`, and `offer`. As a result, their vectors may become similar even though they have different meanings.

This shows that Word2Vec can capture contextual associations, not just synonyms.

**Conclusion:** Cosine similarity helps identify words with similar vector directions. However, a high similarity score does not always mean that two words have exactly the same meaning.

---

### 4. Explain Word2Vec Parameters

Word2Vec has several important parameters that control how word embeddings are learned during training.

| Parameter | Meaning | Project Value |
|---|---|---:|
| `vector_size` | Determines the number of numerical coordinates in each word vector. | 50 |
| `window` | Determines the maximum distance between a target word and surrounding context words. | 3 |
| `min_count` | Sets the minimum number of times a word must appear to be included in the vocabulary. | 2 |
| `epochs` | Determines how many times the model processes the entire training corpus. | 20 |

**1. vector_size**

The `vector_size` parameter controls the dimensionality of each word vector. For example, `vector_size=50` means that every known word is represented by 50 numerical coordinates.

A larger vector size can capture more information, but it also requires more memory and training time.

**2. window**

The `window` parameter controls how many surrounding word positions are considered when learning context relationships.

For example, with `window=3`, Word2Vec can examine up to three words before and three words after a target word.

**3. min_count**

The `min_count` parameter determines the minimum frequency required for a word to enter the vocabulary.

For example, with `min_count=2`, a word must appear at least twice in the training corpus to receive a vector. Words appearing only once are excluded.

**4. epochs**

The `epochs` parameter determines how many complete passes the model makes over the training data.

For example, `epochs=20` means the model processes the training examples 20 times to learn its word representations.

**How Corpus Size, Word Frequency, and Language Affect Word Vectors**

- **Corpus size:** A larger corpus provides more examples of how words are used in different contexts. This can help the model learn more useful and reliable vectors.
- **Word frequency:** Frequently occurring words have more training examples. Rare words may not receive enough contextual information to develop reliable vectors. If a word appears fewer times than `min_count`, it will not receive a vector.
- **Language:** Different languages have different vocabulary structures, grammar rules, and word forms. Languages with rich morphology may contain many variations of the same basic word. Tokenization and preprocessing can therefore affect vocabulary coverage and embedding quality.

For example, the English words `play`, `plays`, and `playing` may be treated as separate tokens unless additional preprocessing is applied.

**Conclusion:** The quality of Word2Vec embeddings depends on appropriate parameter settings and the amount, frequency, and language characteristics of the training text.

---

### 5. Explain How to Average Word Vectors

Word2Vec produces a separate vector for each known word. However, a machine learning classifier needs one fixed-size numerical representation for each SMS message.

One solution is to average all the known word vectors in a message to produce a single message vector.

The formula is:

\[
\text{Message Vector}=
\frac{v_1+v_2+\cdots+v_n}{n}
\]

Where:

- \(v_1,v_2,\ldots,v_n\) are the word vectors.
- \(n\) is the number of known word vectors.

**Example**

Suppose we have two word vectors:

\[
v_{\text{good}}=(2,0,4)
\]

\[
v_{\text{great}}=(0,2,2)
\]

Their average is:

\[
\frac{(2,0,4)+(0,2,2)}{2}
\]

\[
=\frac{(2,2,6)}{2}
\]

\[
=(1,1,3)
\]

Therefore, the resulting message vector is:

\[
(1,1,3)
\]

**What Information Does Averaging Lose?**

Averaging loses word order because it treats the message as an unordered collection of word vectors.

For example:

- Message 1: `good not bad`
- Message 2: `bad not good`

Both messages contain the same words. Therefore, averaging their word vectors produces the same message vector, even though word order can affect interpretation.

Averaging can also dilute the contribution of important words. For example, a strong spam-related word may have less influence when combined with many ordinary words.

**How to Handle Messages with No Known Words**

Sometimes all the words in a message are absent from the Word2Vec vocabulary. This is called an out-of-vocabulary problem.

In this situation, I would return a zero vector with the same dimensionality as the Word2Vec embeddings.

For example, if `vector_size=50`, the message would receive a vector containing 50 zeros.

This keeps the input dimensions consistent for the classifier. However, the zero vector contains no useful word information, so the prediction may be less reliable.

**Conclusion:** Averaging provides a simple way to convert messages of different lengths into fixed-size vectors, but it loses word order and some important contextual information.

---

### 6. Why Should Word2Vec and TF-IDF Be Fitted on Training Text?

Word2Vec and TF-IDF should both be fitted using training text only to prevent **data leakage**.

Data leakage occurs when information from the test dataset influences the model during training. This can make evaluation results appear better than the model's actual performance on unseen data.

**Why Fit Word2Vec on Training Text Only?**

Word2Vec learns word representations from the surrounding words in its training corpus. If test messages are included, their vocabulary and word relationships can influence the learned embeddings.

Therefore, Word2Vec should be trained using only the training messages. The same fitted word vectors should then be used to transform both training and test messages.

**Why Fit TF-IDF on Training Text Only?**

TF-IDF learns its vocabulary and document-frequency statistics from the documents used during fitting.

If the test messages are included during fitting, information about the test vocabulary and term frequencies can influence the representation.

Therefore, the correct process is:

1. Fit TF-IDF using the training text.
2. Transform the training text.
3. Transform the test text using the same fitted vectorizer.

**How to Design a Fair Comparison**

To measure the effect of changing the text representation while keeping the classifier fixed, I would use the same training and test split and the same classification algorithm for both representations.

For example:

| Experiment | Text Representation | Classifier |
|---|---|---|
| Model A | Mean Word2Vec CBOW vectors | Logistic Regression |
| Model B | TF-IDF | Logistic Regression |

Both models should use:

- The same training messages.
- The same test messages.
- The same labels.
- The same Logistic Regression settings.
- The same evaluation metrics.

For this assignment, `class_weight="balanced"` and `random_state=7` should be used for both Logistic Regression models.

The results can then be compared using accuracy, spam precision, spam recall, spam F1, and false alarms.

If the results are different, the difference provides evidence about how the two text representations perform with the same classifier and evaluation data.

**Conclusion:** Fitting representations on training data only prevents data leakage, while keeping the classifier fixed provides a fairer comparison of TF-IDF and Word2Vec representations.

---

### 7. Case Study: Word Embeddings for Sentiment Classification

**Research Paper:**

Michel, P., Ravichander, A., and Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.*

**Dataset**

The researchers used the IMDb Movie Reviews Dataset for document-level binary sentiment classification. The task was to classify movie reviews as positive or negative.

**Embedding Method**

The researchers used pretrained Word2Vec embeddings trained on the Google News dataset. They represented each document by averaging the word vectors belonging to that document. This representation was called Average Word2Vec (Aw2v).

They also investigated Persistent Homology (PH), a method for representing the geometric structure of word vectors within documents.

**Baseline and Experimental Comparison**

The researchers compared several approaches, including average Word2Vec representations, Persistent Homology representations, their combination, and a Paragraph Vector approach.

The reported IMDb accuracy results were:

| Model | Accuracy |
|---|---:|
| Paragraph Vector | 92.58% |
| Persistent Homology + Logistic Regression | 53.16% |
| Average Word2Vec + Logistic Regression | 82.94% |
| Average Word2Vec + Persistent Homology + Logistic Regression | 83.08% |

**Results and Interpretation**

Average Word2Vec with Logistic Regression achieved 82.94% accuracy, showing that averaged word embeddings can provide useful information for sentiment classification.

The combination of Average Word2Vec and Persistent Homology achieved 83.08%, which was only a small improvement over Average Word2Vec alone.

The Paragraph Vector approach achieved the highest reported accuracy of 92.58%. Persistent Homology alone performed poorly, with an accuracy of 53.16%.

These results suggest that averaged word embeddings can be useful for document classification, but adding more complex document representations does not necessarily improve performance.

**One Limitation of the Comparison**

One limitation is that the study focused on movie-review sentiment classification rather than SMS spam detection. Movie reviews are generally longer and contain different language patterns from short SMS messages. Therefore, the results cannot automatically be applied to spam classification.

Additionally, the Paragraph Vector result is a comparison with a different document representation approach, rather than a fully controlled comparison using the same classifier and experimental settings.

**Conclusion**

This case study demonstrates that Word2Vec can be used to transform words into document representations for text classification. However, its effectiveness depends on the dataset, the classification task, and the representation method used.

---

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781. https://arxiv.org/abs/1301.3781

2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* Advances in Neural Information Processing Systems (NeurIPS), 26. https://arxiv.org/abs/1310.4546

3. Michel, P., Ravichander, A., & Rijhwani, S. (2017). *Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations.* Proceedings of the 2nd Workshop on Representation Learning for NLP, 235–240. https://aclanthology.org/W17-2628/

4. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, 142–150. https://aclanthology.org/P11-1015/

5. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press. https://nlp.stanford.edu/IR-book/

6. Scikit-learn Developers. *TfidfVectorizer Documentation.* https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
z