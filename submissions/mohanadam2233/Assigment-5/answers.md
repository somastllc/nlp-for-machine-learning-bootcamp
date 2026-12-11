# Part A – Research: Word Embeddings and Word2Vec

## 1. Word embeddings and TF-IDF document vectors

A **word embedding** is a numerical representation of a word as a relatively small, dense vector of real numbers. The values are learned from text, usually by training a model to use the contexts in which words appear. Words used in similar contexts tend to acquire similar vector representations.

For example:

```text
teacher = [0.12, -0.31, 0.08, ..., 0.24]
```

The numbers are learned parameters. A coordinate such as `0.12` is not normally a named feature such as “education.” It is one component of a distributed representation; useful information is carried by patterns across the vector.

A **TF-IDF document vector** represents a document using a vocabulary of terms. Each coordinate corresponds to a particular word or feature, and its value indicates how important that term is in the document relative to the collection. A term that occurs in a document but is uncommon across the collection can receive a higher weight.

For example, if the vocabulary is `[football, lecture, teacher, goal]`, a document might be:

```text
[0.80, 0.00, 0.00, 0.60]
```

The first coordinate is the TF-IDF weight for `football`; the fourth is the weight for `goal`. The zeros mean that `lecture` and `teacher` do not occur in the document.

| Feature | Dense word embedding | Sparse TF-IDF document vector |
|---|---|---|
| Represents | Usually one word | A whole document or message |
| Dimensions | A selected, relatively small number, such as 100 or 300 | Often one dimension per vocabulary term; potentially thousands |
| Values | Learned real numbers | Term-frequency and inverse-document-frequency weights |
| Coordinate meaning | A latent component with no simple independent label | A known term or n-gram |
| Typical pattern | Most coordinates are non-zero | Most coordinates are zero |

An embedding can place words with similar usage near one another. TF-IDF mainly records which terms occur and how distinctive they are. TF-IDF does not automatically understand that `car` and `automobile` can have similar meanings.

## 2. How Word2Vec learns from surrounding words

**Word2Vec** is a family of shallow neural-network methods that learns word vectors by predicting relationships between words in a context window. During training, the model repeatedly receives examples from sentences and adjusts its internal weights to make predictions more accurate. The learned weights in the model's projection/hidden layer are used as the word embeddings.

Word2Vec has two main approaches:

- **CBOW (Continuous Bag of Words):** uses surrounding context words to predict the missing or central word.
- **Skip-gram:** uses the central word to predict surrounding context words.

Consider this example sentence:

> The curious student reads useful books.

Assume a context window of two words on each side of the target.

### CBOW example

If `reads` is the target word:

```text
Input context:  curious, student, useful, books
Prediction:     reads
```

CBOW combines information from the context words and predicts the central word.

### Skip-gram example

For the same target:

```text
Input:               reads
Prediction targets:  curious, student, useful, books
```

Skip-gram uses the central word to predict the surrounding words. Training repeats this process for many target positions and sentences. Words that occur in similar contexts tend to receive vectors that are close in the learned space. For example, `teacher` and `student` may be related because they often occur in overlapping educational contexts, although they do not mean the same thing.

CBOW generally predicts a word from several context words and is often computationally faster. Skip-gram creates predictions from a word to its context and can be useful for less frequent words when enough training examples are available. The original Word2Vec paper introduced and evaluated these architectures for learning continuous word representations from large text collections (Mikolov et al., 2013).

## 3. Cosine similarity

**Cosine similarity** measures how similar the directions of two non-zero vectors are. It is calculated as the dot product divided by the product of the vectors' magnitudes:

\[
\operatorname{cosine}(A,B)=\frac{A \cdot B}{\|A\|\|B\|}
\]

The result is between -1 and 1:

- `1`: vectors point in the same direction.
- `0`: vectors are perpendicular.
- `-1`: vectors point in opposite directions.

### Worked calculation

Let:

\[
A=[1,2], \qquad B=[2,1]
\]

Dot product:

\[
A\cdot B=(1\times2)+(2\times1)=4
\]

Magnitudes:

\[
\|A\|=\sqrt{1^2+2^2}=\sqrt{5}
\]

\[
\|B\|=\sqrt{2^2+1^2}=\sqrt{5}
\]

Cosine similarity:

\[
\operatorname{cosine}(A,B)=\frac{4}{\sqrt{5}\times\sqrt{5}}=\frac{4}{5}=0.8
\]

The similarity is **0.8**, indicating that the vectors point in fairly similar directions.

In Word2Vec, cosine similarity is often used to find the nearest neighbors of a word vector. Words with different meanings can become close neighbors when they appear in similar contexts. For example, `cat` and `dog` are different animals, but both occur in contexts involving pets, food, owners, and veterinarians. A model may therefore place their vectors near each other. This does not make them synonyms; it means their patterns of usage are similar.

A standard Word2Vec model normally learns one vector for each word form. If a word has several meanings, such as `bank` in “river bank” and “bank account,” its single vector may combine evidence from those different uses. Its nearest neighbors may reflect the dominant contexts in the training corpus rather than one precise meaning.

## 4. Important Word2Vec training parameters

| Parameter | What it controls | Practical effect |
|---|---|---|
| `vector_size` | Number of dimensions in each word vector | Larger vectors can represent more patterns, but require more data and computation. |
| `window` | Maximum context distance around a target word | A smaller window emphasizes nearby context; a larger window includes more distant context. |
| `min_count` | Minimum number of occurrences required for a word to remain in the vocabulary | Words below the threshold are ignored, reducing rare-word noise but potentially removing useful terms. |
| `epochs` | Number of complete training passes over the corpus | More passes allow more updates, but increase training time and may overfit a small corpus. |

### Corpus size

Word2Vec learns from repeated examples of words appearing in context. A large, varied corpus normally provides more examples and more reliable context patterns. A very small corpus may not contain enough examples for stable vectors, especially for uncommon words. Increasing `vector_size` does not automatically improve a model: a high-dimensional vector trained on too little text may be poorly estimated.

### Word frequency

Common words appear in many contexts and usually receive more training updates. Rare words may have too few examples to obtain reliable vectors. `min_count` removes words below a chosen frequency threshold. A high threshold reduces vocabulary size and training cost, but can remove names, technical terms, local expressions, or meaningful rare words. A low threshold retains more vocabulary but may also retain spelling errors and accidental tokens.

### Language and text characteristics

Language affects vocabulary quality and context examples. Languages with rich morphology may express one base word through many inflected forms. If these forms are treated as unrelated tokens, each may receive fewer training examples. Tokenization, spelling variation, diacritics, compound words, and writing conventions also affect the vocabulary.

For low-resource languages, there may be too little digitized text to learn reliable vectors for many words. Corpus quality matters as much as size: duplicated, noisy, or domain-mismatched text can teach unhelpful relationships. For languages with limited data, researchers may collect domain-relevant text, normalize spelling carefully, consider suitable morphological processing, or use a model with subword information. These choices should be adapted to the language rather than applied blindly.

## 5. Averaging word vectors into a message vector

A simple way to represent a complete message with Word2Vec is to retrieve the vector for each known word and calculate the **element-wise average**. If a message contains \(n\) known word vectors:

\[
\mathbf{m}=\frac{1}{n}\sum_{i=1}^{n}\mathbf{w}_i
\]

Here, \(\mathbf{w}_i\) is the vector for the \(i\)-th known word and \(\mathbf{m}\) is the message vector. A basic average gives each known word equal weight and does not consider word order.

### Example

Assume a small illustrative embedding with two dimensions:

```text
good = [1, 1]
not  = [-1, 0]
```

For the message **“not good”**:

\[
\mathbf{m}=\frac{[-1,0]+[1,1]}{2}=[0,0.5]
\]

This shows what averaging loses. “Not good” expresses a negative opinion, but the average does not preserve that `not` comes before and negates `good`. A different message containing the same words in a different order receives the same average. More generally, averaging can weaken negation, word order, emphasis, and the difference between important and unimportant words.

A practical implementation should tokenize the message and retrieve only words present in the Word2Vec vocabulary. It should average those vectors. If the message contains no known words, the program must not divide by zero. Possible approaches include:

1. Return a zero vector and add a separate indicator showing that no known words were found.
2. Use an explicit unknown-word representation if the model supports one.
3. Use a subword-based model that can construct representations for some words not seen as complete vocabulary entries.

The chosen policy should be applied consistently to training and test messages. A zero vector is a technical fallback, not a meaningful representation of the message.

## 6. Fitting Word2Vec and TF-IDF on training text

Both Word2Vec and TF-IDF learn information from the text used during fitting. Therefore, they should normally be fitted on the **training text only** when evaluating a model on a held-out test set.

For TF-IDF, fitting learns the vocabulary and inverse-document-frequency weights. If test documents are included during fitting, information about their vocabulary and term frequencies enters the representation before evaluation. Scikit-learn documents that `TfidfVectorizer.fit()` learns the vocabulary and IDF values from the documents supplied to it; `transform()` applies those learned values to new documents.

Word2Vec also learns from the text supplied during training. If test messages are included in its training corpus, the model has learned from words and contexts in the held-out data. Even without using test labels, this is a form of **transductive information leakage** when the experiment is intended to measure performance on unseen text.

A correct workflow is:

```text
1. Split the labelled dataset into training and test sets.
2. Fit TF-IDF using the training text only.
3. Train Word2Vec using the training text only.
4. Transform training and test text using the fitted representations.
5. Train the classifier using the training features and labels.
6. Evaluate on the held-out test features and labels.
```

For TF-IDF, use the same fitted vectorizer to transform the test messages. For Word2Vec, use the vectors learned from the training corpus to create message vectors for both sets. Words not found in the Word2Vec vocabulary need a consistent out-of-vocabulary policy.

### Designing a fair representation comparison

To measure the effect of changing the text representation rather than changing the classifier:

- Use the same training/test split for both representations.
- Use the same text-cleaning and tokenization policy where appropriate.
- Create one feature set using TF-IDF and another using averaged Word2Vec vectors.
- Train the **same classifier algorithm** on each feature set, using the same evaluation procedure.
- Keep classifier settings fixed for a direct controlled comparison, or tune both versions using the same cross-validation strategy and comparable search effort.
- Evaluate both systems with the same metrics, such as accuracy, precision, recall, and F1-score.
- Use a fixed random seed where applicable, and preferably repeat the experiment or use cross-validation to reduce dependence on one split.

For example:

```text
Experiment A: training text → TF-IDF → logistic regression
Experiment B: training text → Word2Vec averages → logistic regression
```

The classifier is unchanged; the representation is the main experimental difference. If Word2Vec is pre-trained on an external corpus, report the corpus and make clear that it was not trained using the held-out test set. A pre-trained model can be valid, but it is not the same condition as training Word2Vec only on the task's training text.

## 7. Case study: Word2Vec for classifying PISA problem-solving behaviour

### Study and purpose

Zhou, Ye, Zhang, Geng, Han, and Yang (2024) published *Investigating response behavior through TF-IDF and Word2vec text analysis: A case study of PISA 2012 problem-solving process data* in **Heliyon**. The researchers examined whether methods commonly used to represent text could also extract useful patterns from students' computer-recorded problem-solving actions.

This is a useful case study because the researchers compared Word2Vec with TF-IDF and evaluated the representations using classification models. The input was not ordinary written sentences. It consisted of sequences of actions recorded while students worked through an interactive problem-solving task. The researchers treated action types as word-like units.

### Dataset

The data came from the **climate-control problem-solving task (CP02501)** in the PISA 2012 computer-based assessment. Students interacted with a computer simulation by changing controls and observing changes in temperature and humidity. Their actions were recorded as sequences.

The dataset contained **16,763 samples**. The original responses had three score levels: incorrect, partially correct, and correct. For this study, the outcome was converted into a binary classification: partially correct responses were grouped with incorrect responses. There were 9,129 correct samples (about 54%); the remaining 46% were incorrect.

After preprocessing, the study identified **128 unique behaviours** in the action-sequence data.

### Embedding method

The researchers used **Word2Vec with the CBOW architecture**. Each action in a student's response sequence was treated like a word. Word2Vec learned a 100-dimensional vector for each behaviour. To create one vector for a complete sequence, the researchers averaged the vectors of the behaviours in that sequence.

The researchers selected CBOW partly because the dataset was relatively small and CBOW predicts a central item from its context, requiring one central-word prediction per training example. They also used TF-IDF to create a second representation of the behaviour sequences.

### Baseline and classification comparison

The study used **TF-IDF as the main comparison representation** for Word2Vec. It also used logistic regression in an initial analysis of extracted behaviour features. For supervised prediction, the researchers compared TF-IDF and Word2Vec with three classifier families: K-nearest neighbours (KNN), support vector machines (SVM), and random forest. They selected model hyperparameters using grid search with five-fold cross-validation.

The table shows the reported results as **TF-IDF / Word2Vec** for each classifier.

| Classifier | F1-score | Accuracy |
|---|---:|---:|
| Logistic regression | 0.8169 / 0.8224 | 0.7993 / 0.8017 |
| KNN | 0.8008 / 0.8187 | 0.7814 / 0.7948 |
| SVM | 0.8160 / 0.8312 | 0.7987 / 0.8091 |
| Random forest | 0.8419 / 0.8221 | 0.8231 / 0.8020 |

Word2Vec performed better than TF-IDF with logistic regression, KNN, and SVM on F1-score and accuracy. However, **TF-IDF with random forest achieved the strongest overall result** in the table, with an F1-score of 0.8419 and accuracy of 0.8231. Word2Vec with random forest achieved an F1-score of 0.8221 and accuracy of 0.8020. Therefore, the study does not show that Word2Vec is always better than TF-IDF. The outcome depends on the classifier and dataset.

The study also found that Word2Vec placed related problem-solving actions near one another in vector space. For example, actions involving changes to one control while leaving other controls unchanged had high similarities with other actions of the same general strategy. This suggests that Word2Vec captured relationships between action patterns, not just their raw counts.

### One limitation of the comparison

One limitation is the **specificity of the dataset**. The experiment used action sequences from one PISA climate-control task, rather than a broad collection of ordinary messages or documents. Actions in a controlled simulation have a different structure from natural-language words, and the results may not transfer directly to sentiment analysis, spam detection, or other text-classification tasks.

A second point is that the study compared several classifier families and used grid search to select hyperparameters. This is useful for practical model selection, but it means the best result is not a pure, universal test of the representation alone. For a stricter representation-only comparison, the same classifier, data split, preprocessing, and fixed evaluation settings should be used for both TF-IDF and Word2Vec. The study is still valuable evidence that Word2Vec can represent relationships in sequential behaviour data, while also showing that TF-IDF can perform better for some classifier combinations.

---

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient estimation of word representations in vector space*. arXiv:1301.3781. https://arxiv.org/abs/1301.3781
2. Řehůřek, R. (n.d.). *Word2Vec model: Training parameters*. Gensim documentation. https://radimrehurek.com/gensim/models/word2vec.html
3. scikit-learn developers. (n.d.). *TfidfVectorizer*. scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
4. scikit-learn developers. (n.d.). *Feature extraction: Text feature extraction*. scikit-learn User Guide. https://scikit-learn.org/stable/modules/feature_extraction.html
5. Zhou, J., Ye, Z., Zhang, S., Geng, Z., Han, N., & Yang, T. (2024). Investigating response behavior through TF-IDF and Word2vec text analysis: A case study of PISA 2012 problem-solving process data. *Heliyon, 10*(16), e35945. https://doi.org/10.1016/j.heliyon.2024.e35945

---

## Short summary

- A word embedding is a dense, learned vector for a word; TF-IDF is a sparse, vocabulary-based representation of a document.
- CBOW predicts a target word from its context; skip-gram predicts context words from a target word.
- Cosine similarity compares vector directions and is commonly used to find related word vectors.
- `vector_size`, `window`, `min_count`, and `epochs` control representation size, context range, vocabulary threshold, and training passes.
- Averaging word vectors creates a message vector, but loses order and can weaken negation.
- Fit text representations on training data only, then compare them with the same classifier and evaluation procedure.
- The PISA 2012 case study found that Word2Vec performed better with some classifiers, while TF-IDF with random forest performed best overall.
