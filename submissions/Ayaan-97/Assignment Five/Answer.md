

# Word Embeddings and Word2Vec

## 1. Define a Word Embedding. Compare a Dense Word Embedding with a Sparse TF-IDF Document Vector.

A **word embedding** is a numerical representation of a word as a vector of numbers. It is learned from text so that words used in similar contexts often have similar vector representations. For example, the words *king* and *queen* may have similar embeddings because they appear in related contexts.

A dense word embedding and a sparse TF-IDF vector are different in several ways:

| Dense Word Embedding | Sparse TF-IDF Document Vector |
|---|---|
| Represents an individual word using a relatively small number of learned values. | Represents a document using values for words in a vocabulary. |
| Most coordinates contain non-zero values. | Most coordinates are zero because a document contains only a small part of the vocabulary. |
| Captures relationships and similarities between words. | Measures how important each word is in a document. |
| Example: a coordinate might represent a learned feature related to a word's context. | Example: a coordinate might contain the TF-IDF score of the word "discount" in a message. |

For example, a word embedding might represent *happy* as `[0.25, 0.71, -0.12]`, while a TF-IDF document vector might represent a message as `[0, 0.8, 0, 0.3, 0]`. The first is a dense representation of a word, while the second is a sparse representation of a document.

## 2. Explain How Word2Vec Learns from Surrounding Words. Show CBOW and Skip-gram Examples.

**Word2Vec** is a machine-learning technique that learns word vectors by examining the words that appear around other words in a sentence. Words that occur in similar surroundings tend to receive similar vector representations.

Consider this sentence:

*The student reads an interesting book.*

- **CBOW (Continuous Bag of Words):** The model uses surrounding words to predict a missing or target word. For example, the input could be `The student an interesting book`, and the prediction target would be `reads`.
- **Skip-gram:** The model uses one target word to predict surrounding context words. For example, the input could be `reads`, and the prediction targets could include `student` and `interesting`.

The main difference is that CBOW predicts a word from its context, while Skip-gram predicts context words from a target word. CBOW is often faster, while Skip-gram can be useful for learning representations of less frequent words when enough training data is available.

## 3. Define Cosine Similarity. Show a Calculation and Explain Nearest Neighbors.

**Cosine similarity** measures how similar the directions of two vectors are. It is calculated by dividing the dot product of two vectors by the product of their magnitudes.

For example, consider these two vectors:

\[
A=[1,2], \qquad B=[2,1]
\]

First, calculate the dot product:

\[
A\cdot B=(1\times2)+(2\times1)=4
\]

Next, calculate their magnitudes:

\[
\|A\|=\sqrt{1^2+2^2}=\sqrt5
\]

\[
\|B\|=\sqrt{2^2+1^2}=\sqrt5
\]

Finally:

\[
\text{Cosine Similarity}=\frac{4}{\sqrt5\times\sqrt5}
=\frac45=0.8
\]

The cosine similarity is **0.8**, which indicates that the vectors point in fairly similar directions.

In Word2Vec, words with similar meanings or usage can become nearest neighbors because they appear in similar contexts. For example, *doctor* may be close to *nurse*, and *car* may be close to *vehicle*. However, nearest neighbors are not always true synonyms because words can also be close when they are commonly used in the same situations.

## 4. Explain the Word2Vec Parameters.

The main Word2Vec parameters control how the model learns word representations:

- **`vector_size`:** Determines the number of dimensions in each word vector. A larger value can capture more relationships, but it requires more training data and computing resources.
- **`window`:** Determines how many words before and after a target word are considered its context. A small window focuses more on nearby relationships, while a larger window captures broader context.
- **`min_count`:** Sets the minimum number of times a word must appear in the corpus to be included in the vocabulary. Rare words below this limit are ignored.
- **`epochs`:** Determines how many times the model goes through the entire training corpus. More epochs can improve learning, but too many may lead to overfitting or unnecessary training time.

The quality of word vectors also depends on the corpus. A large corpus provides more examples and context, while a small corpus may not contain enough information to learn useful representations. Frequently occurring words usually receive more training examples than rare words. Language also matters because languages differ in spelling, grammar, word order, and word formation. Therefore, text should be cleaned and tokenized appropriately for the language being studied.

## 5. Explain How to Average Word Vectors into One Message Vector.

A message vector can be created by finding the average of the word vectors for all known words in a message. This gives one fixed-size vector that can be used as input to a machine-learning classifier.

For example, suppose a message contains three words:

*good product service*

Assume their simplified word vectors are:

\[
good=[1,2]
\]

\[
product=[2,4]
\]

\[
service=[3,3]
\]

The average message vector is:

\[
\frac{[1,2]+[2,4]+[3,3]}{3}
\]

\[
=\left[\frac{6}{3},\frac{9}{3}\right]=[2,3]
\]

The resulting message vector is `[2, 3]`.

However, averaging loses information. For example, the messages *"The product is good"* and *"The product is not good"* may have similar average vectors, even though their meanings are different. Averaging does not preserve word order and may weaken the effect of important words such as *not*.

If a message contains no words known to the trained Word2Vec model, the system can return a zero vector and record that no known words were found. Another option is to use a fallback representation, but the approach should be applied consistently during both training and prediction.

## 6. Explain Why Word2Vec and TF-IDF Should Both Be Fitted on Training Text.

Word2Vec and TF-IDF should be fitted using only the training text to prevent **data leakage**. Data leakage happens when information from the test set is used during training, making the evaluation less reliable.

For TF-IDF, fitting on training data learns the vocabulary and inverse document frequencies. For Word2Vec, fitting on training data learns the word vectors from the training corpus. The test text should only be transformed using the representations already learned from the training data.

To compare the two representations fairly, I would use the same training and testing split, the same classifier, and the same evaluation metrics. For example, I could train Logistic Regression once using TF-IDF features and once using averaged Word2Vec vectors. I would keep the classifier settings unchanged and compare accuracy, precision, recall, F1-score, and confusion matrices. This would help show whether the difference in performance comes from the text representation rather than from changing the classifier.

## 7. Find One Case Study That Uses Word Embeddings for Text Classification.

A useful case study is the 2024 research paper by Zhou and colleagues titled **"Investigating response behavior through TF-IDF and Word2vec text analysis: A case study of PISA 2012 problem-solving process data."** It was published in *Heliyon*.

**Dataset:** The researchers used data from the PISA 2012 computer-based problem-solving assessment. They focused on the climate-control task, which recorded students' actions as they interacted with computer sliders. The dataset contained 16,763 samples. Students' results were grouped into two classes: correct and incorrect answers.

**Embedding method:** The researchers used Word2Vec with the CBOW model. They treated students' actions as words and learned 100-dimensional vectors to represent those actions. They then averaged the word vectors to create one vector for each response sequence.

**Baseline:** They compared Word2Vec with TF-IDF using the same types of classifiers, including Logistic Regression, K-Nearest Neighbors (KNN), Support Vector Machine (SVM), and Random Forest. TF-IDF provided the baseline representation for evaluating Word2Vec.

**Results:** Word2Vec performed better than TF-IDF with Logistic Regression, KNN, and SVM in F1-score, accuracy, and recall, although TF-IDF achieved higher precision. The best overall result came from TF-IDF with Random Forest, which achieved an F1-score of **0.8419** and accuracy of **0.8231**. Word2Vec with SVM achieved an F1-score of **0.8312** and accuracy of **0.8091**.

**One limitation:** The researchers averaged the Word2Vec vectors, which caused some information about the order of actions to be lost. This could affect the model's ability to understand the sequence of student behavior. Also, the study focused on one PISA problem-solving task, so its findings may not apply equally to every text-classification problem.

**Conclusion:** This case study demonstrates that Word2Vec can capture relationships between words or actions and improve classification performance in some situations. However, TF-IDF can still perform better depending on the classifier and dataset.

## References

Zhou, J., Ye, Z., Zhang, S., Geng, Z., Han, N., & Yang, T. (2024). *Investigating response behavior through TF-IDF and Word2vec text analysis: A case study of PISA 2012 problem-solving process data.* Heliyon, 10(16), e35945.

