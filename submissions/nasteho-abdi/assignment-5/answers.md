Assignment 5 – Word Embeddings

Course: NLP for Machine Learning Bootcamp
Prepared by: Nasteho Abdi Aden

---

Part A – Research

1. Word Embeddings

A word embedding is a numerical representation of a word as a dense vector of real numbers. It allows computers to process words mathematically and learn relationships between words based on their usage in language.

Word embeddings are usually learned from large collections of text. Words that appear in similar contexts often receive similar vector representations.

Dense Word Embeddings vs. Sparse TF-IDF Vectors

Feature| Dense Word Embeddings| Sparse TF-IDF Vectors
Representation| Dense numerical vectors| Sparse numerical vectors
Values| Mostly non-zero| Mostly zero
Meaning| Can capture semantic relationships| Represents word importance
Dimensions| Usually fixed and relatively small| Depends on vocabulary size
Example| Word2Vec| TF-IDF

Example:

Consider the sentence:

"I love machine learning."

A dense embedding represents a word using learned numerical coordinates. For example, one coordinate might have a value of 0.35, but it does not usually represent one clearly identifiable linguistic feature.

A TF-IDF vector represents words using their importance in a document. For example, the coordinate for the word "learning" contains its TF-IDF weight in that document.

Conclusion: Dense embeddings can capture semantic similarities between words, while TF-IDF focuses on the importance of individual terms in documents.

2. How Word2Vec Learns from Surrounding Words

Word2Vec is a technique that learns word representations by predicting relationships between words in their surrounding context.

It uses two main architectures:

A. Continuous Bag of Words (CBOW)

CBOW predicts a target word using the surrounding context words.

Example sentence:

"The student reads a book every day."

If the target word is "reads", the input consists of surrounding words:

- Input: student, the, a, book
- Target: reads

The model learns to predict the missing word from its context.

B. Skip-gram

Skip-gram works in the opposite direction. It uses the center word to predict surrounding context words.

Example sentence:

"The student reads a book every day."

If the center word is "reads":

- Input: reads
- Targets: student, the, a, book

The model learns which words are likely to appear around the input word.

Difference Between CBOW and Skip-gram

CBOW| Skip-gram
Predicts the center word| Predicts surrounding words
Uses context as input| Uses the center word as input
Generally faster to train| Often useful for learning representations of less frequent words

Both architectures learn word vectors from patterns in the training text.

3. Cosine Similarity

Cosine similarity measures how similar two vectors are by calculating the cosine of the angle between them.

It is commonly used in Natural Language Processing to compare word embeddings.

The formula is:

[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{|A||B|}
]

Where:

- A and B are two vectors.
- A · B is their dot product.
- ||A|| and ||B|| are their vector lengths.

Example Calculation

Consider two vectors:

[
A=[1,0]
]

[
B=[0.8,0.6]
]

Step 1: Calculate the dot product.

[
A\cdot B=(1\times0.8)+(0\times0.6)
]

[
=0.8
]

Step 2: Calculate the vector lengths.

[
|A|=\sqrt{1^2+0^2}=1
]

[
|B|=\sqrt{0.8^2+0.6^2}
]

[
=\sqrt{0.64+0.36}=1
]

Step 3: Calculate cosine similarity.

[
\frac{0.8}{1\times1}=0.8
]

Final Answer:

[
\boxed{0.8}
]

The cosine similarity is 0.8, which indicates that the two vectors point in similar directions.

Relationship Between Word Meanings

Words with different meanings can become nearest neighbors when they appear in similar contexts.

For example, "doctor" and "nurse" are different words, but they frequently appear in similar contexts involving hospitals, patients, and healthcare.

Word2Vec can therefore learn similar representations for these words.

However, high cosine similarity does not always mean that two words are exact synonyms.

4. Word2Vec Parameters

Word2Vec has several important parameters that control how word vectors are learned.

A. vector_size

This parameter determines the number of dimensions in each word vector.

For example:

"vector_size=50"

This means that every word is represented using 50 numerical values.

Larger vectors can capture more information but may require more training data and computing resources.

B. window

This parameter determines how many words around the target word are considered as context.

For example:

"window=3"

The model considers up to three surrounding words on each side of the target word.

A larger window may capture broader relationships, while a smaller window focuses more on nearby words.

C. min_count

This parameter specifies the minimum number of times a word must appear in the training corpus to be included in the vocabulary.

For example:

"min_count=2"

Words that appear fewer than two times are ignored.

This helps remove extremely rare words from the vocabulary.

D. epochs

Epochs determine how many times the model processes the entire training corpus during learning.

For example:

"epochs=20"

The model goes through the training data 20 times.

More epochs can improve learning, but too many may increase training time without providing meaningful improvements.

Effect of Corpus Size, Word Frequency, and Language

- Corpus size: Larger text collections usually provide more examples and help the model learn better word relationships.
- Word frequency: Frequently occurring words receive more training opportunities. Very rare words may not receive useful representations.
- Language: Different languages have different vocabulary structures, spelling patterns, grammar, and word forms. A language with limited training data may produce weaker embeddings.

Therefore, the quality of Word2Vec depends on the size, quality, frequency distribution, and language of the training corpus.

5. Averaging Word Vectors into Message Vectors

Word2Vec creates one vector for each word. However, a text classification model needs one numerical representation for each complete message.

One simple solution is to calculate the average of all known word vectors in the message.

Example

Consider the message:

"Free money today"

Assume the following simplified word vectors:

[
Free=[1,2]
]

[
Money=[3,4]
]

[
Today=[5,6]
]

The average message vector is:

[
M=\frac{Free+Money+Today}{3}
]

[
M=\left[
\frac{1+3+5}{3},
\frac{2+4+6}{3}
\right]
]

[
\boxed{M=[3,4]}
]

The resulting message vector contains two numerical values representing the average of the three word vectors.

Information Lost Through Averaging

Averaging removes word order and sentence structure.

For example:

- "Dog bites man."
- "Man bites dog."

Both messages contain the same words. Therefore, their average vectors will be identical if the same word vectors are used.

However, the sentences have different meanings.

This demonstrates that averaging word embeddings loses important information about word order and relationships.

Handling Unknown Words

Sometimes a message contains words that are not included in the Word2Vec vocabulary.

These are called out-of-vocabulary (OOV) words.

The model can ignore unknown words and average only the known word vectors.

If a message contains no known words, the system can represent it using a zero vector.

A zero vector contains zeros in every coordinate.

6. Training Word2Vec and TF-IDF on Training Text

Word2Vec and TF-IDF should be fitted using only the training text to prevent data leakage.

Data leakage happens when information from the test dataset is used during model training or feature preparation.

Word2Vec

Word2Vec learns its vocabulary and word representations from the training text.

If test messages are included during training, the model receives information from data that should remain unseen during evaluation.

TF-IDF

TF-IDF learns its vocabulary and inverse document frequency (IDF) weights from the training documents.

If it is fitted on the complete dataset, information about the test documents influences the feature representation.

The correct procedure is:

1. Split the dataset into training and testing sets.
2. Fit Word2Vec using training tokens only.
3. Fit TF-IDF using training messages only.
4. Transform the test messages using the fitted representations.
5. Train the classifiers using training features.
6. Evaluate predictions on test features.

Fair Model Comparison

To measure the effect of changing text representation, the classifier should remain the same.

For example:

- Model A: Mean Word2Vec vectors + Logistic Regression.
- Model B: TF-IDF vectors + Logistic Regression.

Both models should use:

- The same training and testing split.
- The same target labels.
- The same classifier.
- The same classifier parameters.
- The same evaluation metrics.

Only the text representation should change.

This makes it easier to determine whether the difference in performance comes from Word2Vec or TF-IDF rather than from using different classifiers.

7. Case Study: Word2Vec for SMS Spam Classification

A relevant research study is:

"Development of Content-Based SMS Classification Application by Using Word2Vec-Based Feature Extraction"

The study was written by Serkan Ballı and Onur Karasoy and published in 2019 in IET Software.

Dataset

The researchers used the SMS Spam Collection dataset.

It contained 5,574 English SMS messages:

- 4,827 ham messages.
- 747 spam messages.

The dataset was used to develop a system that identifies unwanted SMS messages.

Embedding Method

The researchers used Word2Vec with the Gensim library.

They transformed words into numerical vectors and calculated their relationships with spam and ham categories.

They also extracted structural message features, including:

- Message length.
- Capital letter frequency.
- URL presence.
- Emoji information.
- Spam-related word information.

These features helped improve the classification process.

Baseline and Results

The study evaluated several machine learning classifiers, including:

- Random Forest.
- Logistic Regression.
- Support Vector Machine (SVM).
- Multi-Layer Perceptron (MLP).
- Naive Bayes.

The researchers compared Word2Vec-based features alone with Word2Vec combined with structural message features.

Some reported results were:

Method| Classifier| Accuracy
Word2Vec only| Random Forest| 99.10%
Word2Vec only| MLP| 99.64%
Word2Vec + Structural Features| Random Forest| 99.64%
Word2Vec + Structural Features| Logistic Regression| 99.46%

The Random Forest model combining Word2Vec and structural features achieved approximately 99.64% accuracy.

Limitation of the Comparison

One limitation is that the study compared different feature combinations and classifiers, and also referenced results from earlier studies.

Therefore, the reported accuracy differences do not isolate the effect of Word2Vec alone under an identical experimental setup.

The study also recommends further parameter tuning and cross-validation.

Conclusion

This research demonstrates that Word2Vec can support SMS spam classification by learning relationships between words and combining them with useful message features.

It also shows that combining semantic information with structural message characteristics can improve classification performance.

---

References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space. arXiv. https://arxiv.org/abs/1301.3781

2. Ballı, S., & Karasoy, O. (2019). Development of Content-Based SMS Classification Application by Using Word2Vec-Based Feature Extraction. IET Software, 13(4), 295–304. https://doi.org/10.1049/iet-sen.2018.5046

3. Scikit-learn Developers. TfidfVectorizer Documentation. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

4. Google Research. Word2Vec: Efficient Estimation of Word Representations in Vector Space. https://arxiv.org/abs/1301.3781

Part B: Word Embeddings Practice Report

1. Introduction

In this practical exercise, I implemented Word Embeddings techniques using the Word2Vec algorithm. The main objective was to understand how words are converted into numerical vectors and how these vectors can be used for SMS Spam Classification.

Two Word2Vec architectures were implemented: CBOW and Skip-Gram.

2. Dataset Description

The dataset used was the cleaned SMS Spam dataset.

- Total records: 5,158
- Ham messages: 4,516
- Spam messages: 642
- Missing values: 0
- Features: label and text

The dataset contains two classes: Ham (normal messages) and Spam (unwanted messages).

3. Data Preparation

The following steps were performed:

1. Loaded the cleaned dataset.
2. Tokenized SMS messages into individual words.
3. Encoded the target labels.
4. Split the dataset into training and testing sets.

The dataset was divided into:

- Training samples: 4,123 (80%)
- Testing samples: 1,031 (20%)

4. Word2Vec Models

CBOW (Continuous Bag of Words)

CBOW predicts a target word based on its surrounding context words.

Configuration:

- Vector size: 50
- Window size: 3
- Minimum word count: 2
- Epochs: 20

Result: The CBOW model trained successfully with a vocabulary of 3,043 words.

Skip-Gram

Skip-Gram predicts surrounding context words using a target word.

Configuration:

- Vector size: 50
- Window size: 3
- Minimum word count: 2
- Epochs: 20

Result: The Skip-Gram model trained successfully with a vocabulary of 3,043 words.

5. Word Similarity

The CBOW model was used to identify similar words.

Examples:

Word| Similar Words
free| services, nokia, mobilesdirect, entry, camera
call| arrive, trade, quoting, identifier, please
win| chance, cash, ipod, colour, digital
money| everyone, enough, rent, derek, another

Similarity scores:

Word Pair| Score
free – win| 0.8519
call – text| 0.7698
money – cash| 0.4019

These results show that Word2Vec learns relationships between words based on their contexts.

6. Average Word Vectors

The word embeddings were used to represent each SMS message as an average numerical vector.

- Training vector shape: (4123, 50)
- Testing vector shape: (1031, 50)

Each message was represented using 50 numerical features.

7. Classification Models

Three classification models were implemented:

1. CBOW + Random Forest
2. CBOW + Logistic Regression
3. TF-IDF + Logistic Regression

TF-IDF was used as a baseline for comparison with Word2Vec embeddings.

8. Model Evaluation

The models were evaluated using Accuracy, Precision, Recall, and F1 Score.

Model| Accuracy| Precision| Recall| F1 Score
CBOW + Random Forest| 98.06%| 93.55%| 90.63%| 92.06%
CBOW + Logistic Regression| 97.09%| 86.03%| 91.41%| 88.64%
TF-IDF + Logistic Regression| 97.48%| 98.11%| 81.25%| 88.89%

Best Model

CBOW + Random Forest achieved the best overall performance.

- Accuracy: 98.06%
- Precision: 93.55%
- Recall: 90.63%
- F1 Score: 92.06%

It achieved the highest accuracy and F1 Score among the three models.

9. Error Analysis

The error analysis showed 26 incorrect predictions for the TF-IDF model.

The errors included:

- Spam messages classified as Ham.
- Ham messages classified as Spam.

Some spam messages contain language similar to normal messages, which makes classification difficult.

10. New SMS Predictions

The model was tested with five new SMS messages.

SMS Message| Prediction
Congratulations! You have won a free prize. Call now!| SPAM
Hey, are we meeting for lunch today?| HAM
URGENT! Claim your cash reward now.| SPAM
I will call you when I arrive home.| HAM
Free entry in our weekly competition. Text WIN now!| SPAM

The model produced reasonable predictions for all five test examples.

11. Conclusion

In this practical exercise, I successfully implemented CBOW and Skip-Gram Word2Vec models and applied word embeddings to SMS Spam Classification.

I compared three classification models and found that CBOW + Random Forest achieved the best overall performance, with 98.06% accuracy and a 92.06% F1 Score.
