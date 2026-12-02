## Part A – Research

### Question 1: Word Embeddings vs. TF-IDF

A **word embedding** is a numerical representation of a word using a vector of learned numbers. It is trained from text data and helps machine learning models capture relationships between words based on their usage and surrounding context.

A **dense word embedding** contains mostly non-zero numerical values. These values are learned by a model, such as Word2Vec, during training.

Example:

`love = [0.25, 0.80, -0.45, 0.12]`

Each coordinate represents a learned numerical feature of the word.

In contrast, a **sparse TF-IDF document vector** contains many zero values. It represents a document using scores that measure the importance of individual words in that document.

Example:

`[0.0, 0.75, 0.0, 0.42, 0.0]`

Each coordinate represents the TF-IDF score of a particular word in the document.

#### Comparison Table

| Feature | Dense Word Embedding | Sparse TF-IDF |
|---|---|---|
| Representation | Word vector | Document vector |
| Values | Mostly non-zero | Many zeros |
| Learning | Learns from word contexts | Calculates word importance |
| Purpose | Captures word relationships | Measures word importance |
| Example | `[0.25, 0.80, -0.45]` | `[0, 0.75, 0, 0.42]` |

**Conclusion:** Word embeddings represent words using learned numerical vectors, while TF-IDF represents documents using word importance scores. Word embeddings can capture semantic relationships between words, whereas TF-IDF focuses on how important words are within documents.

### Question 2: How Word2Vec Learns from Surrounding Words

Word2Vec is a machine learning algorithm that learns word embeddings by analyzing the surrounding words in a text corpus. It identifies relationships between words based on the contexts in which they appear and converts words into numerical vectors.

Word2Vec has two main architectures: Continuous Bag of Words (CBOW) and Skip-gram.

**1. Continuous Bag of Words (CBOW)**

CBOW uses surrounding context words to predict a target word. It takes the words around a missing word as input and tries to predict that missing word.

For example, consider the sentence:

`I love learning Python programming.`

If the target word is `learning`, the input words can be `I`, `love`, `Python`, and `programming`, assuming a window that includes all four surrounding words.

- Input: `I`, `love`, `Python`, `programming`
- Prediction target: `learning`

**2. Skip-gram**

Skip-gram works in the opposite direction. It uses one target word to predict its surrounding context words.

Using the same sentence:

`I love learning Python programming.`

If the target word is `learning` and the window size is 2:

- Input: `learning`
- Prediction targets: `I`, `love`, `Python`, `programming`

**Comparison of CBOW and Skip-gram**

| Feature | CBOW | Skip-gram |
|---|---|---|
| Input | Surrounding context words | One target word |
| Prediction | Target word | Surrounding words |
| Direction | Context → Target | Target → Context |

**Conclusion:** Both CBOW and Skip-gram learn word embeddings by using the context of words. However, CBOW predicts a target word from its surrounding words, while Skip-gram predicts surrounding words from a target word.

### Question 3: Cosine Similarity in Word Embeddings

**Cosine similarity** is a mathematical measure used to calculate how similar two vectors are by measuring the angle between them. It is commonly used with word embeddings to identify words that have similar vector directions.

The cosine similarity formula is:

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

Where:
- \(A\cdot B\) is the dot product of the two vectors.
- \(\|A\|\) is the magnitude (length) of vector A.
- \(\|B\|\) is the magnitude (length) of vector B.

**Example calculation:**

Consider two vectors:

\[
A=[1,2], \quad B=[2,1]
\]

Step 1: Calculate the dot product.

\[
A\cdot B=(1\times2)+(2\times1)=4
\]

Step 2: Calculate the magnitude of each vector.

\[
\|A\|=\sqrt{1^2+2^2}=\sqrt5
\]

\[
\|B\|=\sqrt{2^2+1^2}=\sqrt5
\]

Step 3: Calculate cosine similarity.

\[
\text{Cosine Similarity}=\frac{4}{\sqrt5\times\sqrt5}
=\frac45=0.8
\]

Therefore, the cosine similarity is **0.8**, indicating that the two vectors point in similar directions.

**Interpreting Cosine Similarity:**

| Score | Meaning |
|---|---|
| +1 | Vectors point in the same direction. |
| 0 | Vectors are perpendicular (90°). |
| -1 | Vectors point in opposite directions. |

**Why can words with different meanings become nearest neighbors?**

Word2Vec learns word relationships from surrounding contexts. For example, the words *doctor* and *nurse* have different meanings, but they often appear in similar contexts, such as hospitals, patients, and healthcare. Therefore, their vectors may have high cosine similarity.

This does not mean that the words are synonyms. It means they have similar contextual relationships in the training text.

**Conclusion:** Cosine similarity helps measure the directional similarity between word vectors. It is useful for finding related words in Word2Vec, even when those words do not have exactly the same meaning.

### Question 4: Important Word2Vec Training Parameters

Word2Vec uses several important parameters that control how word embeddings are learned.

**1. Vector Size**

The `vector_size` parameter determines the number of dimensions in each word vector. For example, `vector_size=50` means that each word is represented by 50 numerical values.

**2. Window**

The `window` parameter determines how many surrounding words are considered when learning word relationships. For example, `window=3` allows the model to consider up to three words on each side of a target word.

**3. Minimum Count**

The `min_count` parameter specifies the minimum frequency required for a word to be included in the vocabulary. For example, `min_count=2` excludes words that appear fewer than two times in the training corpus.

**4. Epochs**

The `epochs` parameter determines how many times the model processes the entire training corpus. For example, `epochs=20` means the model goes through the training data 20 times.

**Effect of Corpus Size, Word Frequency, and Language**

The size and quality of a corpus affect the usefulness of Word2Vec embeddings. A small corpus may not provide enough examples for the model to learn reliable word relationships. A larger and more diverse corpus generally provides more contexts and opportunities for learning.

Word frequency also matters. Frequent words usually provide more training examples, while rare words may have insufficient context to produce reliable embeddings.

Language characteristics are important as well. Different languages have different vocabularies, spelling variations, grammatical structures, and word forms. Therefore, a Word2Vec model trained for one language may not perform equally well for another language.

For Somali NLP, developing large, diverse, and high-quality Somali text datasets is important for training more useful word embeddings.

**Conclusion:** Choosing suitable Word2Vec parameters and using a sufficiently large, diverse, and high-quality corpus are important for learning useful word embeddings.

### Question 5: Averaging Word Vectors into Message Vectors

Word2Vec creates a numerical vector for each word in its vocabulary. However, text classification models often require one fixed-size vector to represent an entire message. A simple way to achieve this is by averaging the word vectors of all known words in the message.

**Example:**

Consider the message:

`I love learning`

Assume the word vectors are:

- I = `[1, 2]`
- love = `[2, 4]`
- learning = `[3, 6]`

First, add the vectors coordinate by coordinate:

\[
[1,2]+[2,4]+[3,6]=[6,12]
\]

Next, divide the result by the number of words (3):

\[
[6/3,\ 12/3]=[2,4]
\]

Therefore, the final message vector is `[2, 4]`.

**Information Lost Through Averaging**

One limitation of averaging word vectors is that it ignores word order. For example, `Dog bites man` and `Man bites dog` contain the same words but have different meanings. Simple averaging may produce the same vector for both messages.

It can also reduce the importance of individual words. For example, the negation word `not` can change the meaning of a sentence, but averaging may not preserve its importance.

**Handling Messages with No Known Words**

Sometimes a message contains only words that are not present in the Word2Vec vocabulary. These are called Out-of-Vocabulary (OOV) words. If no known word vectors are available, a simple solution is to return a zero vector with the same dimensions as the trained embeddings.

**Conclusion:** Averaging word vectors provides a simple way to convert an entire message into one fixed-size numerical vector for text classification. However, it may lose word order and important contextual information.

### Question 6: Why Must Word2Vec and TF-IDF Be Fitted on Training Data Only?

In machine learning, a dataset is usually divided into training data and testing data. Training data is used to train the model, while testing data is used to evaluate how well the model performs on unseen examples.

**1. Why should Word2Vec be trained only on training text?**

Word2Vec learns word relationships and contextual information from text. If it is trained on both training and testing messages, it has already been exposed to information from the testing corpus. This can cause data leakage and make the evaluation less reliable.

**2. Why should TF-IDF be fitted only on training text?**

TF-IDF learns its vocabulary and calculates inverse document frequency (IDF) scores during fitting. If it is fitted on the entire dataset before splitting, information from the testing messages can influence the vocabulary and IDF scores.

The correct approach is to use `fit_transform()` on training text and `transform()` on testing text.

**3. What is data leakage?**

Data leakage occurs when information from the testing data becomes available to a model or preprocessing step during training. This can lead to an unreliable evaluation because the testing data is no longer completely unseen.

**4. How can we design a fair comparison between TF-IDF and Word2Vec?**

To compare TF-IDF and Word2Vec fairly:

- Use the same training and testing split for both approaches.
- Fit TF-IDF using training text only.
- Train Word2Vec using training text only.
- Convert messages into numerical vectors using each representation.
- Train comparable classifiers, such as Logistic Regression, using the same training labels.
- Evaluate both classifiers on the same testing set.
- Use the same evaluation metrics, such as accuracy, precision, recall, and F1-score.

**Conclusion:** Word2Vec and TF-IDF must be fitted using training data only to prevent data leakage. Using the same data split, comparable classifiers, and evaluation metrics provides a fair comparison of their performance on unseen SMS messages.

## Part A – Research

### Question 7: Case Study Using Word Embeddings for Text Classification

**Research Paper:**

Park, H., & Kim, K. (2020). *Impact of Word Embedding Methods on Performance of Sentiment Analysis with Machine Learning Techniques*. Journal of The Korea Society of Computer and Information, 25(8), 181–188. https://doi.org/10.9708/jksci.2020.25.08.181

**1. Dataset**

The researchers used the IMDB Movie Reviews Dataset, which contains 30,000 movie reviews labeled as positive or negative. They divided the dataset into 70% training data (21,000 reviews) and 30% testing data (9,000 reviews).

**2. Embedding Methods**

The study compared three text representation methods:

- **Bag of Words (BoW):** Represents text using word occurrence information.
- **TF-IDF:** Represents text using scores that measure the importance of words in documents.
- **Word2Vec:** Learns numerical word vectors from surrounding word contexts. It includes CBOW and Skip-gram architectures.

**3. Baseline and Comparison Methods**

The researchers compared Bag of Words, TF-IDF, and Word2Vec to investigate how different text representation methods affect sentiment classification. They tested five machine learning classifiers: Naive Bayes, Support Vector Machine (SVM), Random Forest, Gradient Boosting, and XGBoost.

**4. Results**

The researchers evaluated the models using accuracy, precision, recall, and F1-score. Their average accuracy results were:

| Text representation | Average accuracy |
|---|---:|
| TF-IDF | 84.27% |
| Bag of Words | 82.23% |
| Word2Vec | 79.80% |

TF-IDF achieved the highest average accuracy, followed by Bag of Words and Word2Vec. Therefore, TF-IDF performed better than Word2Vec in this particular experiment.

**5. One Limitation**

One important limitation was that the researchers used only one dataset, the IMDB Movie Reviews Dataset. Therefore, the results may not generalize to other datasets or text classification tasks. The authors also identified the lack of deep learning and BERT comparisons as limitations.

**Conclusion**

This study demonstrates that the choice of text representation method can affect sentiment classification performance. Although Word2Vec can learn relationships between words, TF-IDF achieved better average accuracy in this experiment. This shows that a more advanced word representation does not always guarantee better classification results. Different methods should be evaluated using suitable datasets and experiments.


# Part B – Practical Implementation

## 1. Dataset Preparation
The SMS dataset contained 5,169 messages: 4,516 Ham and 653 Spam messages. The data was divided into 80% training data (4,135 messages) and 20% testing data (1,034 messages) using stratified sampling to preserve class proportions.

## 2. Text Tokenization
NLTK's `word_tokenize()` was used to tokenize SMS messages. Messages were converted to lowercase to ensure that words such as "Hello" and "hello" were treated consistently.

## 3. Word2Vec Training
Two Word2Vec models were trained using only the training data:
- CBOW (`sg=0`)
- Skip-gram (`sg=1`)

Both models used a vector size of 50, window size of 3, minimum word count of 2, and 20 training epochs. Each model learned a vocabulary of 3,430 words.

## 4. Word Similarity
The five most similar words to "free" were inspected using the CBOW model. The cosine similarity between "free" and "call" was approximately 0.603. This demonstrates that Word2Vec represents relationships between words based on their contexts.

## 5. Average Word Embeddings
The average of known word vectors was used to represent each SMS message as a fixed-size vector of 50 dimensions. A zero vector was returned when a message contained no words from the model vocabulary.

## 6. Classification Results

Three classification approaches were evaluated using the same test dataset.

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---:|---:|---:|---:|
| CBOW + Logistic Regression | 96.81% | 91% | 83% | 87% |
| CBOW + Random Forest | 97.39% | 96% | 82% | 89% |
| TF-IDF + Logistic Regression | 95.94% | 98% | 69% | 81% |

CBOW + Random Forest achieved the highest overall accuracy (97.39%) and Spam F1-score (89%). TF-IDF + Logistic Regression achieved the highest Spam precision (98%), while CBOW + Logistic Regression achieved the highest Spam recall (83%).

## 7. Error Analysis
The CBOW + Random Forest confusion matrix was:

```text
[[899   4]
 [ 23 108]]
```

The model correctly classified 899 Ham messages and 108 Spam messages. It produced 4 false positives and 23 false negatives, resulting in 27 incorrect predictions.

Some Spam messages appeared conversational, making them difficult to distinguish from legitimate messages.

## 8. Averaging Order Invariance
Two lists containing the same words in different orders were converted into average word vectors. The result was `True`, confirming that averaging word embeddings does not preserve word order.

This is a limitation because different sentences with the same words may produce identical average vectors.

## 9. Predictions on Five New SMS Messages

The CBOW + Random Forest model produced the following predictions:

| Message | Prediction |
|---|---|
| Hey, are we meeting for lunch today? | Ham |
| Congratulations! You won a free prize. Call now! | Spam |
| Can you send me the class notes? | Ham |
| URGENT! You have won cash. Claim your reward now! | Spam |
| I will call you when I arrive. | Ham |

All five predictions were reasonable based on the message content. However, this small test does not establish that the model will always predict correctly.

## 10. Conclusion
This practical assignment demonstrated how Word2Vec creates dense word embeddings and how average word vectors can be used for SMS classification.

CBOW + Random Forest achieved the best overall accuracy among the three evaluated approaches. However, the results also showed that average word embeddings lose word order information and that models can still miss Spam messages.

The experiment provides a foundation for further NLP research, including developing better text-processing and classification approaches for languages such as Somali.