A1. A word embedding is a numerical representation of a word as a dense vector of learned values. Words that appear in similar contexts often have similar vectors.

A sparse TF-IDF document vector represents a document using vocabulary terms, where each coordinate represents the TF-IDF weight of a specific word in that document. Most values are usually zero.

In contrast, a dense word embedding represents an individual word using a fixed number of learned coordinates. For example, a 50-dimensional Word2Vec embedding contains 50 numerical values for each known word. These coordinates do not usually have individual predefined meanings.

Example: In TF-IDF, one coordinate may represent the weight of the word "free" in an SMS message. In Word2Vec, one coordinate is simply one learned value within the word's 50-dimensional vector.

A2. Word2Vec learns word representations by predicting words based on their surrounding context. It uses the idea that words appearing in similar contexts often have related meanings or uses.

For example, consider the sentence: "I love learning artificial intelligence."

CBOW (Continuous Bag of Words): Uses surrounding words as input to predict the missing target word. For example, input: "I", "learning", "artificial", "intelligence"; target: "love".

Skip-gram: Uses the target word as input to predict its surrounding words. For example, input: "love"; targets: "I" and "learning".

Therefore, CBOW predicts a word from its context, while Skip-gram predicts context words from a given word.

A3. Cosine similarity measures how similar two vectors are by calculating the cosine of the angle between them. A score of 1 means the vectors point in the same direction, 0 means they are perpendicular, and -1 means they point in opposite directions.

Words with different meanings can become nearest neighbors because Word2Vec learns from surrounding words rather than dictionary definitions. For example, "free" and "win" may appear frequently in promotional SMS messages, causing their vectors to become similar even though their meanings are different.

A4. vector_size: Controls the number of dimensions in each word vector. For example, vector_size=50 creates a vector with 50 numerical values for each known word.

window: Controls how many surrounding words the model considers on each side of a target word.

min_count: Sets the minimum number of times a word must appear in the training corpus to receive a vector.

epochs: Controls how many times the model goes through the training data.

The quality of word vectors also depends on the corpus size, word frequency, and language. A larger corpus provides more examples for learning word relationships. Frequent words usually have more contexts to learn from, while rare words may have poorly trained vectors or be excluded by min_count. Language also matters because different languages have different vocabulary, spelling, and grammatical structures. Therefore, a model needs enough representative text in the target language to learn useful word vectors.

A5.  Averaging Word Vectors into a Message Vector

To create one message vector, we take the vectors of all known words in the message and calculate their average. This produces one fixed-size vector representing the entire message.

For example, consider three word vectors:

A = (2, 0, 4), B = (0, 2, 2), C = (1, 1, 3).

The average message vector is:

((2+0+1)/3, (0+2+1)/3, (4+2+3)/3) = (1, 1, 3).

However, averaging loses word order. For example, "good not bad" and "bad not good" contain the same words, so they produce the same average vector even though their word order is different.

If a message contains no words known to the Word2Vec model, I would represent it using an all-zero vector with the same number of dimensions as the word embeddings.

A6. Fitting Word2Vec and TF-IDF on Training Data

Word2Vec and TF-IDF should both be fitted on the training text only to prevent data leakage. Word2Vec learns word relationships from the training corpus, while TF-IDF learns its vocabulary and term statistics. Using test text during fitting would allow information from unseen data to influence the representation, making evaluation less reliable.

To compare the two representations fairly, I would use the same training and test split and keep the classifier fixed. For example, I would train one Logistic Regression model using Word2Vec message vectors and another Logistic Regression model using TF-IDF features. Both models should use the same classifier settings and evaluation metrics, such as accuracy, precision, recall, and F1. This helps measure the effect of changing the text representation.

A7.  Case Study: Word Embeddings for Text Classification

A study by Michel, Ravichander, and Rijhwani (2017), titled "Does the Geometry of Word Embeddings Help Document Classification?", investigated the use of word embeddings for sentiment classification.

The researchers used the Cornell Sentence Polarity (CSP) dataset, which contains positive and negative sentences. They used pre-trained Word2Vec embeddings from Google News and represented sentences by averaging their word vectors. Logistic Regression was used as the classifier.

The study compared its approach with a CNN baseline. On the CSP dataset, the CNN achieved 81.50% accuracy, while Average Word2Vec with Logistic Regression achieved 77.13%. Their proposed Persistent Homology representation achieved 53.19%.

One limitation of the comparison is that the CNN and Logistic Regression used different classifiers, making it difficult to determine whether the performance difference was caused by the text representation or the classification algorithm. Also, the researchers used a random 10% test split because the dataset did not have a standard split.

Reference:

Michel, P., Ravichander, A., & Rijhwani, S. (2017). Does the Geometry of Word Embeddings Help Document Classification? A Case Study on Persistent Homology-Based Representations. Proceedings of the 2nd Workshop on Representation Learning for NLP, 235–240. https://aclanthology.org/W17-2628/



### Task 1 – Explore and Split

The cleaned dataset contains 5,140 SMS messages: 4,498 Ham messages and 642 Spam messages. It was divided into 80% training data and 20% testing data using stratification.

Stratification preserves the original proportion of Spam and Ham messages in both sets. This ensures that the training and testing data have similar class distributions, making model evaluation more reliable.

### Task 2 – Tokenization

I used NLTK's `word_tokenize()` to split SMS messages into individual tokens. Before tokenization, I converted the text to lowercase to make words such as "FREE" and "free" consistent. I also removed punctuation by keeping only tokens that start with a letter or digit.

For example, "Claim your FREE prize now!" becomes `['claim', 'your', 'free', 'prize', 'now']` after preprocessing.

### Task 3 – Train CBOW and Skip-gram

I trained two Word2Vec models using the same training tokens and settings: `vector_size=50`, `window=3`, `min_count=2`, and `epochs=20`. I used `workers=1` and `seed=7` for both models.

The CBOW model used `sg=0`, while the Skip-gram model used `sg=1`. I printed the vocabulary size of each model and the first five coordinates of the word "free" to inspect their learned representations.


### Task 4 – Inspect the Embeddings

I inspected the word embeddings by selecting the word "free" and finding its five nearest neighbors in both CBOW and Skip-gram. I also compared the cosine similarities of two word pairs: "good" and "great", and "free" and "win".

For the "good" and "great" pair, I calculated cosine similarity manually using the dot product and vector lengths, then compared it with the CBOW model's result.

The nearest neighbors and similarity scores show how Word2Vec learns relationships from surrounding words. For example, "free" and "win" may be associated because they often appear in promotional SMS messages.

### Task 5 – Build Message Vectors

I used the CBOW model to convert each SMS into one message vector by averaging the vectors of all known words. Each message is represented by 50 numerical features.

The training matrix contains 4,112 messages, while the testing matrix contains 1,028 messages. Both matrices have 50 columns because the Word2Vec model uses `vector_size=50`.

For messages containing no known words, I used an all-zero vector with 50 dimensions. I also counted how many test messages required zero vectors.

### Task 6 – Train Three Models

I trained three classification models using the same training and testing messages.

1. **Model 1:** Mean CBOW word vectors with a Random Forest classifier using 200 trees.
2. **Model 2:** Mean CBOW word vectors with Logistic Regression using `max_iter=1000`.
3. **Model 3:** TF-IDF features with Logistic Regression using `max_iter=1000`, English stop words, and unigrams and bigrams.

All classifiers used `class_weight="balanced"` and `random_state=7`. TF-IDF was fitted on the training text only and then used to transform the testing text.

### Task 7 – Evaluate and Compare

I evaluated the three models using accuracy, spam precision, spam recall, spam F1, and false alarms. I also generated labeled confusion matrices for Model 2 (Word2Vec + Logistic Regression) and Model 3 (TF-IDF + Logistic Regression).

To compare the effect of changing the text representation, I kept Logistic Regression fixed and compared its performance with CBOW vectors and TF-IDF features. The comparison shows how the choice of text representation affects the model's ability to detect spam and avoid false alarms.

**Results and interpretation:** To be completed using the actual results from the Python script.

### Task 8 – Analyze Mistakes

I examined up to five missed spam messages and five false alarms from Model 1 (Random Forest with CBOW vectors).

Missed spam messages are actual spam messages predicted as ham, while false alarms are actual ham messages predicted as spam.

I inspected the examples to identify patterns in the model's mistakes. The examples can help explain which types of messages are difficult for the classifier to distinguish.

**Observed patterns:** To be completed after reviewing the actual messages printed by the script.

### Task 9 – Inspect the Effect of Averaging

I created two messages containing the same words in different orders: "good movie very nice" and "very nice movie good".

After converting both messages into mean word vectors, I used `np.allclose()` to compare them. The result was `True`, meaning both vectors are approximately equal.

This shows that averaging word embeddings does not preserve word order. Therefore, the classifier can learn information about the words and their meanings, but it cannot distinguish messages based on the order in which those words appear.

### Task 10 – Predict New Messages

I created five new messages: three spam-like messages and two normal personal messages. I used the same tokenizer, the fitted CBOW word vectors, and Model 1 (Random Forest) to predict their labels.

The model's predictions were printed for each message.

The prediction that surprised me most was **[insert the surprising prediction here]** because **[explain why you expected a different result]**.

This experiment shows how a trained model can classify new messages that were not included in its training data. However, its predictions may not always match human expectations.