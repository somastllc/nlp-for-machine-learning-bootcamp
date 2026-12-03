# Word Embeddings: Assignment Answers

### 1. Define a word embedding. Compare a dense word embedding with a sparse TF-IDF document vector.

A word embedding is a way of representing a word as a list of numbers that captures its meaning and relationships with other words. A dense Word2Vec vector contains many numbers, where each coordinate represents a learned feature of the word, while a sparse TF-IDF vector contains mostly zeros, where each coordinate represents the importance of a particular word in a document.

### 2. Explain how Word2Vec learns from surrounding words.

Word2Vec learns by looking at words that appear near each other in sentences and learning their relationships. For example, in "The cat eats fresh fish", CBOW uses surrounding words ("The", "eats", "fresh", "fish") to predict the missing word "cat", while skip-gram uses "cat" to predict nearby words such as "The", "eats", "fresh", and "fish".

### 3. Define cosine similarity. Show a calculation with two short vectors.

Cosine similarity measures how similar two vectors are by comparing the angle between them, with a value closer to 1 meaning they point in a similar direction. For example, vectors A = [1, 2] and B = [2, 4] have a cosine similarity of 1, meaning they point in exactly the same direction. Words with different meanings can become nearest neighbors if they often appear in similar contexts.

### 4. Explain what vector_size, window, min_count, and epochs control.

- **vector_size:** Controls how many numbers are used to represent each word.
- **window:** Controls how many nearby words Word2Vec looks at.
- **min_count:** Removes words that appear fewer times than the selected minimum.
- **epochs:** Controls how many times the model goes through the training data.


### 5. Explain how to average several word vectors into one message vector.

We can create one message vector by adding all the known word vectors together and dividing by the number of words. For example, "I love good food" becomes one vector by averaging the vectors for all four words, but averaging loses word order and may not understand the difference between "good food" and "food good". If a message has no known words, we can use a zero vector as its representation.

### 6. Explain why Word2Vec and TF-IDF should both be fitted on the training text.

Word2Vec and TF-IDF should be fitted only on training text to prevent data leakage, which happens when information from test data enters the training process. To compare them fairly, we can use the same training and testing data, the same classifier (such as Random Forest), and the same evaluation metrics, changing only the text representation.

### 7. Find one case study that uses word embeddings for text classification.

A 2024 study by Zhou and colleagues used the PISA 2012 problem-solving dataset, containing 16,763 student activity sequences. The researchers used CBOW Word2Vec to turn student actions into vectors and compared the results with TF-IDF and a Logistic Regression baseline, using models such as Random Forest and SVM. Random Forest with TF-IDF achieved an F1-score of 0.8419, while Random Forest with Word2Vec achieved 0.8221, showing that TF-IDF performed better in this comparison. One limitation is that the dataset contained student actions rather than normal sentences, so the results may not apply to every text classification problem.

