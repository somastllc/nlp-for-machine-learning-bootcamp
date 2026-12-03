# Assignment 5: Word Embeddings

## Part A: Research

### 1. Word embeddings compared with sparse TF IDF vectors

A word embedding is a short list of real numbers that stands for one word. The numbers are learned from text so that words used in similar contexts get similar vectors. Jurafsky and Martin say embeddings are "short, with number of dimensions d ranging from 50 to 1000", and they are dense, which means most values are not zero [1]. They contrast this with count based vectors, which are "very long vectors that are sparse, i.e. mostly zeros" [1]. Their point on why dense vectors can help is that a classifier then needs "to learn far fewer weights", and the smaller parameter space "possibly helps with generalization and avoiding overfitting" [1].

| | Dense word embedding | Sparse TF IDF document vector |
|:---|:---|:---|
| What it describes | One word | One whole document or message |
| Length | Small and fixed by choice, for example 50 | One slot for each word (or word pair) in the vocabulary, often thousands |
| Values | Real numbers, positive and negative, almost never zero | Non negative weights, mostly zero |
| How it is made | Learned by training a model on the surrounding words | Counted from the text and weighted by how rare each word is |
| Similar words | Get similar vectors, even if they never appear in the same message | Get unrelated slots, so "car" and "automobile" are as far apart as "car" and "banana" |
| What a coordinate means | See below | See below |

**What a coordinate means in each.** In a TF IDF vector, one coordinate has a clear name. Slot number 1,204 might be the word `free`, and its value is the weight of `free` in this message. If the value is 0, the word is not in the message. In an embedding, a single coordinate has no name. Coordinate 3 of the vector for `free` is just one number, and it does not stand for something like "money" or "offer" on its own. The meaning sits in the direction of the whole vector, in how it relates to the vectors of other words. That is the price of the dense form: it is harder to read, but it gives similar words similar vectors. Also, an embedding describes a word, so a message needs one more step to become a vector (question 5). Word2Vec embeddings are static, which means "one fixed embedding for each word in the vocabulary", whatever the sentence around it [1].

### 2. How Word2Vec learns from surrounding words

Word2Vec trains a very small model on one simple task: guess a word from its neighbours, or guess the neighbours from a word. The word vectors are the weights that the model learns while doing this. Mikolov and his co authors proposed two architectures [2].

* **CBOW (continuous bag of words)** predicts the middle word from the words around it. The words in the window are combined, and "the order of words in the history does not influence the projection" [2].
* **Skip gram** does the opposite. It takes one word and tries to predict the other words near it in the same sentence, within a maximum distance [2].

The work is made cheaper with negative sampling. Instead of scoring every word in the vocabulary, the model learns to tell the true neighbour from a few random noise words, with a logistic regression [3]. Jurafsky and Martin describe the skip gram version the same way: true target and context pairs are positive examples, random words are negative examples, and the learned weights become the embeddings [1].

**My own example.** Take the sentence `call now to claim your free prize` with a window of 2 words on each side, and the centre word `claim`.

| | Input | What the model tries to predict |
|:---|:---|:---|
| CBOW | now, to, your, free (the four neighbours together) | claim |
| Skip gram | claim | now, then to, then your, then free (four separate pairs) |

The window then moves along one word, so `your` becomes the centre word, and so on. After many passes over thousands of messages, words that keep appearing in the same neighbourhoods are pushed to similar vectors. CBOW looks at each position once, with all the neighbours together. Skip gram makes a separate prediction for each nearby word, so it does more work on the same text, which the cost formulas in the paper also show [2].

### 3. Cosine similarity

Cosine similarity measures the angle between two vectors, not how long they are. Jurafsky and Martin define it as the normalized dot product: the dot product divided by the product of the two lengths [1]. It is 1 when the vectors point the same way, 0 when they are at right angles, and negative when they point in opposite directions [1].

cosine(a, b) = (a · b) / (|a| × |b|)

**A calculation.** Let a = (1, 2, 2) and b = (2, 1, 3).

* Dot product: 1 × 2 + 2 × 1 + 2 × 3 = 2 + 2 + 6 = 10
* Length of a: square root of (1 + 4 + 4) = square root of 9 = 3
* Length of b: square root of (4 + 1 + 9) = square root of 14 = 3.742
* Cosine: 10 / (3 × 3.742) = 10 / 11.225 = 0.891

The two vectors point in nearly the same direction. If I double b to (4, 2, 6), the dot product is 20 and the length is 7.483, so the cosine is 20 / (3 × 7.483) = 0.891 again. Length does not matter. For a second check, (−1, 2, 0) and (2, 1, 0) have a dot product of −2 + 2 + 0 = 0, so their cosine is 0. They are at right angles. Jurafsky and Martin also explain why they do not use the raw dot product: it is larger for frequent words, since "more frequent words have longer vectors" [1].

**How words with different meanings become nearest neighbours.** Word2Vec only sees contexts, not meanings. Two words that appear in the same kinds of sentences get close vectors, even when they mean different things. The words `good` and `bad` are a classic case, because both fit in "the food was ___". Window size also matters. Jurafsky and Martin write that with long windows "the highest cosine words to a target word w tend to be words that are topically related but not similar", and that shorter windows give vectors that are "a bit more syntactic" [1]. In a spam corpus, words from the same kind of offer, such as `free`, a phone brand and a ringtone, can end up as neighbours because they share advertisement contexts, not because they mean the same. Embeddings also copy the bias in the text they learn from: "embeddings, alas, also reproduce the implicit biases and stereotypes that were latent in the text" [1].

### 4. What the Word2Vec settings control, and what corpus, frequency and language change

The gensim documentation describes the four settings like this [4].

| Setting | What it controls | Gensim default |
|:---|:---|:---:|
| `vector_size` | "Dimensionality of the word vectors", the length of each word vector | 100 |
| `window` | "Maximum distance between the current and predicted word within a sentence" | 5 |
| `min_count` | "Ignores all words with total frequency lower than this" | 5 |
| `epochs` | "Number of iterations (epochs) over the corpus", how many times the model reads all the training text | 5 |

**Effect of each setting.** A larger `vector_size` gives each word more room, but it needs more text to fill that room with useful values. Typical sizes are between 50 and 1000 [1]. A small `window` makes the neighbours more about grammar and exact substitutes, and a large one makes them more about the topic [1]. A higher `min_count` throws away more rare words. They are removed from the vocabulary, so later they count as unknown words. More `epochs` give the model more chances to improve on a small corpus, but every pass costs time, and too many passes can fit the quirks of a small corpus (my own reasoning). Levy, Goldberg and Dagan found that much of the advantage of embeddings comes from "certain system design choices and hyperparameter optimizations" and not only from the algorithm [5], so these settings matter. In gensim, `seed` and `workers=1` are also needed to make a run repeatable, and the documentation adds that across separate Python launches the `PYTHONHASHSEED` environment variable must be fixed as well [4].

**Corpus size.** Embeddings need a lot of text. Mikolov and co authors trained on billions of words, and when they cut a training set to 6 billion words their accuracy fell to 66 percent, which they took as a sign that "the large amount of the training data is crucial" [3]. An SMS corpus of a few thousand messages is tiny in comparison, so its vectors are noisy.

**Word frequency.** A word seen only twice has two contexts to learn from, so its vector is weak. The same paper says that dropping some very frequent words while training makes training 2 to 10 times faster and "improves accuracy of the representations of less frequent words" [3]. Frequent words get good vectors, and rare words do not. So `min_count` is a balance between a large vocabulary and reliable vectors.

**Language.** Alabi and co authors tested embeddings for Yorùbá and Twi, two African languages with little clean text. Facebook's large pre trained fastText vectors scored about 0.14 on a word similarity test for both languages, but vectors trained on small, carefully cleaned corpora reached about 0.39 for both. They conclude that "the data quality, processing and model selection is more critical than in a high-resourced scenario" and note that noisy online text often drops diacritics [6]. I did not find a study on Somali, so what follows is my own inference: for Somali SMS, with spelling variants and mixing with English, a clean in domain corpus would probably matter more than a big noisy one, and an embedding that uses parts of words, like fastText, would help because many word forms are rare. Jurafsky and Martin make a similar point about fastText and rare word forms [1].

### 5. Averaging word vectors into a message vector

A classifier needs one fixed length vector per message, but a message has a different number of words. To get one, find the word vector of each known word in the message and take the mean, coordinate by coordinate. With 50 dimensions, every message gets 50 numbers, however long it is.

**An example.** Suppose a message has three known words with these 3 dimensional vectors: `claim` = (3, 1, 0), `now` = (1, 1, 2) and `prize` = (2, 4, 1). The sum is (6, 6, 3), and dividing by 3 gives the message vector (2, 2, 1).

**What averaging loses.**
1. **Word order.** `Call me, don't text` and `Text me, don't call` have the same known words, so they get exactly the same mean, though they ask for opposite things. This matches the general limit that word representations are "indifferent to word order" [3].
2. **Strength of a key word.** Each word counts the same. If a message has 20 chatty words and one strong spam word, the spam word only gets one twentieth of the weight, so its signal is diluted.
3. **Length and counts.** A message with the word `free` once and one with it five times can end up close together, since the mean only shows the average direction.
4. **Unknown words.** Words without a vector are skipped without any sign in the final vector.

**A message with no known words.** The mean of an empty list is undefined, so I would make a fixed choice. The simple one is an all zero vector, which keeps the code from failing. But then every such message gets the same prediction, which says nothing about the text. A better design is to add a flag feature that says "no known words", or to send such messages to a different model, for example a TF IDF model or a model that works on letters. I would also count how often this happens, to see if it is a real problem.

### 6. Fitting on training text, and a fair comparison

Both Word2Vec and TF IDF learn from text when they are fitted. Word2Vec learns the vocabulary and which words appear together. TF IDF learns the vocabulary and how rare each word is. If either is fitted on the test messages as well, information from the test set leaks into the features. This happens even though no labels are used. The scikit learn guide defines leakage as using "information that would not be available at prediction time", warns that it gives "overly optimistic performance estimates", and states the rule: "Test data should never be used to make choices about the model. The general rule is to never call `fit` on the test data" [7]. Real new messages will have words that the model has not seen, and a test set that was used in fitting hides this.

**How to design a fair comparison.** The aim is to change one thing and keep everything else the same.

* Use the same split for every model, the same train and test messages.
* Keep the classifier fixed, with the same settings and the same `class_weight`, and change only the text representation. In this assignment that means Logistic Regression on mean CBOW vectors against Logistic Regression on TF IDF.
* Fit each representation on the training text only.
* Use the same metrics, and look at both kinds of mistakes, not only accuracy.
* Choose settings with a validation set or cross validation inside the training data, and use the test set once at the end.
* Repeat with several seeds, because Word2Vec starts from random vectors, and look at the spread before calling one result better.

Two cautions of my own. First, the TF IDF model in this assignment also uses stop words and bigrams, so more than one thing differs between the two representations. Second, the Random Forest and the Logistic Regression are different classifiers, so comparing model 1 with model 3 mixes two changes at once.

### 7. Case study: embeddings against TF IDF for SMS spam

**Paper.** Ababneh, A. and Younes, M. B. (2026). ML Based SMS Messaging Spam Detection: Impacts of Text Feature Extraction Techniques. *Journal of Cybersecurity and Privacy*, 6(4), article 125 [8].

**Data.** The models were trained on the UCI SMS Spam Collection, 5,574 messages (4,827 ham and 747 spam). This is the same collection as my course data. They were tested in two ways. In domain means a test on the same collection. Out of domain means a test on a merged set of 15,393 messages (10,848 ham and 4,545 spam) from three other sources: a Nigerian SMS set, a Mendeley scam set and a Kaggle set [8].

**Representations.** TF IDF with 500 to 5,000 features was the classical method and works as the baseline, although the paper does not name a formal baseline. The static embedding was GloVe vectors trained on Wikipedia and Gigaword, in sizes from 50 to 300. They also tested contextual sentence models (SBERT and others) and an LSTM. Word2Vec is only discussed in the paper, not tested. Each representation was combined with five classifiers: SVM, Random Forest, KNN, Decision Tree and Logistic Regression [8].

**Results** (best setting for each representation, from the paper's summary tables) [8]:

| Representation (best classifier) | Test | Accuracy | Precision | Recall | F1 |
|:---|:---|:---:|:---:|:---:|:---:|
| TF IDF, 5000 features (SVM) | In domain | 98% | 98% | 88% | 92% |
| GloVe, 300 dimensions (KNN) | In domain | 95% | 81% | 87% | 84% |
| SBERT all mpnet base v2 (SVM) | In domain | 98% | 97% | 91% | 94% |
| TF IDF (SVM) | Out of domain | 78% | 81% | 36% | 50% |
| GloVe, 300 dimensions (KNN) | Out of domain | 75% | 58% | 49% | 53% |
| SBERT all mpnet base v2 (SVM) | Out of domain | 76% | 65% | 50% | 53% |

On the same collection, TF IDF beat the static GloVe embeddings (F1 92 against 84). On new data, every method fell a lot. GloVe caught more spam than TF IDF (recall 49 against 36) but with lower precision, and its F1 was only 3 points higher. The authors say that the more advanced embeddings did best overall, and that recall falls sharply for all methods on out of domain spam [8].

**One limitation of the comparison.** The best result for each representation comes from a different classifier: TF IDF with an SVM, GloVe with KNN. So the gap between them mixes the effect of the representation with the effect of the classifier, which is the exact problem that question 6 describes. A fair test of the representation would keep one classifier fixed. A second warning: I read the paper through a text summary, and the text has some small conflicts with its own tables, such as which classifier was best for one method. I used only the numbers from the summary tables, and they should be checked against the paper before anyone quotes them.

## Part B: Practical

All results below come from my script `word_embeddings_practice.py`. I ran it in Google Colab and saved the print out in `output.txt`. Spam is the positive class. There is one stratified split (`test_size=0.2`, `random_state=7`), and I reused it for every step. Word2Vec was trained with `workers=1` and `seed=7`, but the gensim documentation says a run is only fully repeatable if `PYTHONHASHSEED` is fixed too [4], so a new run may give slightly different numbers.

### Task 4: the cosine calculation

I used the CBOW vectors of `free` and `win`. The script printed:

* Dot product of the two vectors: 23.5942
* Length of `free`: 6.6868, length of `win`: 3.9516
* Cosine = 23.5942 / (6.6868 × 3.9516) = 23.5942 / 26.4236 = 0.8929
* The gensim `similarity` function gave 0.8929, so they match (the script prints `Same result: True`).

### Task 7: comparison table

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | False alarms | Missed spam |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 1) Mean CBOW vectors + Random Forest | 0.974 | 0.924 | 0.859 | 0.891 | 9 | 18 |
| 2) Mean CBOW vectors + Logistic Regression | 0.940 | 0.694 | 0.922 | 0.792 | 52 | 10 |
| 3) TF IDF + Logistic Regression | 0.977 | 0.900 | 0.914 | 0.907 | 13 | 11 |

Confusion matrix of model 2 (rows are the real class, columns are the prediction):

| | Predicted spam | Predicted ham |
|:---|:---:|:---:|
| **Actual spam** | 118 | 10 |
| **Actual ham** | 52 | 848 |

Confusion matrix of model 3:

| | Predicted spam | Predicted ham |
|:---|:---:|:---:|
| **Actual spam** | 117 | 11 |
| **Actual ham** | 13 | 887 |

### Short answers

**Task 1: explore and split.** After cleaning there are 5,140 messages: 4,498 ham and 642 spam, which is 12.49 percent spam. The training set has 4,112 messages (514 spam, 12.5 percent) and the test set has 1,028 messages (128 spam, 12.45 percent). Stratification keeps the share of each class the same in both parts, so the rare class is not lost or overrepresented in the test set by chance.

**Task 2: tokenize.** My rules are: make the text lowercase, split it with NLTK `word_tokenize`, and keep only the tokens that start with a letter or a digit. For the example spam message, `Urgent!` became `urgent` and `Landline.` became `landline`, so case is gone. The tokens `!`, `.`, `*` and `&` were dropped, so punctuation is gone too, but numbers such as `09061749602` stay. The rules have side effects: `T&Cs` became two tokens, `t` and `cs`, and the broken pound sign in `å£10,000` stayed inside one token, because the raw data holds that bad character. Dropping `!` also removes a signal that spam often has.

**Task 3: CBOW and skip gram.** Both models have the same vocabulary size, 3,309 words, because they read the same tokens with the same `min_count=2`. The first five coordinates of `free` are very different in the two models (CBOW 1.261, 1.282, 1.281, 1.234, −1.167 and skip gram 0.988, 0.079, 0.358, 0.142, −0.411). So the numbers of one model cannot be compared with those of the other, and no single coordinate has a meaning on its own.

**Task 4: inspect the embeddings.** The five nearest neighbours of `free` in CBOW are `mins`, `reply`, `87021`, `nokia` and `tone`. In skip gram they are `unlimited`, `100`, `camcorder`, `bluetooth` and `200`. The association I found is that `free` sits with the words of mobile offers: minutes, ringtones, phone brands, a reply code and amounts. They are not synonyms of `free`. They share the contexts of advertisements, so the model learned what spam texts talk about. The cosine of `free` and `win` is 0.893 in CBOW and 0.520 in skip gram, and `good` and `great` give 0.893 and 0.677. It surprised me that CBOW gave `free` and `win` the same score as a true pair of synonyms, so I would not trust a high cosine from a corpus this small without checking the neighbours.

**Task 5: message vectors.** The training matrix has the shape (4112, 50) and the test matrix has the shape (1028, 50), so every message is now 50 numbers. Five test messages need a zero vector: `:)`, `hanks lotsly!`, `\ER`, a web address and `Beerage?`. All five are ham. Some of them (`:)` and `\ER`) have no tokens left after my rules, and for `hanks lotsly!` both words are unknown.

**Task 6: three models.** Models 1 and 2 use 50 features per message, and model 3 uses 30,789 TF IDF features, of which only 0.047 percent of the cells in the training matrix are not zero. The embeddings give a much smaller and denser input, but the next tasks show if this helps.

**Task 7: evaluate and compare.** When I kept Logistic Regression fixed and changed the representation from mean CBOW vectors to TF IDF, recall stayed about the same (0.922 to 0.914, which is 118 and 117 spam caught). The big change was in false alarms, which fell from 52 to 13, so precision went from 0.694 to 0.900 and F1 from 0.792 to 0.907. The mean vectors with balanced class weights flagged many ham messages as spam. A caution: this is not a pure test of one change, because the TF IDF model also uses stop words and bigrams, and the result comes from one split and one training run.

**Task 8: mistakes of model 1.** The model missed 18 spam messages and raised 9 false alarms. The missed spam often sounds like private chat: `Hi babe its Chloe, how r u? I was smashed on saturday night...` and `I don't know u and u don't know me. Send CHAT to 86688 now...`. Most of their words are known and chatty, and the few spam words (`150p`, `STOP`, a short code) are only a small part of the average, so the message vector looks like normal talk. Among the first five false alarms, three are messages with no known words, `:)`, `hanks lotsly!` and `\ER`. Their zero vector went to the spam class, so a rule for empty vectors is needed.

**Task 9: the effect of averaging.** Message A is `call me to win a free prize` and message B is `prize free a win to me call`. Both have the same seven known words, and `np.allclose` returned `True`, so the two mean vectors are the same. Both models predicted spam for both messages. This shows that the classifier gets only the average of the word vectors, so it cannot know the order of the words, and a scrambled message looks exactly like the real one.

**Task 10: new messages.** Model 1 called my two spam messages spam, with probabilities 0.98 (the free prize message) and 0.97 (the 500 pound reward message). It called my two ham messages ham, with spam probabilities of 0.01 (lunch tomorrow) and 0.00 (call you when I get home). The surprise was the tricky message, `Free entry to the lecture tonight, just bring your student card`, which is a normal message from my side, but the model called it spam with a probability of 0.94. The words `free entry` are strong spam words in this data, and averaging lets them pull the whole message toward spam, even though the other words are harmless. It was the most surprising because the model was very sure and still wrong.

### Which model for a phone's spam filter?

Among these three models I would choose model 3, TF IDF with Logistic Regression. It has the best accuracy (0.977) and the best spam F1 (0.907), it catches 117 of the 128 spam messages (recall 0.914), and it raises 13 false alarms in 900 real messages. Model 2 catches a similar amount of spam but raised 52 false alarms, which is too many for a phone. Model 1 has the fewest false alarms (9), but it misses 18 spam messages (recall 0.859), and three of its first five false alarms came from messages with no known words, so it also needs an extra rule for empty messages. The mean CBOW vectors did not help here: they gave a smaller input, but they lost word order and the weight of single strong words (task 9), and the corpus is too small for good vectors. For this use, I think a false alarm is the worse mistake. A real message sent to the spam folder, such as a bank code, a delivery note or a message from family, can cost the person something, while a missed spam message is only an annoyance. So the false alarm count should count more than recall when choosing. If false alarms alone decided, model 1 would win by 4 messages, but I do not think that gap is worth 7 more missed spam messages and the empty message problem. The result has limits, since it comes from one split with 128 spam messages, and the Word2Vec runs start from random vectors, so a few messages difference between model 1 and model 3 is not a strong result. Before I trust it, I would repeat the test with several seeds. Also, on this same split in Assignment 4, plain counts with Naive Bayes had only 3 false alarms and 12 missed spam, which is better on false alarms than all three models here, so the simple model is still the one to beat.


## References

[1] Jurafsky, D. and Martin, J. H. *Speech and Language Processing*, draft. Chapter 5, "Embeddings" (August 2025 draft). https://web.stanford.edu/~jurafsky/slp3/old_aug25/5.pdf

[2] Mikolov, T., Chen, K., Corrado, G. and Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space. arXiv:1301.3781. https://arxiv.org/abs/1301.3781

[3] Mikolov, T., Sutskever, I., Chen, K., Corrado, G. and Dean, J. (2013). Distributed Representations of Words and Phrases and their Compositionality. Advances in Neural Information Processing Systems 26. arXiv:1310.4546. https://arxiv.org/abs/1310.4546

[4] gensim developers. Documentation of the `Word2Vec` class (`gensim.models.word2vec`), read from the parameter descriptions in gensim version 4.4.0.

[5] Levy, O., Goldberg, Y. and Dagan, I. (2015). Improving Distributional Similarity with Lessons Learned from Word Embeddings. *Transactions of the Association for Computational Linguistics*, 3, 211 to 225. https://aclanthology.org/Q15-1016/

[6] Alabi, J. O. and co authors (2020). Massive vs. Curated Word Embeddings for Low Resourced Languages: the Case of Yorùbá and Twi. *Proceedings of LREC 2020*. https://arxiv.org/abs/1912.02481

[7] scikit learn developers. "Common pitfalls and recommended practices", section on data leakage (version 1.9). https://scikit-learn.org/1.9/common_pitfalls.html

[8] Ababneh, A. and Younes, M. B. (2026). ML Based SMS Messaging Spam Detection: Impacts of Text Feature Extraction Techniques. *Journal of Cybersecurity and Privacy*, 6(4), 125. https://doi.org/10.3390/jcp6040125
