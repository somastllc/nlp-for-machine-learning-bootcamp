# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Word embeddings compared with TF-IDF

A word embedding is a learned, dense numerical vector assigned to a word. The vector’s dimensions are learned from context rather than directly named by people; individual coordinates usually do not have a simple standalone interpretation. For a vocabulary of 20,000 words, a 50-dimensional embedding represents each word with 50 real values.

TF-IDF instead represents a whole document with a sparse vector whose dimensions correspond to vocabulary terms. A coordinate such as the `refund` column indicates the TF-IDF weight of that term in the document; most coordinates are zero because most documents use only a small part of the vocabulary. In an embedding, a coordinate is one learned latent dimension of the word representation, not a word count. Embeddings can place contextually related words near each other, while TF-IDF keeps explicit lexical features.

### 2. How Word2Vec learns from context

Word2Vec trains a small prediction model on word windows. CBOW (continuous bag-of-words) uses the surrounding context to predict the center word; skip-gram uses the center word to predict surrounding words. Training adjusts the word vectors so that words useful for these context-prediction tasks become well positioned in the learned space. The vectors are therefore shaped by recurring contexts in the training corpus.

For the sentence “The curious cat chased mice,” using a window of two around `chased`, CBOW can take `[curious, cat, mice]` as context and predict `chased`. Skip-gram takes `chased` and learns to predict `curious`, `cat`, and `mice` as nearby words. CBOW gathers several context words for one target, whereas skip-gram generates multiple context predictions from one target.

### 3. Cosine similarity and nearest neighbors

Cosine similarity measures the angle between two vectors: `cos(a,b) = (a · b)/(||a|| ||b||)`. For `a=[1,2]` and `b=[2,1]`, the dot product is 4 and each vector length is `sqrt(5)`, so cosine similarity is `4/5 = 0.8`. A high cosine score means the vectors point in similar directions; it does not prove the words are synonyms.

Word2Vec learns from contexts, so words used in similar situations can become neighbors even if their meanings differ. For instance, `doctor` and `hospital` may be close because they frequently occur in related contexts. A single static vector can also combine multiple senses of a word such as `bank`, making nearest neighbors reflect several contexts at once.

### 4. Word2Vec training parameters and data

`vector_size` sets the number of learned values per word: more dimensions allow more distinctions but require more data and computation. `window` determines how many nearby words count as context; small windows often emphasize local and syntactic patterns, while larger windows collect broader topical associations. `min_count` excludes words occurring fewer than the chosen number of times, which controls vocabulary coverage and noise. `epochs` is the number of passes over training examples; too few may underfit, while more passes can overfit a small corpus.

Rare words have few examples from which to learn stable vectors, and a `min_count` cutoff may exclude them completely. Larger or more varied corpora give models more contexts and improve coverage, while a small domain corpus may yield unstable neighbors. Language affects tokenization, inflection, spelling variation, and which forms meet the frequency threshold; these factors influence which words receive useful vectors.

### 5. Averaging word vectors into a message vector

To turn a message into one fixed-size vector, average the embeddings of its known tokens coordinate by coordinate. For example, if `good=[2,0]` and `movie=[0,2]`, the message “good movie” becomes `[1,1]`. A mean is independent of word order, so “good not” and “not good” receive the same average if they contain the same token vectors; it also dilutes an important word among many ordinary words. If no token has a learned vector, an all-zero vector is a clear fallback, though the classifier receives no lexical evidence from that message.

### 6. Fit learned representations only on training data

Word2Vec learns vocabulary and context relationships from its input corpus, even though it does not use class labels. If test messages are included, their vocabulary and co-occurrence structure influence the representation and leak information from the held-out set. TF-IDF likewise learns its vocabulary and document frequencies, so it too should be fit on training text only and then used to transform test text.

To isolate the effect of representation, use one stratified split and the same train/test messages, and train the same classifier with the same hyperparameters on each feature matrix. This assignment’s two Logistic Regression models (mean CBOW vectors and TF-IDF) make that controlled comparison, while the Random Forest result also tests a different classifier and should be interpreted separately.

### 7. Case study: CNN sentence classification with Word2Vec

Kim (2014) evaluated sentence classification on seven benchmarks, including movie-review sentiment, customer-review sentiment, subjectivity, question type, and opinion polarity. The study initialized a convolutional neural network with 300-dimensional CBOW Word2Vec vectors trained on 100 billion words of Google News. The internal baseline, CNN-rand, used randomly initialized word vectors; the comparison variants kept the pretrained vectors fixed, fine-tuned them, or used both static and trainable channels.

Pretrained embeddings substantially improved results over random initialization on all seven datasets. For example, on the binary Stanford Sentiment Treebank (SST-2), CNN-rand reached 82.7% accuracy, CNN-static 86.8%, CNN-non-static 87.2%, and CNN-multichannel 88.1%; the authors report that the CNN models improved on the state of the art on four of seven tasks. A limitation is that this experiment compares CNN variants, not averaged Word2Vec vectors with TF-IDF under a fixed classifier; it demonstrates the utility of pretrained embeddings within a CNN, not that embeddings always beat sparse lexical features.

## Part B – Practical

The practical results below were generated by `word_embeddings_practice.py` using the cleaned UCI SMS Spam Collection. The script fixes one stratified 80/20 split with `random_state=7` and fits both word embeddings and TF-IDF using training messages only.

### Results and task answers

#### Task 1: Explore and split

The cleaned corpus has 5,160 messages: 4,518 ham and 642 spam. The split gives 4,128 training messages with 12.4516% spam and 1,032 test messages with 12.4031% spam; stratification keeps the class proportion approximately consistent across the two sets.

#### Task 2: Tokenize

For `Claim your FREE prize now!`, the script lowercases and tokenizes with NLTK, producing `['claim', 'your', 'free', 'prize', 'now']`. The rule keeps tokens beginning with a word character, so the exclamation mark is excluded while words and numbers remain; lowercasing makes capitalization variants match one vocabulary entry.

#### Task 3: CBOW and skip-gram

Both Word2Vec models were trained on the same training tokens with vector size 50, window 3, minimum count 2, 20 epochs, one worker, and seed 7. Each learned a vocabulary of 3,552 words. The first five coordinates for `free` are printed in `output.txt`; the CBOW and skip-gram coordinates differ because they optimize different prediction tasks.

#### Task 4: Neighbors and cosine

For CBOW, the five nearest neighbors of `free` are `reply`, `claim`, `stop`, `txt`, and `or`; these are plausible SMS spam-related context associations. The CBOW similarities are `cos(free, win)=0.865787` and `cos(good, great)=0.955963`; skip-gram gives 0.447548 and 0.643958 for those pairs. For `free` and `win`, dot product `8.61638069`, lengths `4.50464773` and `2.20929170`, give cosine `8.61638069/(4.50464773×2.20929170)=0.86578685`, matching the model method. Skip-gram's neighbors are less intuitive here, which is consistent with learning from a relatively small, short-message corpus rather than a very large general text collection.

#### Task 5: Message vectors

The averaged CBOW training matrix has shape `(4128, 50)` and the test matrix `(1032, 50)`. Four test messages had no token in the fitted embedding vocabulary and therefore received zero vectors. Averaging preserves a fixed width but gives each known token equal influence.

#### Task 6: Classifiers

The script trained a balanced Random Forest on averaged CBOW vectors, balanced Logistic Regression on the same vectors, and balanced Logistic Regression on training-fit English-stopword unigram/bigram TF-IDF. All three use the same training and test messages, and each classifier uses `random_state=7`. The TF-IDF matrix has 31,100 features, compared with the 50 dimensions of a mean embedding.

#### Task 7: Comparison and confusion matrices

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | False alarms |
|---|---:|---:|---:|---:|---:|
| Mean CBOW + Random Forest | 0.9622 | 0.8618 | 0.8281 | 0.8446 | 17 |
| Mean CBOW + Logistic Regression | 0.9147 | 0.6020 | 0.9219 | 0.7284 | 78 |
| TF-IDF + Logistic Regression | 0.9767 | 0.9000 | 0.9141 | 0.9070 | 13 |

Confusion matrices use rows as actual `[ham, spam]` and columns as predicted `[ham, spam]`:

| Model | Confusion matrix |
|---|---|
| Mean CBOW + Logistic Regression | `[[826, 78], [10, 118]]` |
| TF-IDF + Logistic Regression | `[[891, 13], [11, 117]]` |

With Logistic Regression held fixed, TF-IDF has higher accuracy (0.9767 vs 0.9147), precision (0.9000 vs 0.6020), and F1 (0.9070 vs 0.7284), while mean CBOW has slightly higher spam recall (0.9219 vs 0.9141). The averaged representation may blur individual word cues, and the TF-IDF model keeps explicit weighted unigram and bigram features.

#### Task 8: Error analysis

The Random Forest missed 22 spam messages and produced 17 false alarms; five examples of each are in `output.txt`. Missed spam includes unusual financial promotions, ringtone/service alerts, and one-off campaign wording, while false alarms include a legitimate “free download” message and short or culturally specific ham. This suggests the averaged vectors can capture broad context but may not distinguish intent or rare local phrases reliably.

#### Task 9: Averaging and order

The messages “free cash win” and “win free cash” yield identical first five coordinates, and `np.allclose` reports `True` for the full vectors. Since averaging is commutative, the classifier cannot use token order to distinguish these messages; it receives only the mean of the known word embeddings.

#### Task 10: New messages

The Random Forest predicts both prize/account examples as spam and all three meeting, appointment, and personal-call examples as ham. All five predictions match the intended labels written with the examples. None was particularly surprising, but these are hand-written examples rather than a separate validation set, so the results only illustrate how the fitted model responds to these texts.

### Phone spam-filter recommendation

For this split, I would choose TF-IDF with balanced Logistic Regression. It has the best spam F1 (0.9070), a high spam recall of 0.9141, and only 13 false alarms; by comparison, mean CBOW with Random Forest has lower recall and 17 false alarms, while mean CBOW with Logistic Regression catches slightly more spam but triggers 78 false alarms. In a phone inbox, a false alarm can hide a wanted message, so I prefer the TF-IDF model’s stronger precision and smaller false-alarm count while still catching most spam.

## References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781)
2. Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification*. In Proceedings of EMNLP 2014, 1746–1751. [ACL Anthology](https://aclanthology.org/D14-1181/)
3. Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5CC84](https://doi.org/10.24432/C5CC84)
4. Course lesson: *Lesson 5 project script, SMS spam classification with word embeddings*. [GitHub](https://github.com/somastllc/nlp-for-machine-learning-bootcamp/blob/main/code/sms-embedding-classification.py)
5. Course lesson: *SMS data processing script*. [GitHub](https://github.com/somastllc/nlp-for-machine-learning-bootcamp/blob/main/code/sms-data-processing.py)
