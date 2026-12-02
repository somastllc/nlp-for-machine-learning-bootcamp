# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Word embedding vs sparse TF-IDF vector

A **word embedding** is a list of real numbers (a dense vector, usually 50–300 long) that represents one word. The numbers are learned from text so that words used in similar contexts get similar vectors (Jurafsky & Martin, 2025). A **TF-IDF document vector** is different: it represents a whole message, it has one coordinate for every term in the vocabulary, and most coordinates are zero, so it is sparse (Salton & Buckley, 1988).

| | Dense word embedding | Sparse TF-IDF document vector |
|---|---|---|
| Represents | One word | One document (SMS) |
| Length | Small and fixed (50 in my practical) | Size of the vocabulary (30,390 features in my practical) |
| Values | Mostly non-zero real numbers, can be negative | Mostly zero, non-negative weights |
| How it is made | Learned by a neural model from word contexts | Counted: term frequency × inverse document frequency |
| Similar meaning | Similar words get close vectors | Different words never share a coordinate |

**What one coordinate means:**
- *TF-IDF:* one coordinate stands for one term (or two-word phrase). For the message "free prize now", the coordinate for "free" holds that word's TF-IDF weight in this message: how often it appears here, scaled up if it is rare across all messages. You can read it directly.
- *Embedding:* one coordinate (for example, dimension 3) has no separate meaning that people can name. In my CBOW model, coordinate 3 of "free" was 1.2805, but this number only makes sense together with the other 49 numbers. The meaning is in the direction and distance of the whole vector.

### 2. How Word2Vec learns from surrounding words

Word2Vec reads the training text with a small window that slides over each sentence. For every position, one word is the **target** and the words around it are the **context** (Mikolov et al., 2013a). The model is a small neural network that tries to predict one from the other. The word vectors are the weights that the network adjusts to make better predictions. In practice, training uses a shortcut such as negative sampling, so it does not need to score every word in the vocabulary (Mikolov et al., 2013b).

My sentence: **"claim your free prize now"**, with window = 2, target word = "free".

| Model | Input | Prediction target |
|---|---|---|
| CBOW | The context words: claim, your, prize, now (their vectors are averaged) | The target word: free |
| Skip-gram | The target word: free | Each context word, one pair at a time: free → claim, free → your, free → prize, free → now |

CBOW is usually faster to train, because it makes one prediction per position. Skip-gram makes several, and it is often reported to work better for rarer words (Mikolov et al., 2013a).

### 3. Cosine similarity

**Cosine similarity** measures the angle between two vectors. It ignores the length of the vectors and looks only at direction:

cos(a, b) = (a · b) / (|a| × |b|)

The value is between −1 (opposite direction) and 1 (same direction). A value near 0 means the vectors are unrelated.

**Calculation:** a = (1, 2, 0) and b = (2, 1, 1).
- Dot product: a · b = (1×2) + (2×1) + (0×1) = 4
- Length of a: √(1² + 2² + 0²) = √5 ≈ 2.236
- Length of b: √(2² + 1² + 1²) = √6 ≈ 2.449
- Cosine similarity = 4 / (2.236 × 2.449) = 4 / 5.477 ≈ **0.730**

For c = (0, 0, 3), a · c = 0, so cos(a, c) = 0: the vectors point in unrelated directions.

**How words with different meanings can become nearest neighbors:** Word2Vec learns from *context*, not from meaning. Two words that appear in the same kinds of sentences get similar vectors, even if they mean opposite things. "Hot" and "cold" both appear in "the tea is very ___". In my practical, the nearest neighbors of "free" in CBOW were mins, reply, 87021, nokia and tone. None of these is a synonym of "free", but all of them appear in the same spam offers ("reply to 87021 to get a free nokia tone"). Small training data can make this stronger, because a few repeated messages dominate the contexts.

### 4. What the settings control

| Setting | What it controls |
|---|---|
| `vector_size` | The length of each word vector (the number of dimensions). |
| `window` | The maximum distance between the target word and a context word within a sentence. With `window=3`, up to 3 words on each side are used. |
| `min_count` | Words with a total frequency below this number are ignored and get no vector. |
| `epochs` | The number of passes over the whole training corpus. |

(Gensim documentation, 2024; Řehůřek & Sojka, 2010.) Levy et al. (2015) show that settings like these can change results as much as the choice of algorithm.

**How corpus size, word frequency and language affect the vectors:**
- **Corpus size:** With little text, each word has few examples, so its vector is noisy. A large `vector_size` on a small corpus can overfit. My training set had only 4,112 messages and a vocabulary of 3,309 words, so I used a small `vector_size` of 50. More `epochs` can help a small corpus a little, but they cannot add new information.
- **Word frequency:** A word that appears only once or twice gets very few updates, so its vector is unreliable. `min_count` removes these words, but then they count as unknown, and a message made only of unknown words has no vector (5 test messages in my practical). Very frequent words like "the" and "you" get good vectors, but they carry little information about the topic.
- **Language:** Languages with many word forms for one word (for example Finnish or Arabic) split the counts across many forms, so each form is rarer. Informal text such as SMS has abbreviations and spelling variants ("u", "lor", "txt"), which also split counts. Languages written without spaces need a good tokenizer before Word2Vec can be used at all. All of these reduce the number of words that get useful vectors.

### 5. Averaging word vectors into a message vector

To make one vector for a message with words w₁ … wₙ, take the vectors of the words that the model knows and compute their mean:

message vector = (v₁ + v₂ + … + vₙ) / n

The result has the same length as one word vector, so every message, short or long, gives one fixed-size row for a classifier.

**What averaging loses (my example, with 2-dimensional toy vectors):** free = (2, 0), prize = (0, 2), now = (1, 1).
- "free prize now" → mean = ((2+0+1)/3, (0+2+1)/3) = **(1, 1)**
- "now" alone → **(1, 1)**

Two different messages give the same vector, so the classifier cannot tell them apart. Averaging also ignores word order: "free prize" and "prize free" give the same mean. It also hides which word contributed what, and how long the message was. In my practical, "call now claim free prize" and "prize free claim now call" had identical mean vectors.

**A message with no known words:** All its words were removed by `min_count` or never appeared in training, so there is nothing to average. My approach is to return a vector of zeros with the same length (50), and to count how many messages need this. A zero vector looks like a plain, neutral message, so the classifier can only guess for it. Other options are to add an extra "no known words" feature, or to fall back to another representation such as TF-IDF or character n-grams.

### 6. Fit on training text and fair comparison

**Why both Word2Vec and TF-IDF are fitted on the training text only:** The test set stands for future messages that the system has never seen. If I fit Word2Vec on the test messages, the vectors would already contain what the test words mean in those messages. If I fit TF-IDF on them, the IDF values would use test messages to decide which words are rare. Even without labels, this lets test information leak into training and makes the scores look better than they would be on new data (data leakage). Fitting on training text only also copies real use: new messages contain unknown words, and the system must handle them.

**A fair design to measure only the effect of the representation:**
1. Use one stratified split (test_size=0.2, random_state=7) for everything.
2. Use the same tokenizer and cleaning rules for both representations.
3. Keep the classifier fixed: Logistic Regression with the same settings (`max_iter=1000`, `class_weight="balanced"`, `random_state=7`).
4. Change only the representation: mean CBOW vectors versus TF-IDF.
5. Compare with the same metrics on the same test messages (spam precision, recall, F1 and false alarms), not accuracy alone, because only 12.5% of the messages are spam.
6. If possible, repeat with several random seeds and report the spread, so a small difference is not mistaken for a real one.

In my practical, this design (models 2 and 3) showed that spam precision rose from 0.6941 to 0.8864 when I changed from mean CBOW vectors to TF-IDF, while recall stayed almost the same. Comparing Random Forest on one representation with Logistic Regression on another would not be a fair test, because the classifier and the representation would both change.

### 7. Case study

**Study:** Ababneh and Bani Younes (2026), "ML-based SMS messaging spam detection: Impacts of text feature extraction techniques", *Journal of Cybersecurity and Privacy*.

| Item | Summary |
|---|---|
| Dataset | Training on the UCI SMS Spam Collection (5,574 messages: 4,827 ham, 747 spam; Almeida et al., 2011). Testing on the same dataset (in-domain) and on a merged unseen set of 15,393 messages (10,848 ham, 4,545 spam) from three other collections (out-of-domain). |
| Embedding method | Pre-trained GloVe vectors (Wikipedia 2014 + Gigaword 5, about 6 billion tokens; Pennington et al., 2014) in 50, 100, 200 and 300 dimensions, with word vectors combined into message features. The study also tested Sentence-BERT and other transformer embeddings and an LSTM. |
| Baseline | TF-IDF with 500, 1,000, 2,500 and 5,000 features. Classifiers: SVM, Random Forest, KNN, Decision Tree, Logistic Regression. |
| Main results | In-domain: TF-IDF (5,000 features, SVM) reached 98% accuracy, 98% precision, 88% recall, 92% F1. GloVe (300 dimensions, KNN) reached 95% accuracy, 81% precision, 87% recall, 84% F1. Out-of-domain: TF-IDF (500–1,000 features, SVM) reached 78% accuracy, 81% precision, 36% recall, 50% F1. GloVe (300 dimensions, KNN) reached 75% accuracy, 58% precision, 49% recall, 53% F1. |
| Conclusion of the authors | GloVe was weaker than TF-IDF in-domain but gave better recall and F1 on unseen data. The best results came from retrieval-oriented transformer embeddings. |

**One limitation of the comparison:** The "best" TF-IDF model and the "best" GloVe model used different classifiers (SVM for TF-IDF, KNN for GloVe) and different feature settings. So the difference in the results mixes the effect of the representation with the effect of the classifier. The out-of-domain F1 gap is also small (50% against 53%), it comes from one run with no repeated trials or confidence interval, and the unseen data also changes the labels (for example, scam messages) and the language style, so the drop cannot be blamed on the representation alone. A fixed-classifier comparison, like the one in Task 6 of my practical, would give a cleaner answer.

## Part B – Practical

### Task 1: Explore and split

The cleaned dataset has 5,140 messages: 4,498 ham and 642 spam. The split is stratified (test_size=0.2, random_state=7).

| Set | Messages | Spam share |
|---|---|---|
| Training | 4,112 | 12.50% |
| Test | 1,028 | 12.45% |
| Whole dataset | 5,140 | 12.49% |

**What stratification preserves:** Stratification keeps the ham/spam ratio the same in the training set and the test set as in the full dataset. The three spam shares above are almost equal. Without it, a random split could give the test set too few spam messages, and the scores would not be reliable.

### Task 2: Tokenize

Before: `K:)all the best:)congrats...`
After: `['k', 'all', 'the', 'best', 'congrats']`

**What my rules do:** I change all text to lowercase, so "K" becomes "k" and "FREE" and "free" count as one word. NLTK's `word_tokenize()` splits punctuation away from the words (for example, it separates `:)` from "all"), and my filter then removes the tokens that are only punctuation, such as `:)` and `...`. This makes the vocabulary smaller and cleaner. The cost is that signals like "!!!" or smileys are lost.

### Task 4: Cosine calculation

Pair: (free, prize), CBOW model.

| Step | Value |
|---|---|
| Dot product | 39.1318 |
| Length of "free" | 6.6868 |
| Length of "prize" | 6.9890 |
| dot / (length × length) | 0.8373 |
| Model's `similarity()` result | 0.8373 |

The two results match (`np.isclose` is True), so the formula is correct: cosine similarity = (a · b) / (|a| × |b|).

**One association I found:** The nearest neighbors of "free" in CBOW were mins, reply, 87021, nokia and tone (similarity 0.93–0.94). In skip-gram they were unlimited, 100, camcorder, bluetooth and 200 (0.71–0.73). These are words from spam offers such as "reply to 87021" or "free camcorder", so the model learned that "free" is used in the same kind of messages as these words. The pair (free, prize) was 0.8373 in CBOW but only 0.3397 in skip-gram, so the two models can disagree a lot about the same pair.

### Task 7: Evaluate and compare

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | False alarms |
|---|---|---|---|---|---|
| 1. CBOW mean + Random Forest | 0.9737 | 0.9244 | 0.8594 | 0.8907 | 9 |
| 2. CBOW mean + Logistic Regression | 0.9397 | 0.6941 | 0.9219 | 0.7919 | 52 |
| 3. TF-IDF + Logistic Regression | 0.9747 | 0.8864 | 0.9141 | 0.9000 | 15 |

**Confusion matrix – Model 2 (CBOW mean + Logistic Regression)**

| | Predicted ham | Predicted spam |
|---|---|---|
| **Actual ham** | 848 | 52 |
| **Actual spam** | 10 | 118 |

**Confusion matrix – Model 3 (TF-IDF + Logistic Regression)**

| | Predicted ham | Predicted spam |
|---|---|---|
| **Actual ham** | 885 | 15 |
| **Actual spam** | 11 | 117 |

**What changed when the representation changed (Logistic Regression fixed):** When I moved from mean CBOW vectors to TF-IDF, spam recall stayed almost the same (0.9219 to 0.9141, one more missed spam), but spam precision rose from 0.6941 to 0.8864. False alarms fell from 52 to 15, which is 37 fewer real messages sent to the spam folder. Accuracy rose from 0.9397 to 0.9747 and F1 from 0.7919 to 0.9000. TF-IDF keeps the exact words and two-word phrases, so spam keywords stay clear. Mean vectors squeeze each message into 50 numbers, which blurs many ordinary messages toward the spam side.

### Task 8: Mistakes of Model 1

Model 1 missed 18 spam messages and made 9 false alarms.

**Pattern in missed spam:** The missed messages mostly sound like friendly or flirty personal texts ("Hi babe its Chloe, how r u?") or short offers, and many hide the spam signal in the last part, such as a price per message (150p/Msg, 18p/txt) or "send STOP". They avoid the strongest spam words like "win" or "prize", so their average vector looks closer to normal chat.

**Pattern in false alarms:** Most of the false alarms are very short or unusual messages: `:)`, `hanks lotsly!`, `\ER`, and "The new deus ex game comin early next yr". These have few or no known words, and some may have become a zero vector. The model seems to guess spam when it has almost no information.

### Task 9: Effect of averaging

Message A was "call now claim free prize" and message B was "prize free claim now call". They use the same known words in a different order. The mean vectors were identical, and `np.allclose()` returned True.

**What this shows:** The mean vector adds up the word vectors and divides by the number of words, so the order does not change the result. The classifier only knows which words are present, not their order. It cannot use grammar or word order to tell spam from ham.

### Task 10: New messages

| Message | My label | Model 1 prediction | P(spam) |
|---|---|---|---|
| WINNER! You have won a free prize. Call now to claim your cash reward. | spam | spam | 0.995 |
| Urgent! Text WIN to 80082 to get a free holiday. Reply now. | spam | spam | 0.995 |
| Hey, are you coming home for dinner tonight? | ham | ham | 0.030 |
| I will call you after the lecture, please send me the notes. | ham | ham | 0.070 |
| Congratulations on your new job! Let's celebrate this weekend. | ham | ham | 0.300 |

**Most surprising prediction:** The last message, "Congratulations on your new job!", was correctly ham, but its spam probability was 0.300, much higher than the other ham messages (0.03 and 0.07). I did not expect this because it is a normal friendly message. Words like "congratulations" and "your" often appear in prize spam, so the model gave them some spam weight.

### Choosing a model for a phone's spam filter

For a phone's spam filter I would choose Model 1 (CBOW mean + Random Forest), because a false alarm is the more costly mistake: a real message sent to the spam folder may never be seen, while one missed spam is only an annoyance. Model 1 had the fewest false alarms (9 out of 900 real messages) and the highest spam precision (0.9244). Model 2 is a poor choice because it made 52 false alarms, so about 1 in 17 real messages would go to spam. Model 3 had the best accuracy and F1 (0.9747 and 0.9000) and caught more spam than Model 1 (11 missed against 18), but it made 15 false alarms. Model 1's false alarms were mostly tiny messages like ":)" and "hanks lotsly!", which are low risk. The cost is the 18 spam messages it missed, and some of those were premium-rate texts (for example, "150p/Msg") that can cost the user money if they reply. If the phone also shows a warning for uncertain messages, Model 3 would be a good alternative because it catches more spam with only a few more false alarms.

---

## References

Ababneh, A., & Bani Younes, M. (2026). ML-based SMS messaging spam detection: Impacts of text feature extraction techniques. *Journal of Cybersecurity and Privacy, 6*(4), 125. https://doi.org/10.3390/jcp6040125

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering*, 259–262.

Gensim. (2024). *models.word2vec – Word2Vec embeddings* [Documentation]. https://radimrehurek.com/gensim/models/word2vec.html

Jurafsky, D., & Martin, J. H. (2025). *Speech and language processing* (3rd ed. draft). https://web.stanford.edu/~jurafsky/slp3/

Levy, O., Goldberg, Y., & Dagan, I. (2015). Improving distributional similarity with lessons learned from word embeddings. *Transactions of the Association for Computational Linguistics, 3*, 211–225.

Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013a). Efficient estimation of word representations in vector space. *arXiv:1301.3781*. https://arxiv.org/abs/1301.3781

Mikolov, T., Sutskever, I., Chen, K., Corrado, G. S., & Dean, J. (2013b). Distributed representations of words and phrases and their compositionality. *Advances in Neural Information Processing Systems, 26*, 3111–3119.

Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 1532–1543.

Řehůřek, R., & Sojka, P. (2010). Software framework for topic modelling with large corpora. *Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks*, 45–50.

Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523.
