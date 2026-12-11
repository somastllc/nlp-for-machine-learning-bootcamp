## Part A – Research

### 1. Word embeddings vs. sparse TF-IDF document vectors

**Definition.** A word embedding maps each word in a vocabulary to a dense, real-valued vector of fixed, small dimension (typically 50–300). The vectors are learned so that words used in similar contexts get similar vectors. This rests on the *distributional hypothesis*: a word's meaning is reflected in the company it keeps (Harris, 1954; Firth, 1957).

**TF-IDF** describes a *document* with one coordinate per vocabulary word. A common form is

tfidf(t, d) = tf(t, d) × log(N / df(t))

where tf is the count of term t in document d, N is the number of documents, and df(t) is the number of documents containing t. Scikit-learn uses a smoothed variant of this formula.

| Property | Dense word embedding | Sparse TF-IDF document vector |
|---|---|---|
| Unit described | A single **word** (a document needs pooling, see §5) | A whole **document** |
| Dimension | Small, chosen by the user (e.g., 100) | Vocabulary size (tens of thousands) |
| Values | Mostly non-zero real numbers | Mostly zeros |
| How it is obtained | Learned from co-occurrence by a neural model | Computed by a fixed formula |
| Related words | Nearby vectors ("film" and "movie") | Unrelated coordinates unless the same word appears |
| Meaning of one coordinate | None on its own; meaning is spread over many dimensions | Direct and readable |
| Word order | Not kept in the vector, though context shapes it | Not kept |

**What one coordinate represents.**
- *TF-IDF:* if column 4,812 is "refund", its value in a message is the weight of "refund" there. It is high when the word appears often in that message but in few other messages. The coordinate can be read directly.
- *Embedding:* dimension 37 of the vector for "refund" might be 0.41, but this number has no meaning by itself. Information is *distributed*: meaning lives in the direction of the whole vector and in its relations to other vectors. The axes could be rotated without changing the geometry.

A consequence is that TF-IDF treats "refund" and "reimbursement" as completely unrelated, while a trained embedding can place them close together. Conversely, TF-IDF keeps rare but highly discriminative words, which an embedding may not have learned a good vector for.

### 2. How Word2Vec learns from surrounding words

Word2Vec (Mikolov et al., 2013a, 2013b) trains a shallow neural network on a **prediction task built from raw text**. The task is only a pretext: the learned weights are what we keep. Each word has an input vector (a row of the embedding matrix) and an output vector. Training nudges them so that words that occur together get a high dot product.

**Example sentence:** *"The hungry cat chased the small mouse."* With window = 2 and the center word "chased", the context is {hungry, cat, the, small}.

- **CBOW (continuous bag of words)**
  - Input: the context words {hungry, cat, the, small}, whose vectors are averaged.
  - Prediction target: **chased**.
  - It makes one training example per position, so it is fast, and averaging smooths noise, which suits frequent words.
- **Skip-gram**
  - Input: **chased**.
  - Prediction targets: each context word, giving four pairs: (chased → hungry), (chased → cat), (chased → the), (chased → small).
  - It makes more training pairs per position, so rare words receive more updates. It is slower but usually better for infrequent words.

Skip-gram maximizes the average log-probability Σ log p(w(t+j) | w(t)). A full softmax over the vocabulary is expensive, so practical implementations use **negative sampling** (contrast the true pair with a few random "noise" words) or hierarchical softmax. Very frequent words such as "the" are also subsampled, and Gensim randomly shrinks the window at each position, which gives nearer words more weight.

Levy and Goldberg (2014) showed that skip-gram with negative sampling implicitly factorizes a shifted pointwise mutual information (PMI) word–context matrix. This links neural embeddings to older count-based methods.

### 3. Cosine similarity

**Definition.** Cosine similarity is the cosine of the angle between two vectors:

cos(a, b) = (a · b) / (‖a‖ ‖b‖)

It ranges from −1 to 1, depends on direction and not on length, and is the standard way to compare embeddings.

**Calculation.** Let a = (3, 4), b = (4, 3), and c = (−4, 3).

- a · b = 3·4 + 4·3 = 24. ‖a‖ = ‖b‖ = 5. So cos(a, b) = 24 / 25 = **0.96** (almost the same direction).
- a · c = −12 + 12 = 0. So cos(a, c) = **0** (orthogonal, unrelated).

Rescaling a to (6, 8) leaves cos(a, b) unchanged, which is the point of ignoring magnitude.

**How words with different meanings become nearest neighbors:**
1. *Shared contexts, different meanings.* "Good" and "bad" both occur in "the food was ___". Skip-gram only sees context, so antonyms are often close ("hot/cold", "buy/sell").
2. *Polysemy.* One vector per word type averages all senses, so "bank" (river) and "bank" (money) share one vector and neighbors from both senses appear.
3. *Corpus and domain quirks.* In one corpus a word may mostly occur in one kind of text. In an SMS spam corpus, "nokia" may sit next to "free" because phones are common prizes.
4. *Sparse data.* Rare words have noisy vectors, so their neighbors can be arbitrary.
5. *Bias.* Embeddings absorb stereotypes in the training text (Bolukbasi et al., 2016).

"Nearest neighbor" therefore means "used in similar contexts", not "means the same".

### 4. Hyperparameters, corpus size, word frequency, and language

| Parameter (Gensim) | What it controls | Trade-offs |
|---|---|---|
| `vector_size` | Dimensionality of each vector (default 100) | Too large for a small corpus invites noise and overfitting. Too small cannot separate many distinctions. |
| `window` | Maximum distance between the center word and a context word (default 5) | Small windows capture syntactic or functional similarity ("walked/ran"). Large windows capture topical relatedness ("walked/dog") (Levy & Goldberg, 2014). |
| `min_count` | Words with total frequency below this value are **ignored** (default 5) | Removes unreliable rare words, but those words receive **no vector**. Gensim removes them *before* windowing, so remaining words become closer neighbors. |
| `epochs` | Number of passes over the corpus (default 5) | Small corpora benefit from more passes (e.g., 20–50). On large corpora the gains flatten. |

**Corpus size.** Embedding quality improves with data, and Mikolov et al. trained on billions of words. A corpus of a few thousand short messages (the SMS data in Part B has about 5,000) is tiny: most words occur only a handful of times, so their vectors stay close to the random initialization.

**Word frequency.** A word seen three times receives only a few gradient updates, while frequent words receive plenty. Rare words are often the most informative ones for classification, so a `min_count` cutoff can throw away useful signal.

**Language.**
- *Morphologically rich languages* (e.g., Swahili, Turkish, Finnish) spread one lexeme over many surface forms, each rare. This multiplies the sparsity problem. Subword models such as fastText (Bojanowski et al., 2017) help.
- *Languages without spaces* (Chinese, Japanese) need a segmenter, and segmentation errors flow into the vectors.
- *Noisy, informal, or code-mixed text* (misspellings, text-speak, mixed languages) fragments the vocabulary.
- *Low-resource languages* simply have less text, and pretrained vectors may not exist.

### 5. Averaging word vectors into a message vector

**Method.** For a message with tokens w₁ … wₙ, of which n_known exist in the vocabulary:

v_msg = (1 / n_known) · Σ v(wᵢ), summed over known tokens only.

```python
import numpy as np

def msg_vec(tokens, kv, dim):
    vecs = [kv[w] for w in tokens if w in kv]
    if not vecs:
        return np.zeros(dim), 0       # fallback vector + coverage count
    return np.mean(vecs, axis=0), len(vecs)
```

**What averaging loses (my examples):**
1. *Word order.* "Dog bites man" and "man bites dog" have identical averages. (In Part B, "free prize claim now" and "now claim prize free" produced identical vectors.)
2. *Negation and composition.* "Not good" averages the vectors of "not" and "good", which can land near a mildly positive point instead of a negative one.
3. *Signal dilution.* Take toy 2-D vectors where "prize" = (1, 0) and each filler word = (0, 0.5). In a five-word message with one "prize" and four fillers, the average is (0.2, 0.4). The key word's signal is cut to 20 % of its strength, and in a longer message it nearly vanishes. This hurts when a single word decides the class.
4. *Length information.* The mean has no notion of how many words contributed.

Improvements include TF-IDF-weighted averaging, removing stop words, SIF weighting (Arora et al., 2017), and concatenating mean, max, and min pooling.

**A message with no known words.** The mean of an empty set is undefined (division by zero). Options:
- Return a **zero vector** and add a separate feature such as `n_known` (or a `has_known = 0` flag), so the classifier can learn what "no information" looks like. Note that cosine similarity with a zero vector is also undefined.
- Use a subword model (fastText) that builds vectors for unseen words from character n-grams.
- Fall back to the **training-set mean vector**, which pushes the classifier toward the class prior.
- Log how often this happens. If it is high, the vocabulary or tokenization is the real problem.

### 6. Fitting on training text, and a fair comparison design

**Why both Word2Vec and TF-IDF must be fitted on the training text only.**
- *TF-IDF* learns its vocabulary and its IDF weights from data. Fitting on the test set leaks test statistics into the features, and test-only words would receive vocabulary slots and IDF values that a deployed system would never have had.
- *Word2Vec* is unsupervised, but it still learns from text. If it is trained on train + test, test sentences shape the vectors and the evaluation becomes optimistic (transductive leakage). Words that are missing at training time must be treated as unknown, exactly as in deployment.
- In cross-validation, **refit inside each fold**. In scikit-learn this means putting the vectorizer inside a `Pipeline` and passing the pipeline to `cross_val_score`.

**A design that isolates the effect of the representation:**
1. *Same split.* Use one fixed train/validation/test partition (or identical stratified folds) for all arms.
2. *Same classifier.* Fix the model family (e.g., logistic regression) and give each arm the same tuning budget, selected on validation data only. Different tuning effort per arm would confound the result.
3. *Change only the features.* Arm A: TF-IDF. Arm B: averaged Word2Vec. Optional arms: TF-IDF-weighted Word2Vec average, and concatenation of A and B.
4. *Same preprocessing.* Use one tokenizer and one lowercasing rule for all arms, and scale dense features if the classifier needs it.
5. *Control randomness.* Word2Vec is non-deterministic, so train with several seeds and report the mean ± standard deviation.
6. *Suitable metrics.* For imbalanced classes use precision, recall, and F1 for the minority class, not accuracy alone. Add confidence intervals, a paired bootstrap, or McNemar's test (Dietterich, 1998; Demšar, 2006).
7. *Test set used once,* for the final run.

A separate experiment can compare Word2Vec trained on the training text with a *pretrained* embedding. That tests the embedding source, so it should not be mixed into the TF-IDF comparison.

### 7. Case Studies: Word Embeddings for Text Classification

#### Case Study 1: Lilleberg, Zhu, and Zhang (2015)

Lilleberg, Zhu, and Zhang (2015) investigated whether combining Word2Vec embeddings with TF-IDF could improve text classification.

- **Dataset:** They used approximately 18,000 documents from the 20 Newsgroups dataset, which contains text from 20 different topics.
- **Embedding method:** They trained a 100-dimensional Skip-Gram Word2Vec model. They also created document representations by combining word vectors, including TF-IDF-weighted word vectors.
- **Classifier:** They used a Support Vector Machine (SVM).
- **Baseline:** Traditional TF-IDF document representation.
- **Results:** In one two-category experiment, TF-IDF without stop words achieved approximately 88.11% accuracy. Combining TF-IDF-weighted Word2Vec with TF-IDF achieved approximately 89.73% accuracy.

The researchers found that combining Word2Vec and TF-IDF could improve classification because Word2Vec provides semantic information that traditional TF-IDF may not capture. However, the combined approach did not outperform TF-IDF in every experiment.

**Limitation:** The results depended on the selected categories and experimental setup. Therefore, the findings cannot automatically be generalized to every text classification task, especially short and informal SMS messages.

#### Case Study 2: Truşcă (2019)

Truşcă (2019) compared TF-IDF, Word2Vec, and Doc2Vec representations using Support Vector Machine classifiers on the Reuters-21578 dataset.

The study found that Word2Vec performed better with a nonlinear SVM in the experiments, while TF-IDF performed better when the data were suitable for linear classification. Doc2Vec produced the lowest classification performance among the compared representations.

**Limitation:** The results depended on the dataset and SVM kernel. This shows that there is no single text representation that performs best for every classification problem.

**Connection to this assignment:** These studies show why Word2Vec is useful for representing semantic relationships between words, but they also demonstrate that embeddings do not always outperform TF-IDF. In my SMS spam experiment, TF-IDF with Logistic Regression achieved the best overall F1-score (0.9027) and the fewest false alarms (13). This is consistent with the idea that the best representation depends on the dataset and classification task.

---

## References

1. Lilleberg, J., Zhu, Y., & Zhang, Y. (2015). Support vector machines and Word2vec for text classification with semantic features. *2015 IEEE 14th International Conference on Cognitive Informatics & Cognitive Computing (ICCI*CC)*, 136–140. https://doi.org/10.1109/ICCI-CC.2015.7259377

2. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1301.3781

3. Truşcă, M. M. (2019). Efficiency of SVM classifier with Word2Vec and Doc2Vec models. *Proceedings of the International Conference on Applied Statistics, 1*(1), 496–503. https://doi.org/10.2478/icas-2019-0043

4. Řehůřek, R., & Sojka, P. (2010). Software framework for topic modelling with large corpora. In *Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks* (pp. 45–50). https://radimrehurek.com/gensim/



---

## Part B – Practical

All numbers below come from the script output (SMS spam/ham messages, 50-dimensional Word2Vec vectors). I only interpret what the output shows. Where the output does not say something (for example, which model produced a printed example), I say so.

### 1. Explore and split

| Item | Value |
|---|---|
| Cleaned messages | 5,137 (4,495 ham, 642 spam) |
| Training messages | 4,109 (12.51 % spam) |
| Test messages | 1,028 (12.45 % spam) |

**Interpretation.** The data are imbalanced: about 1 message in 8 is spam. The split is stratified, since the training and test spam shares (12.51 % vs 12.45 %) almost match. Because of the imbalance, accuracy alone is misleading: a model that predicts "ham" for every message would score about 87.5 % (900 / 1,028) on the test set while catching no spam. So I judge the models mainly by spam precision, spam recall, spam F1, and false alarms.

### 2. Tokenize

```
Before: A famous quote : when you develop the ability to listen to 'anything' ... 'MARRIED'
After:  ['a', 'famous', 'quote', 'when', 'you', 'develop', ... 'self', 'confidence', ... 'married']
```

**Interpretation.** Tokenization lowercases the text and removes punctuation (quotes, colons, commas, the row of dots), leaving a list of plain words. This makes "FREE", "Free", and "free" one vocabulary item, which helps with a small corpus. The cost is that useful spam signals such as ALL-CAPS and symbols like "£" or "!" are lost.

### 3. Train CBOW and skip-gram

| Model | Vocabulary size | First five coordinates of "free" |
|---|---|---|
| CBOW | 3,147 | 1.221, −0.077, 0.571, −1.169, 0.738 |
| Skip-gram | 3,147 | 1.017, −0.057, 0.438, −0.307, 0.452 |

**Interpretation.** Both models see the same 3,147 words, so the vocabulary is identical and only the training task differs. The coordinates of "free" differ between the models. This is expected because each training run creates its own coordinate system, so single coordinates have no stand-alone meaning and cannot be compared across models. Only distances and angles *within* one model are meaningful.

### 4. Inspect the embeddings

**Nearest neighbors of "free":**

| Rank | CBOW | Cosine | Skip-gram | Cosine |
|---|---|---|---|---|
| 1 | tone | 0.913 | camcorder | 0.758 |
| 2 | nokia | 0.911 | unlimited | 0.752 |
| 3 | inclusive | 0.911 | double | 0.750 |
| 4 | entry | 0.905 | welcome | 0.742 |
| 5 | reply | 0.905 | etc | 0.740 |

**Other similarities:**

| Word pair | CBOW | Skip-gram |
|---|---|---|
| free – win | 0.842 | 0.411 |
| good – great | 0.881 | 0.608 |

**Manual cosine calculation (CBOW, "free" and "win"):**

cos(a, b) = (a · b) / (‖a‖ ‖b‖)

- Dot product a · b = 23.308847
- Length ‖a‖ ("free") = 6.3822427
- Length ‖b‖ ("win") = 4.3375206
- ‖a‖ × ‖b‖ = 6.3822427 × 4.3375206 ≈ 27.6831
- cos(a, b) = 23.308847 / 27.6831 ≈ **0.8420**

The model's own value is 0.841988 and the check printed `Results match: True`, so my calculation agrees with the library.

**Interpretation.**
- *Neighbors are about shared contexts, not synonyms.* "Tone", "nokia", "entry", "unlimited", and "camcorder" are not synonyms of "free". They sit nearby because in this corpus they occur in the same promotional sentences ("free entry", "free tone", "free nokia", "free camcorder"). This is exactly how words with different meanings become nearest neighbors: the model only sees surrounding words.
- *Raw similarity values differ between models.* CBOW gives higher cosines than skip-gram everywhere (free–win 0.842 vs 0.411). That does not mean CBOW is "more right". The two spaces have different scales, so cosines should be compared within one model.
- *Both models agree that "good" and "great" are related* (0.881 and 0.608), which matches intuition.
- *Caution.* This is one training run on a small corpus with no repeated seeds, so rare-word neighbors may change if the model is retrained.

### 5. Build message vectors

| Matrix | Shape |
|---|---|
| Training | (4,109, 50) |
| Test | (1,028, 50) |
| Test messages with zero vectors | 2 |

**Interpretation.** Each message becomes one 50-dimensional vector (the average of its word vectors), so the matrices have one row per message and 50 columns. Two test messages (about 0.2 %) contain no known word, so the average is undefined and the pipeline gives them a zero vector. That is a tiny share, so it barely affects the scores, but the classifier cannot tell these messages apart from each other.

### 6. Train three models

1. CBOW mean vector + Random Forest
2. CBOW mean vector + Logistic Regression
3. TF-IDF + Logistic Regression

Model 2 vs 3 keeps the classifier fixed (Logistic Regression) and changes only the representation. Model 1 vs 2 keeps the representation fixed and changes only the classifier.

### 7. Evaluate and compare

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | False alarms |
|---|---|---|---|---|---|
| CBOW + Random Forest | 0.9737 | 0.8797 | 0.9141 | 0.8966 | 16 |
| CBOW + Logistic Regression | 0.9533 | 0.7439 | 0.9531 | 0.8356 | 42 |
| TF-IDF + Logistic Regression | **0.9757** | **0.8992** | 0.9062 | **0.9027** | **13** |

*Note:* "False alarms" are ham messages wrongly predicted as spam. The test set has 900 ham and 128 spam messages.

**Model 2 – CBOW + Logistic Regression** (rows = actual, columns = predicted):

| | Predicted ham | Predicted spam |
|---|---|---|
| Actual ham | 858 | 42 |
| Actual spam | 6 | 122 |

**Model 3 – TF-IDF + Logistic Regression:**

| | Predicted ham | Predicted spam |
|---|---|---|
| Actual ham | 887 | 13 |
| Actual spam | 12 | 116 |

*(For completeness, the Random Forest matrix implied by its scores is: 884 true ham, 16 false alarms, 11 missed spam, 117 caught spam.)*

**Interpretation.**
- *Representation effect (same classifier, Model 2 vs 3).* TF-IDF beats the averaged CBOW vectors on accuracy (0.9757 vs 0.9533), precision (0.8992 vs 0.7439), and F1 (0.9027 vs 0.8356). CBOW has higher spam recall (0.9531 vs 0.9062): it misses 6 spam messages instead of 12, but at the price of 42 false alarms instead of 13.
- *Classifier effect (same representation, Model 1 vs 2).* Switching from Logistic Regression to Random Forest on the same CBOW vectors cuts false alarms from 42 to 16 and raises F1 from 0.8356 to 0.8966. So the choice of classifier mattered about as much as the choice of representation.
- *TF-IDF is not clearly better than embeddings.* CBOW + Random Forest is within 2 messages of TF-IDF on accuracy (0.9737 vs 0.9757) and 0.006 on F1. With only 128 spam messages in the test set and one split, a difference of a few messages is within normal noise. I would need repeated splits or cross-validation to call a winner.
- *Why TF-IDF does well here.* SMS spam is full of discriminative keywords ("free", "txt", "claim", prices, short codes). TF-IDF keeps each of these as its own feature. Averaging 50-dimensional vectors blends them with ordinary words and, on a small corpus, with noisy vectors.

### 8. Analyze mistakes

The output prints these examples without saying which model produced them, so I treat them as typical errors rather than model-specific ones.

**Missed spam (examples):** adult-chat and premium-rate messages such as "Hi babe its Chloe... Text stop to stop 150p/text", "Send CHAT to 86688 now... Only 150p/Msg", and "...All replies cost £1.50. 2 cancel send STOP".

**False alarms (examples):** "HCL chennai requires FRESHERS... Call Ms.Suman... via Indyarocks.com", "Send me the new number", "Nokia phone is lovly..", "Message:some text missing... sent via fullonsms.com", "Update your face book status frequently :)".

**Interpretation.**
- *Missed spam* does not use the obvious words "free", "win", or "prize". These messages rely on flirtation, per-message prices (150p), short codes (86688), and "STOP" instructions, and many contain rare words or text-speak ("L8ER", "SED"), which are poorly represented in a small corpus. One message also shows an encoding error ("å£250"), which turns "£250" into noise.
- *False alarms* look like spam on the surface: a job advert with phone numbers and a website, a request about "the number", a website name ("fullonsms.com"), and an instruction-like "Update your...". The "Nokia phone" message is interesting because "nokia" was the second-nearest CBOW neighbor of "free". In this corpus the word appears mostly in "free Nokia" offers, so the model has learned the corpus's association, not the word's meaning. This links directly to the neighbor results in task 4.

### 9. Inspect the effect of averaging

| Message | Result |
|---|---|
| "free prize claim now" | one 50-dimensional vector |
| "now claim prize free" | **identical vector** (`Vectors are equal: True`) |

**Interpretation.** The two messages contain the same four words in a different order, and averaging gives the same vector. The tiny differences in the printed digits (for example −0.8709974 vs −0.87099737) are floating-point rounding from summing in a different order, not real differences. So the averaged representation discards word order. For spam this loss is usually small because spam is largely recognizable from which words appear. It becomes a real problem for phrases that depend on order or negation ("not free", "free to talk later").

### 10. Predict new messages

| Message | Prediction | Plausible? |
|---|---|---|
| Congratulations you have won a free prize call now | spam | Yes |
| URGENT claim your cash reward today | spam | Yes |
| Hello are we still meeting tomorrow | ham | Yes |
| Please send me the class notes | ham | Yes |
| Your account has been selected for a special offer | ham | **No, this looks like phishing-style spam** |

**Interpretation.** Four out of five predictions look right, but this is only five hand-written messages, so it is an illustration, not evidence. The wrong answer is a missed spam message. Its words ("account", "selected", "special", "offer") are not the typical words of the SMS spam in the training data (prizes, "txt", premium numbers), so the model has little reason to flag it. The output does not say which model made the predictions.

### Choosing a model for a phone's spam filter

I would choose **TF-IDF + Logistic Regression**, because for a phone filter the most damaging mistake is a **false alarm**, a real message hidden or deleted, such as "Send me the new number", a job-interview call, or a bank code, and TF-IDF made the fewest of them (13 of 900 ham messages, 1.4 %) while also having the best precision (0.8992), F1 (0.9027), and accuracy (0.9757). A missed spam message is usually only an annoyance, whereas a lost legitimate message can cost the user something real. CBOW + Logistic Regression looks attractive because it missed only 6 spam messages instead of 12 (recall 0.9531), but this gain costs 29 extra false alarms (42 vs 13), roughly one legitimate message in 21 wrongly flagged, which is a bad exchange of about 5 extra false alarms for each spam message saved; that is why its precision falls to 0.7439. CBOW + Random Forest (16 false alarms, F1 0.8966) is a close runner-up and its differences from TF-IDF are only a few messages, so I would not claim TF-IDF is definitively better without repeated splits or cross-validation. The missed examples in task 8 also show where TF-IDF still fails: chat-line and premium-rate spam that quotes prices like "150p/text" and short codes, which can cost the user money if they reply. I would therefore put flagged messages in a junk folder instead of deleting them, add simple rules for short codes and per-message prices, and tune the decision threshold toward higher precision. The TF-IDF model is also small, fast, and easy to inspect on a device.
