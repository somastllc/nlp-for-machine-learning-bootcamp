# Assignment 5 – Word Embeddings

**Student:** Abdrihman Hussein

## Part A – Research

### 1. Word Embeddings and Sparse TF-IDF Vectors

A **word embedding** is a learned mapping from a word to a fixed-length vector of real numbers, where the geometry of the vectors is intended to reflect how the words are used. The idea comes from the **distributional hypothesis**: words that occur in similar contexts tend to have similar meanings (Harris, 1954; Firth, 1957). Word2Vec, GloVe and fastText are all ways of learning such vectors from a corpus. The vector for `free`, for example, is not written by a human; it is estimated so that words appearing in similar contexts end up close together in the vector space (Mikolov et al., 2013a).

A **sparse TF-IDF document vector** is a different object. It has one coordinate per unigram or bigram feature, and most coordinates are zero because a document contains only a small fraction of the vocabulary. The value in a coordinate is the TF-IDF weight of that feature: term frequency multiplied by inverse document frequency, which rewards terms that are frequent in the document but rare across the corpus (Salton & Buckley, 1988; Manning et al., 2008). scikit-learn L2-normalises each row by default, so the stored value is the normalised weight. In this assignment, the TF-IDF matrix has **30,789 columns** but a short message such as `free prize` has only **two nonzero values**, because that bigram is absent from the fitted vocabulary; a two-word message with a known bigram, such as `claim free`, has three.

| Property | Dense word embedding | Sparse TF-IDF document vector |
|---|---|---|
| Unit | One vector per **word** | One vector per **document** |
| Length | Fixed, chosen by the user (50 here) | Equal to the vocabulary size (30,789 here) |
| Values | Almost all nonzero, learned | Mostly zero, computed from counts |
| Meaning of a coordinate | A learned latent dimension with no independent label | The weight of one specific unigram or bigram feature |
| Example coordinate | The third coordinate (index 2) of `free` is `1.777`; it has no independent label, and interpretation comes from the vector as a whole or from directions in the space | For the toy message `free prize`, the coordinate for `free` is `0.627`, its normalised TF-IDF weight in that message |
| Similarity | Cosine similarity between word vectors | Cosine similarity between document vectors (rows); individual term weights are directly inspectable |

The difference in interpretability is important. A TF-IDF coordinate can be read directly: it is the weight of a known unigram or bigram. A Word2Vec coordinate cannot: the third coordinate of `free` is not "spamminess" or "positivity", it is simply one component along an arbitrary learned axis. Meaning is distributed across the 50 coordinates, and it is read through distances and directions rather than through single numbers (Baroni et al., 2014).

### 2. How Word2Vec Learns from Surrounding Words

Word2Vec turns a corpus into a large set of **self-supervised prediction problems**. No human labels are needed: the text itself supplies both the input and the target. A **context window** of size $c$ defines which words count as neighbours of a target word. For each position in the text, the model takes either the context or the target as input and tries to predict the other side. Training adjusts the vectors so that the predictions improve. The vectors are a by-product of this prediction task, not the task itself.

Take my own sentence:

> **Please call me about the free prize tomorrow.**

With a window of 2, the target word `free` has the context `about`, `the`, `prize` and `tomorrow`.

| Method | Input | Prediction target |
|---|---|---|
| **CBOW** (`sg=0`) | `about`, `the`, `prize`, `tomorrow` (the bag of context words) | `free` |
| **Skip-gram** (`sg=1`) | `free` (the centre word) | each context word separately: `about`, `the`, `prize`, `tomorrow` |

CBOW averages or sums the context vectors and predicts one target. Skip-gram does the reverse: it uses the target vector to predict each neighbour, producing several training pairs per position (Mikolov et al., 2013a). A useful way to remember the difference is that CBOW is **many-to-one** and skip-gram is **one-to-many**.

The prediction is usually trained with a softmax over the vocabulary, which is expensive, so Word2Vec uses efficient alternatives: **hierarchical softmax** (a tree-structured approximation) or **negative sampling** (a cheaper binary objective) (Mikolov et al., 2013b; Goldberg & Levy, 2014). Negative sampling trains the model to distinguish real context words from randomly sampled "negative" words; Levy and Goldberg (2014) show that this objective can be analysed as implicit matrix factorization. The practical consequences are that CBOW is faster and tends to smooth over many contexts, while skip-gram gives each context word its own training signal, which often helps with rare words and smaller corpora. In my run both models used the same vocabulary, but their similarities differed substantially: `good`/`great` scored 0.926 under CBOW and 0.672 under skip-gram.

### 3. Cosine Similarity

**Cosine similarity** measures the cosine of the angle between two nonzero vectors (Manning et al., 2008). It ignores their lengths and compares only their directions:

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}
= \frac{\sum_i a_i b_i}{\sqrt{\sum_i a_i^2}\,\sqrt{\sum_i b_i^2}}
$$

A value of 1 means the vectors point in the same direction, 0 means they are perpendicular, and −1 means they point in opposite directions. Because the lengths cancel, a long document and a short document can still be similar if they use words in similar proportions; this is why cosine is preferred over Euclidean distance for text vectors.

**A short calculation.** Let $\mathbf{a} = (3, 1)$ and $\mathbf{b} = (2, 2)$.

- Dot product: $3 \times 2 + 1 \times 2 = 8$
- Lengths: $\lVert \mathbf{a} \rVert = \sqrt{9+1} = \sqrt{10} \approx 3.162$, $\lVert \mathbf{b} \rVert = \sqrt{4+4} = \sqrt{8} \approx 2.828$
- Cosine: $8 / (\sqrt{10}\sqrt{8}) = 8/\sqrt{80} = 8/8.9443 \approx 0.8944$

So the two vectors are fairly similar but not identical. In the practical work, the same formula applied to the 50-dimensional CBOW vectors of `good` and `great` gave 0.9257, and recalculating it from the dot product and the two vector lengths reproduced the model's value to four decimal places.

**How words with different meanings can become nearest neighbours.** Nearest neighbours are not a dictionary of synonyms; they are words used in similar **contexts**. `good` and `great` appear in similar slots ("a good/great film", "good/great morning"), so their vectors point in similar directions. But the same mechanism can put words with different or even opposite meanings close together. `good` and `bad` are both evaluative adjectives and appear in almost identical syntactic contexts, so a distributional model can place them near each other even though their sentiment is opposite. Similarly, in this SMS corpus the nearest neighbours of `free` under CBOW were `tone`, `mins`, `87021`, `nokia` and `86888` — not because those words mean the same thing, but because they all occur in promotional ringtone and competition messages. This is the central strength and weakness of distributional embeddings: they capture **usage**, not definitions.

### 4. `vector_size`, `window`, `min_count` and `epochs`

| Setting | What it controls | Effect of increasing it |
|---|---|---|
| `vector_size` | Number of coordinates in each word vector | More capacity to encode subtle distinctions, but more parameters to learn; with a small corpus the extra dimensions may capture noise. 50 is a common small-corpus choice. |
| `window` | Maximum distance on each side of the target that counts as context | A small window captures syntactic and collocational patterns ("good morning"); a large window captures broader topical association but mixes in unrelated words. |
| `min_count` | Minimum number of occurrences for a word to receive a vector | A higher value drops rare words and creates more out-of-vocabulary (OOV) tokens; the remaining vocabulary is dominated by words with enough contexts to estimate reliably. |
| `epochs` | Number of passes over the training text | More passes let the model fit the co-occurrence patterns better, but too many can overfit a small corpus and waste time; too few leave the vectors undertrained. |

In this assignment the settings were `vector_size=50`, `window=3`, `min_count=2` and `epochs=20`, with `workers=1` and `seed=7` so the runs are reproducible (Mikolov et al., 2013a; Levy et al., 2015). Both models learned vectors for **3,311 words** from the 4,112 training messages.

**Corpus size.** Word2Vec learns from co-occurrence evidence. A word that appears only a few times has too few contexts to place reliably, and a small corpus cannot distinguish a genuine association from a coincidence. A larger corpus gives every word more contexts and produces more stable vectors, but it also takes longer to train and may import associations from a different domain (news text, web text) that do not fit SMS.

**Word frequency.** Word frequencies follow a roughly Zipfian distribution: a small number of words account for most tokens, while a long tail appears once or twice. `min_count` cuts that tail by dropping words below the threshold; the remaining vocabulary is dominated by words with enough contexts to estimate reliably. Frequent words get the best vectors because they appear in many contexts, but the cost is that rare words are lost. For classification, a word that is rare but highly diagnostic (a specific prize code, for example) may disappear, which is a real cost.

**Language and domain.** Different languages have different morphology, tokenisation and spelling conventions. In an agglutinative language such as Turkish, one lemma can yield many inflected forms, so each form is rare and may fall below `min_count`; character n-grams (as in fastText) share information across those forms. In Chinese or Japanese, tokenisation is itself a modelling choice, so what counts as a "word" changes the vocabulary. English SMS text is informal: `u`, `ur`, `2moro`, `pls` and `txt` are common, and the same word can appear in several spellings. A tokenizer that splits punctuation and lowercases helps, but it cannot merge spelling variants unless they are normalised or subword information is used. The corpus also determines the associations: in this SMS corpus, `free` is near `tone` and `nokia` because of promotional messages, rather than near the cost-related words it might approach in a general corpus. Vectors learned on one domain should therefore not be assumed to transfer unchanged to another.

### 5. Averaging Word Vectors into a Message Vector

A message is a sequence of tokens, but most classifiers expect a fixed-length feature vector. The simplest way to get one is to average the vectors of the tokens the model knows:

$$
\mathbf{v}_{\text{message}} = \frac{1}{|\mathcal{K}|} \sum_{w \in \mathcal{K}} \mathbf{v}_w
$$

where $\mathcal{K}$ is the list of known token occurrences in the message (a repeated word contributes again) and $|\mathcal{K}|$ is their number. The result has the same length as a word vector (50 here), no matter how long the message is. Skipping unknown tokens keeps the vector on the scale of a mean over known words. If the denominator were the total token count instead, zero-filling would shrink the vector toward the origin; that matters for magnitude-sensitive classifiers such as random forests and logistic regression, but not for cosine similarity, which ignores length.

**What averaging loses.** My own example is the pair of sentences **"the dog bit the man"** and **"the man bit the dog"**. Both contain the same words, so both produce exactly the same average vector, even though the events are different. Averaging is a **bag-of-words** operation: it destroys order, syntax, negation and phrase structure. A related problem is dilution: in a long message, a single strong cue such as `claim` is averaged with many ordinary words, so its influence shrinks. For example, with toy two-dimensional vectors `dog = (2, 0)`, `bit = (0, 2)` and `man = (1, 1)`, both sentences average to $(1, 1)$. In the practical task, `free prize claim now` and `now claim prize free` produced identical 50-dimensional mean vectors (`np.allclose` returned `True`).

The embedding itself conflates **polysemy**: Word2Vec gives one vector for `free` whether it means "no cost" or "available," and averaging preserves that mixture. More sophisticated sentence encoders use a weighted combination rather than a plain mean (Arora et al., 2017), but they still must decide how to compose word meanings.

**A message with no known words.** If every token is OOV, the list $\mathcal{K}$ is empty and the mean is undefined. The standard fallback is an **all-zero vector**, which keeps the matrix shape consistent but carries no word information. A zero vector should not be trusted as evidence for either class. Better designs add an explicit `unknown_message` flag, fall back to character n-grams or a subword model (fastText), apply keyword or URL/number rules, or **abstain** and let the user decide. In the practical work, 5 of the 1,028 test messages needed a zero vector. One of them (`:)`) was predicted spam; because its vector is identical to every other zero-vector message, that prediction reflects the forest's learned prior rather than evidence from the message.

### 6. Fitting on Training Text Only, and a Fair Representation Comparison

**Why both representations must be fitted on the training text.** TF-IDF learns its vocabulary and its inverse document frequencies from the documents it sees; Word2Vec learns its vocabulary and its co-occurrence structure from the token sequences it sees. If either is fitted on the full dataset before the split, information from the test messages enters the features. The model can then benefit from test-time vocabulary, IDF statistics or co-occurrence patterns that it would not have when a genuinely new message arrives. This is a form of **data leakage** (Kaufman et al., 2012). It does not require the test labels: even unlabeled test text can leak. The result is an optimistic test score that may not be reproduced in deployment. The correct sequence is: split first, fit the representation on the training text, transform the training text, then transform the test text with the already-fitted representation. The same rule applies to any preprocessing step that estimates parameters, such as vocabulary building, normalisation statistics or feature selection.

**Designing a controlled comparison.** To measure the effect of changing the **text representation** while keeping the classifier fixed, hold everything else constant:

1. Use the **same train/test split** with the same random seed and stratification, so both representations see exactly the same messages.
2. Use the **same classifier class and hyperparameters**, including `class_weight`, `max_iter` and `random_state`. Do not tune one representation more than the other.
3. Use the **same preprocessing and tokenisation** where possible, and fit each representation on the **training text only**.
4. Evaluate with the **same metric definitions** (here, spam is always the positive class) and report the full confusion matrix, not only accuracy.
5. Make **no decisions from the test set**. Any tuning of the representation or classifier should happen inside the training data, for example with cross-validation. The test set is used once, at the end.
6. **Hold preprocessing and feature scaling constant, or treat them as part of the treatment.** In this assignment, TF-IDF uses `stop_words="english"`, `ngram_range=(1, 2)` and L2 row normalisation, while the CBOW mean keeps all tokens and does not normalise. A representation-only comparison would use the same tokenizer, no stop-word removal, unigrams only, and either normalise both representations or neither. Otherwise the result should be reported as "TF-IDF plus its preprocessing," not "TF-IDF alone."

If the representation changes the number of features, the classifier's regularisation may interact with it even when the hyperparameters look identical. A stronger design therefore repeats the comparison over several splits or uses nested cross-validation, and reports uncertainty (for example, confidence intervals or a McNemar test on the paired predictions), because a single split can make a small difference look larger than it is.

### 7. Case Study: Word Embeddings for Sentence Classification

**Paper:** Kim, Y. (2014). Convolutional neural networks for sentence classification. *Proceedings of EMNLP 2014*, 1746–1751. https://doi.org/10.3115/v1/D14-1181

**Dataset.** The paper evaluates on seven sentence-level benchmarks: MR (10,662 movie-review sentences, binary sentiment, 10-fold cross-validation), SST-1 (11,855 sentences, five fine-grained sentiment classes, standard split), SST-2 (9,613 sentences, binary, neutral class removed, standard split), Subj (10,000 sentences, subjectivity, 10-fold cross-validation), TREC (5,952 questions, six types, standard split), CR (3,775 customer reviews, binary, 10-fold cross-validation) and MPQA (10,606 sentences, binary opinion polarity, 10-fold cross-validation).

**Embedding method.** Each word is represented by a 300-dimensional word2vec vector pre-trained on roughly 100 billion words of Google News, then used in a convolutional neural network. The paper compares four variants: **CNN-rand** (embeddings initialised randomly and learned from scratch), **CNN-static** (pre-trained vectors kept fixed), **CNN-non-static** (pre-trained vectors fine-tuned during training) and **CNN-multichannel** (two copies of the vectors, one fixed and one fine-tuned).

**Baseline.** The internal baseline is CNN-rand, the paper's no-pre-training baseline, although it also trains its random embeddings (see the limitation below). The paper also compares against prior published results, including NBSVM, Multinomial Naive Bayes, RAE, RNTN, DCNN and Paragraph-Vec.

**Results.** Pre-trained embeddings clearly helped the same architecture. On MR, CNN-rand reached **76.1%** accuracy, CNN-static **81.0%** and CNN-non-static **81.5%**. On SST-1, the corresponding scores were **45.0%**, **45.5%** and **48.0%**; on SST-2 they were **82.7%**, **86.8%** and **87.2%**. Pre-training helped on every dataset. Fine-tuning did not always help: on CR, CNN-non-static (84.3%) was slightly below CNN-static (84.7%), although both were far above CNN-rand (79.8%). The best prior result on SST-1 (Paragraph-Vec, 48.7%; Kim, 2014, Table 2) was still above the best CNN result (48.0%).

**One limitation of the comparison.** The internal comparison bundles two changes: the source of the embeddings (random vs pre-trained) and whether the embedding layer is trained. CNN-rand learns its random vectors, whereas CNN-static freezes pre-trained vectors, so CNN-rand has many more trainable parameters; the gain over CNN-rand therefore cannot be attributed to pre-training alone. A cleaner control would freeze random embeddings as well, and compare random-fixed vs pre-trained-fixed and random-fine-tuned vs pre-trained-fine-tuned. The external comparison is also not apples-to-apples because prior systems used different splits, preprocessing and evaluation conventions, and the paper reports single runs without significance tests. The paper itself notes that it is unclear whether word2vec's advantage comes from the algorithm or the 100-billion-word Google News corpus (Kim, 2014, §4.3). A second limitation is that the hyperparameters were tuned once on SST-2 and reused, so the other datasets may be under-tuned.

## Part B – Practical

### Setup

The SMS Spam Collection (Almeida et al., 2011), cleaned by the course script, contains **5,140 messages** (4,498 ham, 642 spam, 12.49% spam). The practical script created one stratified split with `test_size=0.2`, `random_state=7`, reused it for every model, and fitted each representation and classifier on the training data only. The full output was generated with:

```text
python word_embeddings_practice.py > output.txt
```

All numbers below come from `output.txt`.

### Task 1 – Explore and split

```text
Cleaned messages: 5140
ham     4498
spam     642

Training messages: 4112 | spam: 514 | spam share: 12.5 %
Test messages:     1028 | spam: 128 | spam share: 12.45 %
Spam share in the full data: 12.49 %
```

The cleaned data contain 5,140 messages, of which 642 (12.49%) are spam. The split gives 4,112 training messages and 1,028 test messages. Stratification preserves the **class proportions**: both splits have a spam share close to the full-data share (12.50% and 12.45%, versus 12.49%), rather than leaving the spam share to chance. It does not guarantee identical counts, because whole messages cannot be divided; the small differences are rounding.

### Task 2 – Tokenize

```text
Before: Claim your FREE prize now! Text WIN to 80086, or call 09061701461.
Lowercase and split on spaces: ['claim', 'your', 'free', 'prize', 'now!', 'text', 'win', 'to', '80086,', 'or', 'call', '09061701461.']
After word_tokenize + filter:   ['claim', 'your', 'free', 'prize', 'now', 'text', 'win', 'to', '80086', 'or', 'call', '09061701461']
```

The tokenizer first lowercases the message, so `FREE`, `Free` and `free` become one token and the vocabulary is not split by capitalisation. `word_tokenize()` separates punctuation from words, turning `now!` into `now` and `!`, and `80086,` into `80086` and `,`. The filter then keeps only tokens whose first character is a letter, digit or underscore, so standalone punctuation marks such as `!`, `,` and `.` are dropped. Punctuation attached to a token can survive: for example, `7.` at the end of a sentence remains one token. The rule does not strip every punctuation character. Numbers and short codes (`80086`, `09061701461`) are kept because they can be genuine spam signals.

### Task 3 – Train CBOW and skip-gram

```text
CBOW (sg=0) vocabulary size:     3311
Skip-gram (sg=1) vocabulary size: 3311
Dimensions per word: 50
First five CBOW coordinates for 'free':     [ 1.984 -0.084  1.777  1.249 -0.628]
First five skip-gram coordinates for 'free': [ 0.677 -0.33   0.676 -0.035 -0.389]
```

Both models were trained with gensim's `Word2Vec` (Řehůřek & Sojka, 2010). Both learned 3,311 words. This is expected: the vocabulary is decided by token frequency and `min_count=2`, which are identical in both runs. What changes is the **coordinates**, because CBOW and skip-gram optimise different prediction problems. CBOW predicts a target from its averaged context, which tends to produce smoother, more topical vectors; skip-gram predicts each neighbour from the target, giving each word-context pair its own update. On this corpus the two objectives placed words differently: the `good`/`great` similarity was 0.926 under CBOW but 0.672 under skip-gram. A single pair does not show that one model is globally better; it shows that the two objectives organise the space differently.

### Task 4 – Inspect the embeddings

```text
Five nearest neighbors of 'free' in CBOW:     ['tone', 'mins', '87021', 'nokia', '86888']
Five nearest neighbors of 'free' in skip-gram: ['unlimited', 'etc', 'camcorder', '100', 'calls']

Cosine similarities under both models:
  'good' vs 'great': CBOW = 0.9257 | skip-gram = 0.6724
  'free' vs 'win': CBOW = 0.8432 | skip-gram = 0.4987

Manual cosine calculation for 'good' and 'great' (CBOW):
  dot product = 21.5355
  length(good) = 5.2260 | length(great) = 4.4516
  cosine = 21.5355 / (5.2260 x 4.4516) = 0.9257
  model similarity = 0.9257
  matches: True
```

For the hand calculation: $\mathbf{a} \cdot \mathbf{b} = 21.5355$, $\lVert\mathbf{a}\rVert = 5.2260$, $\lVert\mathbf{b}\rVert = 4.4516$, so

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{21.5355}{5.2260 \times 4.4516} = 0.9257,
$$

which matches `cbow_vectors.similarity("good", "great") = 0.9257` to four decimals (`np.isclose` returned `True`). The manual result confirms that gensim's `similarity()` is the cosine of the angle between the two vectors, not a different distance.

**One association.** The nearest neighbours of `free` are not synonyms. `tone`, `nokia`, `87021`, `86888` and `mins` all belong to the same SMS context: promotional ringtone adverts, short codes and price-per-minute instructions. The model learned that `free` appears in those messages, so it places `free` near the vocabulary of that advertising niche. Skip-gram's neighbours include promotional words (`unlimited`, `camcorder`, `calls`) as well as generic ones (`etc`, `100`); the neighbourhood is still advertising-oriented but less tied to ringtones. This is a good example of why nearest neighbours must be interpreted **in the corpus**: they reveal usage patterns, not dictionary meaning. It also explains why an SMS spam classifier can pick up `free` as a spam cue without any sentiment understanding.

### Task 5 – Build message vectors

```text
Training matrix shape: (4112, 50)
Test matrix shape:     (1028, 50)
Test messages that need a zero vector (no known tokens): 5
```

Each SMS became a 50-dimensional mean of its known CBOW vectors, so the training matrix is 4,112 × 50 and the test matrix is 1,028 × 50. Five test messages had no known tokens at all and received an all-zero vector. These are messages containing only punctuation, symbols, rare spellings or encodings; the model has no evidence for them, so their prediction is effectively a learned default rather than a text-based decision.

### Task 6 – Train three models

The three models used the same training and test messages:

1. **Mean CBOW + Random Forest** with 200 trees.
2. **Mean CBOW + Logistic Regression** with `max_iter=1000`.
3. **TF-IDF + Logistic Regression** with `max_iter=1000`, `stop_words="english"` and `ngram_range=(1, 2)`.

All three used `class_weight="balanced"` and `random_state=7`. The classifiers and the TF-IDF vectoriser come from scikit-learn (Pedregosa et al., 2011). The TF-IDF fit produced a vocabulary of **30,789** features (unigrams and bigrams after removing English stop words), against 50 for the embedding representations. The large difference in dimensionality is itself part of the comparison: the embedding compresses every message to 50 dense numbers, while TF-IDF keeps one sparse column per word or bigram.

### Task 7 – Evaluate and compare

| Model | Accuracy | Spam precision | Spam recall | Spam F1 | False alarms |
|---|---:|---:|---:|---:|---:|
| 1) Mean CBOW + Random Forest (200) | 0.974 | 0.898 | 0.891 | 0.894 | 13 |
| 2) Mean CBOW + Logistic Regression | 0.941 | 0.698 | 0.922 | 0.795 | 51 |
| 3) TF-IDF + Logistic Regression | 0.977 | 0.900 | 0.914 | 0.907 | 13 |

```text
Confusion matrix - 2) Mean CBOW + LogisticRegression
              Pred: spam  Pred: ham
Actual: spam         118         10
Actual: ham           51        849
TP = 118 | FP = 51 | FN = 10 | TN = 849

Confusion matrix - 3) TF-IDF + LogisticRegression
              Pred: spam  Pred: ham
Actual: spam         117         11
Actual: ham           13        887
TP = 117 | FP = 13 | FN = 11 | TN = 887
```

The test set contains 128 spam and 900 ham messages. Model 3 caught 117 spam (recall 0.914) and raised 13 false alarms, with the best accuracy (0.977) and best spam F1 (0.907). Model 1 caught 114 spam (recall 0.891) with 13 false alarms, a close second on precision (0.898). Model 2 caught slightly more spam (118, recall 0.922) but raised **51 false alarms**, so its precision fell to 0.698.

**What changed when the representation changed (model 2 → model 3).** Keeping Logistic Regression fixed, switching from mean CBOW vectors to TF-IDF (which also brings stop-word removal, bigrams and L2 normalisation) raised precision from 0.698 to 0.900, F1 from 0.795 to 0.907 and accuracy from 0.941 to 0.977, and cut false alarms from 51 to 13, while recall moved only slightly down (0.922 to 0.914). In other words, TF-IDF made the classifier much more **selective** without losing much spam coverage. The likely reason is that 50 averaged dimensions blur the specific words and bigrams that distinguish spam from ham; a single promotional word is diluted by the rest of the message. TF-IDF keeps a separate weight for each unigram and bigram, so cues such as `txt`, `claim`, `150p`, and the separate `free` and `prize` columns remain visible to the linear model. The dense representation is not useless — the Random Forest on the same 50 features matched TF-IDF's false-alarm count and reached 0.894 F1 — but the linear model cannot exploit it as well. Because the TF-IDF arm also changes preprocessing and scaling, this is a comparison of the full TF-IDF pipeline, not of the representation alone.

### Task 8 – Analyze mistakes (model 1)

```text
Missed spam: 14 | False alarms: 13

Up to five missed spam messages:
  1. I don't know u and u don't know me. Send CHAT to 86688 now and let's find each other! Only 150p/Msg rcvd. HG/Suite342/2Lands/Row/W1J6HL LDN. 18 years or over.
  2. You won't believe it but it's true. It's Incredible Txts! Reply G now to learn truly amazing things that will blow your mind. From O2FWD only 18p/txt
  3. thesmszone.com lets you send free anonymous and masked messages..im sending this message from there..do you see the potential for abuse???
  4. Hi babe its Chloe, how r u? I was smashed on saturday night, it was great! How was your weekend? U been missing me? SP visionsms.com Text stop to stop 150p/text
  5. http//tms. widelive.com/index. wml?id=820554ad0a1705572711&first=trueåÁC C RingtoneåÁ

Up to five false alarms:
  1. Have you heard from this week?
  2. This is ur face test ( 1 2 3 4 5 6 7 8 9 <#> ) select any number i will tell ur face astrology.... am waiting. quick reply...
  3. :)
  4. hanks lotsly!
  5. 1) Go to write msg 2) Put on Dictionary mode 3)Cover the screen with hand, 4)Press <#> . 5)Gently remove Ur hand.. Its interesting..:)
```

**Missed spam pattern.** The missed spam messages are mostly **long and conversational**. They contain many ordinary words (`know`, `me`, `now`, `weekend`, `great`) around the promotional payload, so the average vector is pulled toward the ham region. Several also rely on web addresses, unusual encodings (`åÁC`, `http//tms.`) or long legal suffixes (`HG/Suite342/...`), which are either OOV or split into tokens the model has not learned well. The spam signal is there, but it is a small fraction of the tokens, and averaging gives every token equal weight.

**False-alarm pattern.** The false alarms are mostly **very short or symbol-heavy** messages, often with numbers, instructions or `<#>` codes. `:)` and `hanks lotsly!` contain no known words at all, so they receive the zero vector; their labels are decided by the forest's default behaviour, not by evidence. The astrology and phone-instruction messages are different: they contain many known words, but also many numeric or command-like tokens that resemble SMS short codes. For those two, the false alarm is better explained by the code-heavy vocabulary pulling the average toward the spam region, not by missing vocabulary. The two groups therefore show two separate failure modes: no evidence at all, and misleading evidence.

### Task 9 – Effect of averaging

```text
Message A: free prize claim now | tokens: ['free', 'prize', 'claim', 'now']
Message B: now claim prize free | tokens: ['now', 'claim', 'prize', 'free']
np.allclose(A, B): True
```

The two messages contain the same four known words in a different order, and their mean vectors are identical (the full 50-dimensional vectors printed in `output.txt` match in every coordinate; `np.allclose` returned `True`). Averaging is commutative: addition does not care about order. This shows that the classifier only sees **which words are present and how often**, not their sequence, syntax or negation. It cannot distinguish "free prize claim now" from "now claim prize free", and it would also struggle with "not free" versus "free". To use order, the representation would need n-grams, a sequence model, or a different pooling method.

### Task 10 – Predict five new messages

| My label | Predicted | Spam probability | Message |
|---|---|---|---:|
| spam | spam | 1.000 | WIN a free £500 Tesco voucher! Text CLAIM to 80086 now. |
| spam | spam | 0.865 | Urgent: your mobile number won a prize. Call 09061701461 to claim. |
| ham | ham | 0.030 | Hi Mum, I'll be home by 7. Do you need anything from the shop? |
| ham | ham | 0.105 | Can we move our meeting to Thursday at 10? I have an appointment. |
| unsure | spam | 0.980 | Free football tickets for students tonight, bring your student ID. |

The prediction that surprised me most is the last one. I expected `Free football tickets for students tonight, bring your student ID` to be treated as ham, or at least as uncertain, because it is a legitimate student event. Instead the model gave it a **0.980 spam probability**. The message's clearest spam cue is `free`, which is common in promotional SMS; `tickets` and `tonight` are not strong spam words in this corpus, and the message contains few conversational words to balance the promotional cue. This is a clear example of a **false positive caused by lexical cues**: the model has learned that "free" usually means spam, not that free things can be legitimate. The averaged vector does not let us attribute the score to one word with certainty, but the result reinforces why precision and real false-alarm examples matter for a phone filter.

### Which model would I choose for a phone's spam filter?

I would choose **model 3, TF-IDF + Logistic Regression**, for a phone's spam filter. It has the best accuracy (0.977), the best spam F1 (0.907) and the best precision (0.900), and it raises only 13 false alarms while catching 117 of 128 spam messages. Model 1 is close (0.974 accuracy, 0.894 F1, 13 false alarms) and has the advantage of a compact 50-dimensional representation, but it misses three more spam messages and gives no better precision. Model 2 catches one more spam message but produces 51 false alarms, which would be unacceptable on a personal phone.

For this use, I think a **false alarm is worse than a missed spam**. A false alarm hides a legitimate message — a family message, a bank alert, an appointment — and the user may never see it. A missed spam stays visible in the inbox and can be deleted manually. Model 3 gives the best balance under that preference: it keeps false alarms at 13/900 ham (about 1.4%) while still catching over 91% of spam. If the user wanted even fewer false alarms, I would raise its decision threshold slightly (require a higher spam probability before flagging a message) or tune it on a validation set, accepting lower recall in exchange. I would also add a fallback for messages such as the student-tickets example so that legitimate uses of "free" are not automatically punished.

## References

1. Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. In *Proceedings of the 11th ACM Symposium on Document Engineering* (pp. 259–262). ACM. https://doi.org/10.1145/2034691.2034742
2. Arora, S., Liang, Y., & Ma, T. (2017). A simple but tough-to-beat baseline for sentence embeddings. In *Proceedings of the 5th International Conference on Learning Representations (ICLR)*.
3. Baroni, M., Dinu, G., & Kruszewski, G. (2014). Don't count, predict! A systematic comparison of context-counting vs. context-predicting semantic vectors. In *Proceedings of the 52nd Annual Meeting of the Association for Computational Linguistics* (pp. 238–247). https://doi.org/10.3115/v1/P14-1023
4. Firth, J. R. (1957). A synopsis of linguistic theory 1930–1955. In *Studies in Linguistic Analysis* (pp. 1–32). Blackwell.
5. Goldberg, Y., & Levy, O. (2014). word2vec Explained: Deriving Mikolov et al.'s negative-sampling word-embedding method. *arXiv preprint arXiv:1402.3722*.
6. Harris, Z. S. (1954). Distributional structure. *Word, 10*(2–3), 146–162. https://doi.org/10.1080/00437956.1954.11659520
7. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), 1–21. https://doi.org/10.1145/2382577.2382579
8. Kim, Y. (2014). Convolutional neural networks for sentence classification. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1746–1751). https://doi.org/10.3115/v1/D14-1181
9. Levy, O., & Goldberg, Y. (2014). Neural word embedding as implicit matrix factorization. In *Advances in Neural Information Processing Systems 27* (pp. 2177–2185).
10. Levy, O., Goldberg, Y., & Dagan, I. (2015). Improving distributional similarity with lessons learned from word embeddings. *Transactions of the Association for Computational Linguistics, 3*, 211–225. https://doi.org/10.1162/tacl_a_00134
11. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
12. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013a). Efficient estimation of word representations in vector space. *arXiv preprint arXiv:1301.3781*.
13. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013b). Distributed representations of words and phrases and their compositionality. In *Advances in Neural Information Processing Systems 26* (pp. 3111–3119).
14. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … VanderPlas, J. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
15. Řehůřek, R., & Sojka, P. (2010). Software framework for topic modelling with large corpora. In *Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks* (pp. 45–50).
16. Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523. https://doi.org/10.1016/0306-4573(88)90021-0
17. Le, Q. V., & Mikolov, T. (2014). Distributed representations of sentences and documents. In *Proceedings of the 31st International Conference on Machine Learning* (pp. 1188–1196).
