# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Word Embeddings vs. Sparse TF-IDF Vectors

A **word embedding** is a dense, low-dimensional vector representation of a word in a continuous vector space where words appearing in similar contexts tend to lie close together. Unlike one-hot encoding or sparse term-document representations, a word embedding distributes semantic and syntactic information across all coordinates of the vector.

| Feature | Dense Word Embedding (e.g., Word2Vec) | Sparse TF-IDF Document Vector |
|---|---|---|
| **Dimensionality** | Low and fixed (e.g., 50 to 300 dimensions), independent of corpus size | High and grows with vocabulary size and n-grams (often tens of thousands) |
| **Sparsity / Density** | Dense: nearly all coordinates are nonzero floating-point values | Sparse: almost all entries are zero for any single document |
| **Semantic Similarity** | Captures similarity across distinct words (`good` and `great` can have high cosine similarity) | Orthogonal dimensions for distinct terms (`good` and `great` have zero overlap unless co-occurring) |
| **Unit Represented** | Typically a word or subword token | Typically a document or message over vocabulary terms/n-grams |

**Coordinate examples:**
- In a **dense Word2Vec vector** (e.g., `vector_size=50`), a single coordinate such as index `0` is a learned continuous weight (`float`) that has no single standalone human label like "politeness" or "spam"; meaning emerges from the pattern across all 50 coordinates jointly.
- In a **sparse TF-IDF vector**, each coordinate corresponds to a specific term or n-gram in the fitted vocabulary (for example, the column for `"free"` or `"claim prize"`), and its value represents that term's importance in the message via term frequency multiplied by inverse document frequency.

---

### 2. How Word2Vec Learns from Context (CBOW vs. Skip-gram)

Word2Vec learns word representations through a **self-supervised** prediction task over text corpora without requiring manual class labels. Under the **distributional hypothesis**, words that occur in similar local contexts share similar meanings. A sliding **context window** of radius $w$ selects neighboring words around a focal position as training pairs.

Consider the example sentence:

> *"Claim your free prize now"*

With a context window of size $w = 2$ around the center word `"free"`:

- **Continuous Bag-of-Words (CBOW)** predicts a **target word** from its surrounding **context words** (averaging context embeddings to predict the center word):
  - **Input (context):** `["claim", "your", "prize", "now"]`
  - **Prediction target:** `"free"`
- **Skip-gram** reverses the direction and predicts each **surrounding context word** given a **center target word**:
  - **Input (center word):** `"free"`
  - **Prediction targets (context pairs):** `("free" -> "claim")`, `("free" -> "your")`, `("free" -> "prize")`, `("free" -> "now")`

---

### 3. Cosine Similarity and Nearest Neighbors

**Cosine similarity** measures the cosine of the angle $\theta$ between two nonzero vectors $\mathbf{a}$ and $\mathbf{b}$, capturing directional alignment independent of vector magnitude:

$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \,\|\mathbf{b}\|_2}$$

Values range from $-1$ (opposite directions), through $0$ (orthogonal / unrelated in that space), to $+1$ (same direction).

**Worked calculation:** Let $\mathbf{a} = [2, 1, 0]$ and $\mathbf{b} = [4, 2, 0]$.
- Dot product: $\mathbf{a} \cdot \mathbf{b} = (2)(4) + (1)(2) + (0)(0) = 10$.
- Euclidean norms: $\|\mathbf{a}\|_2 = \sqrt{2^2 + 1^2 + 0^2} = \sqrt{5}$ and $\|\mathbf{b}\|_2 = \sqrt{4^2 + 2^2 + 0^2} = \sqrt{20}$.
- Cosine similarity:

$$\cos(\theta) = \frac{10}{\sqrt{5}\sqrt{20}} = \frac{10}{\sqrt{100}} = \frac{10}{10} = 1.0$$

**Why words with different meanings can become nearest neighbors:** Because Word2Vec learns from **co-occurrence context**, words that frequently appear in similar surrounding words get similar vectors even if their meanings differ. For example:
1. **Antonyms** (such as `"good"` and `"bad"` or `"hot"` and `"cold"`) often appear in identical syntactic slots (e.g., *"the weather is ___"*), placing them close together.
2. **Polysemous or domain-specific words** in a narrow dataset (such as SMS spam) may share promotional contexts (e.g., `"free"`, `"win"`, `"claim"`, `"txt"`) and cluster tightly despite distinct dictionary definitions.

---

### 4. Hyperparameters and Corpus Effects on Word Vectors

- **`vector_size`**: Sets the dimensionality (number of features/coordinates) of each word vector. Larger values can encode richer nuances on large corpora but risk overfitting or noisy estimates on small datasets.
- **`window`**: Sets the maximum distance between the current word and predicted/context words within a sentence. Smaller windows capture narrower syntactic/local roles; larger windows capture broader topical/semantic associations.
- **`min_count`**: Sets the minimum frequency threshold for a token in the training corpus to receive an embedding vector. Words occurring fewer than `min_count` times are ignored (treated as out-of-vocabulary).
- **`epochs`**: Sets the number of full passes over the training corpus during optimization. Too few epochs can leave embeddings under-trained; excessive epochs on small corpora can overfit frequent patterns.

**Effects of corpus size, word frequency, and language:**
- **Corpus size:** Small corpora (like a few thousand short SMS messages) provide limited context diversity, making embeddings domain-specific and sensitive to random initialization.
- **Word frequency:** High-frequency words have many training examples and stable vectors, whereas rare words have sparse context updates or fall below `min_count`.
- **Language:** Morphology (rich inflection, compounding, or agglutination), word order, script/tokenization rules, and punctuation conventions influence vocabulary size and how cleanly context windows group related forms.

---

### 5. Averaging Word Vectors into a Message Vector

To represent a variable-length SMS message as a fixed-length feature vector, we look up the embedding vector for every token in the message that exists in the trained vocabulary (`word_vectors`) and compute the element-wise mean across those vectors (producing a vector of length `vector_size`).

**What averaging loses:** Averaging is a **bag-of-embeddings** operation—it discards **word order** and dilutes **salient words** in longer messages. For example, compare:
- Message 1: *"You are not getting a free prize"*
- Message 2: *"You are getting a free prize, not fake"*

Both messages contain many of the same words, and averaging treats every token equally, blurring negation (`"not"`) and order-dependent meaning.

**Handling messages with no known words:** If a message contains **zero tokens** present in the fitted vocabulary (for instance, all tokens are out-of-vocabulary or filtered out), there are no vectors to average. The standard fallback is to return an **all-zero vector** of shape `(vector_size,)`, which allows downstream classifiers to run without crashing while providing no positive word-vector signal.

---

### 6. Training-Only Fitting and Controlled Representation Comparison

Both **Word2Vec** and **TF-IDF** must be fitted **exclusively on the training split** to prevent **data leakage**. If test messages were included when fitting Word2Vec vocabulary/co-occurrences or TF-IDF document frequencies (IDF weights) and vocabulary, information from the evaluation set would leak into feature construction and produce overly optimistic metrics.

**Designing a controlled comparison of text representation:** To isolate the effect of changing the text representation while holding the classifier fixed:
1. Use the **exact same stratified train/test split** and `random_state` across experiments.
2. Keep the **classifier algorithm and hyperparameters identical** (for example, `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=7)`).
3. Swap **only** the input representation pipeline (`Mean CBOW vectors` vs. `TF-IDF (1,2)-grams` fitted on `train_text`), evaluate both on the identical `test_text` and `test_labels`, and compare precision, recall, F1, and false alarms.

---

### 7. Case Study: Word Embeddings for Text Classification

- **Dataset:** SMS Spam Collection (publicly available SMS dataset of legitimate `ham` and unsolicited `spam` messages, commonly studied in spam filtering benchmarks such as Almeida et al.).
- **Embedding method:** Pretrained/learned dense word embeddings (such as Word2Vec) aggregated per message (e.g., averaging word vectors) paired with a classifier.
- **Baseline:** Bag-of-words / TF-IDF feature representations paired with standard classifiers (such as Multinomial Naive Bayes or Logistic Regression).
- **Results:** TF-IDF/n-gram linear models often achieve strong precision and low false alarms on SMS spam because exact spam cue words and phrases (`"free"`, `"claim"`, `"prize"`, short codes/numbers) map directly to discriminative features, whereas simple averaged Word2Vec embeddings can lose exact keyword specificity and order cues, affecting recall/precision trade-offs depending on the classifier.
- **Limitation of the comparison:** Comparing a *simple mean* of low-dimensional Word2Vec vectors (trained on a relatively small SMS corpus) against *high-dimensional unigram + bigram TF-IDF* confounds representation type with feature dimensionality and information loss from mean-pooling; a small-corpus embedding may under-represent rare spam tokens compared to explicit n-gram counts.

---

### References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781.
2. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed Representations of Words and Phrases and their Compositionality*. Advances in Neural Information Processing Systems (NeurIPS).
3. Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (3rd ed. draft). Chapters on Vector Semantics and Embeddings.
4. Manning, C. D., Raghavan, P., & Schütze, H. *Introduction to Information Retrieval*. Cambridge University Press.

---

## Part B – Practical Report

### Task 1: Explore and Split
- **Results (`output.txt`):** `[From your output.txt]`
- **What stratification preserves:** Stratification (`stratify=df["label"]`) preserves the original proportion (class ratio) of `spam` and `ham` messages across both the training set (`80%`) and test set (`20%`), preventing uneven class distribution in either split.

### Task 2: Tokenize
- **Before and after preprocessing (`output.txt`):** `[From your output.txt]`
- **Effect on punctuation and case:** Lowercasing (`str.lower()`) normalizes uppercase and lowercase letters so words like `"FREE"` and `"free"` are treated identically. `word_tokenize()` separates punctuation marks as standalone tokens, and filtering with `re.match(r"\w", token)` removes standalone punctuation/symbol tokens while keeping tokens that start with a word character.

### Task 3: Train CBOW and Skip-gram
- **Vocabulary sizes and first 5 coordinates (`output.txt`):** `[From your output.txt]`

### Task 4: Inspect the Embeddings
- **Nearest neighbors and cosine similarities (`output.txt`):** `[From your output.txt]`
- **Manual cosine similarity calculation:**
  - Vectors used (`[From your output.txt]`): $\mathbf{a}$ and $\mathbf{b}$
  - Dot product $\mathbf{a} \cdot \mathbf{b}$: `[From your output.txt]`
  - Norms $\|\mathbf{a}\|_2$ and $\|\mathbf{b}\|_2$: `[From your output.txt]`
  - Manual value vs. `wv.similarity(...)`: `[From your output.txt]`
- **Interpretation of one association:** `[From your output.txt — explain one neighbor/similarity pair and why it appears in the SMS corpus]`

### Task 5: Build Message Vectors
- **Matrix shapes and zero-vector test count (`output.txt`):** `[From your output.txt]`

### Task 6: Train Three Models
- **Summary (`output.txt`):** `[From your output.txt]`

### Task 7: Evaluate and Compare
- **Comparison table (`output.txt`):**
  `[Paste the Task 7 comparison table from output.txt]`
- **Confusion matrices for Model 2 and Model 3 (`output.txt`):**
  `[Paste Model 2 and Model 3 confusion matrices from output.txt]`
- **Effect of changing representation while keeping Logistic Regression fixed:** `[From your output.txt — compare precision, recall, F1, accuracy, and false alarms between Mean CBOW + Logistic Regression and TF-IDF + Logistic Regression]`

### Task 8: Analyze Mistakes (Model 1)
- **Missed spam and false alarms (`output.txt`):** `[From your output.txt]`
- **Error patterns / observations:** `[From your output.txt — describe patterns in missed spam and false alarms, or note what the small error count suggests]`

### Task 9: Inspect the Effect of Averaging
- **Messages, mean vectors, and `np.allclose()` result (`output.txt`):** `[From your output.txt]`
- **What this shows:** Because averaging sums known word vectors and divides by the count without positional encoding, permuting token order yields the same (or nearly identical) mean vector, meaning the classifier sees bag-of-word-vectors content rather than syntactic word order.

### Task 10: Predict New Messages (Model 1)
- **Predictions (`output.txt`):** `[From your output.txt]`
- **Most surprising prediction and why:** `[From your output.txt — identify the most surprising prediction and explain how vocabulary coverage, averaging, or balanced class weights contributed]`

### Phone Spam Filter Recommendation

`[Write one clear paragraph choosing Model 1, Model 2, or Model 3 for a phone spam filter, citing your scores and concrete examples to justify why false alarms (blocking legitimate texts) vs. missed spam matters most for a phone user.]`