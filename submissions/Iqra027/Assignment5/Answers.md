## Part A – Research

### 1. Word Embeddings vs. Sparse TF-IDF Vectors
A **word embedding** is a dense, low-dimensional vector representation of a word in which coordinates are continuous real numbers learned from text co-occurrence patterns so that words appearing in similar contexts lie close together in vector space.

| Feature | Dense Word Embedding (e.g., Word2Vec) | Sparse TF-IDF Document Vector |
|---|---|---|
| Dimensionality | Fixed, compact (e.g., 50 to 300 dimensions) regardless of vocabulary size | Equals the vocabulary size (often thousands to tens of thousands of columns) |
| Sparsity | Dense: almost every coordinate is nonzero | Sparse: nearly all entries in a single message row are `0` |
| Semantic sharing | Captures similarity across synonyms/contexts via vector geometry | Treats distinct terms as orthogonal columns unless shared in text |

- **Coordinate in a Word2Vec vector (50D):** One of the 50 learned latent coordinates (for example, coordinate index 0 of `"free"`), which participates jointly with all other coordinates to encode contextual meaning rather than standing alone as a single human label.
- **Coordinate in a TF-IDF vector:** The TF-IDF weight for a specific term or n-gram column (for example, the column for `"prize"`), measuring how important that exact term is to the current message relative to the corpus.

### 2. How Word2Vec Learns from Surrounding Words (CBOW vs. Skip-gram)
Word2Vec trains a shallow neural network in a self-supervised manner using text tokens as their own supervision signal. A sliding **context window** defines nearby tokens around a focus position.

Example sentence: `"claim your free prize now"` (with window size = 2 around `"free"`):
- **CBOW (`sg=0`):** Takes the surrounding context words `["claim", "your", "prize", "now"]` as **input** and predicts the center target word `"free"`.
- **Skip-gram (`sg=1`):** Takes the center word `"free"` as **input** and predicts each surrounding context word (`"claim"`, `"your"`, `"prize"`, `"now"`) as a **prediction target**.

### 3. Cosine Similarity and Nearest Neighbors
**Cosine similarity** measures the cosine of the angle $\theta$ between two nonzero vectors $\mathbf{a}$ and $\mathbf{b}$:

$$\text{cosine}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \, \|\mathbf{b}\|_2}$$

Values range from $-1$ (opposite directions) through $0$ (orthogonal / uncorrelated direction) to $+1$ (same direction).

**Worked example:** Let $\mathbf{a} = (2, 1)$ and $\mathbf{b} = (4, 2)$.
- Dot product: $\mathbf{a} \cdot \mathbf{b} = 2(4) + 1(2) = 10$
- Norms: $\|\mathbf{a}\|_2 = \sqrt{2^2 + 1^2} = \sqrt{5}$, $\|\mathbf{b}\|_2 = \sqrt{4^2 + 2^2} = \sqrt{20}$
- Cosine similarity: $\frac{10}{\sqrt{5}\sqrt{20}} = \frac{10}{\sqrt{100}} = \frac{10}{10} = 1.0$

**Why words with different meanings can become nearest neighbors:** Because Word2Vec learns from *distributional context*, antonyms or contrasting words that appear in nearly identical slots (for example, `"good"` and `"bad"`, or `"buy"` and `"sell"`) can receive similar surrounding words and end up close in vector space.

### 4. Hyperparameters and Corpus Effects
- **`vector_size`:** Sets the number of dimensions in each word vector; larger sizes can hold richer distinctions but need more data to estimate reliably without overfitting.
- **`window`:** Sets the maximum distance between the current word and predicted/context words; smaller windows capture more syntactic/local pairs, while wider windows capture broader topical similarity.
- **`min_count`:** Sets the minimum frequency required for a token to enter the vocabulary; rare words below `min_count` are ignored and have no learned vector.
- **`epochs`:** Sets how many passes the training loop makes over the tokenized corpus; too few epochs leaves vectors under-trained, while too many on a tiny corpus can overfit noisy co-occurrences.

**Corpus size, frequency, and language:** Small datasets yield small vocabularies and noisy neighbors for infrequent terms. High-frequency function words appear often across contexts, whereas rare domain or slang words may be dropped by `min_count` or have too few examples. Morphologically rich languages or informal SMS abbreviations/typos split lexical items across many surface forms, shrinking per-form counts unless normalized.

### 5. Averaging Word Vectors into a Message Vector
To form one fixed-length message vector, look up the embedding vector for every token in the message that exists in the trained vocabulary and compute the element-wise mean across those vectors.

- **What averaging loses:** Averaging is order-invariant ($\frac{1}{n}\sum \mathbf{v}_i$ is the same regardless of token order), so `"bank loan free"` and `"free loan bank"`—or negated vs. non-negated phrases—produce the same average vector, and rare high-signal spam tokens can be diluted when averaged with several neutral words.
- **Handling a message with no known words:** Return a zero vector of length `vector_size` (e.g., `np.zeros(50, dtype=np.float32)`) so downstream classifiers still receive a valid numerical feature row.

### 6. Training Split Discipline and Controlled Representation Comparison
Both Word2Vec and TF-IDF must be fitted **only on the training split** so test-set vocabulary and statistics do not leak into training features or evaluation. To isolate the effect of changing the text representation while keeping the classifier fixed, hold the train/test split, preprocessing/labels, and classifier hyperparameters (such as `LogisticRegression(..., class_weight="balanced", random_state=7)`) constant, and swap only the feature matrix (averaged Word2Vec vectors vs. TF-IDF features).

### 7. Case Study: Word Embeddings vs. TF-IDF in Text Classification
- **Study / Project:** *News Classification: TF-IDF defeats Word2Vec* (Chaitanya Lakhchaura, BBC News Classification across five categories: Tech, Business, Sports, Politics, and Entertainment).
- **Dataset & Representation:** Multi-class news articles (~200-word typical length range), comparing Word2Vec embeddings against `TfidfVectorizer` features with classifiers including Logistic Regression, Naive Bayes, KNN, and Random Forest.
- **Results & Limitation:** On this news classification setup, TF-IDF paired with Logistic Regression/Naive Bayes reached roughly **97%** accuracy, substantially outperforming the Word2Vec approach (~**70%** best score). A key limitation of such comparisons is how embeddings are aggregated and trained: document-level averaging or corpus size/hyperparameter choices can penalize embeddings relative to exact term/n-gram weights, so lower Word2Vec performance reflects the specific representation/aggregation setup rather than a universal law across all tasks or neural architectures.

### References
1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781.
2. Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (Vector Semantics and Embeddings).
3. Lakhchaura, C. *News Classification: TF-IDF defeats Word2Vec* (Medium).

---

## Part B – Practical Report

*(Run `python word_embeddings_practice.py > output.txt` and record the exact printed values from `output.txt` in the tables and short answers below.)*

### Task 1 – Explore and Split
- **Printed summary:** Cleaned rows = `364` (`310` `ham`, `54` `spam`); train = `291` (`43` spam, `14.78%`); test = `73` (`11` spam, `15.07%`).
- **What stratification preserves:** Stratification keeps the `ham`/`spam` class ratio closely aligned across both the training and test sets rather than allowing random sampling variance to skew spam counts in one split.

### Task 2 – Tokenize
- **Sample message before/after:** *(Copy from `output.txt` under `=== 2) TOKENIZE ===`.)*
- **Effect on punctuation and case:** Lowercasing collapses uppercase and lowercase variants into a single token form, `word_tokenize()` splits attached punctuation from words, and filtering to tokens starting with a word character (`^\w`) removes standalone punctuation tokens.

### Task 3 – Train CBOW and Skip-gram
- **Vocabulary sizes & sample coordinates:** *(Copy CBOW vocab size, skip-gram vocab size, and first 5 coordinates from `=== 3) TRAIN CBOW AND SKIP-GRAM ===`.)*

### Task 4 – Inspect the Embeddings
- **Nearest neighbors & cosine similarities:** *(Copy top-5 neighbors and pair similarities from `=== 4) INSPECT THE EMBEDDINGS ===`.)*
- **Manual cosine calculation check:**
  $$\text{cosine}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2}$$
  *(Paste the exact `dot`, `||a||`, `||b||`, `manual_cos`, and `gensim_cos` values from `output.txt`.)*
- **Association interpretation:** *(Explain one neighbor or similarity result in light of how words co-occur in the training SMS messages.)*

### Task 5 – Build Message Vectors
- **Matrix shapes & zero-vector test count:** `X_train_emb` shape `(291, 50)`, `X_test_emb` shape `(73, 50)`, plus the exact zero-vector test count printed in `output.txt`.

### Task 6 – Train Three Models
- All three classifiers (`RandomForestClassifier(n_estimators=200, ...)` on mean CBOW, `LogisticRegression(max_iter=1000, ...)` on mean CBOW, and `LogisticRegression(max_iter=1000, ...)` on `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))`) were trained on the identical split with `class_weight="balanced"` and `random_state=7`.

### Task 7 – Evaluate and Compare
- **Comparison table:** *(Paste the table printed under `=== 7) EVALUATE AND COMPARE ===`.)*
- **Confusion matrices (Models 2 and 3):** *(Paste both `Actual: spam / ham` vs. `Pred: spam / ham` matrices from `output.txt`.)*
- **Effect of switching representations with Logistic Regression fixed:** *(Compare Model 2 vs. Model 3 on spam precision, recall, F1, and false alarms from your run.)*

### Task 8 – Analyze Mistakes (Model 1)
- **Missed spam and false alarms:** *(Paste up to 5 missed spam messages and up to 5 false alarms from `=== 8) ANALYZE MISTAKES (MODEL 1) ===`.)*
- **Error pattern:** *(Summarize what distinguishes missed spam or false alarms—such as subtle/unseen promotional phrasing, short messages, or overlapping everyday words.)*

### Task 9 – Inspect the Effect of Averaging
- **Order invariance check:** *(Paste the two mean vectors and `np.allclose(...)` result from `=== 9) INSPECT THE EFFECT OF AVERAGING ===`.)*
- **What this shows:** Because `np.allclose` is `True`, the mean vector is identical regardless of word order, meaning the downstream classifier sees average semantic direction rather than word sequence or phrase structure.

### Task 10 – Predict New Messages (Model 1)
- **Predictions:** *(Paste the 5 new messages and Model 1 predictions from `=== 10) PREDICT NEW MESSAGES (MODEL 1) ===`.)*
- **Most surprising prediction:** *(Identify the prediction that surprised you most and explain why based on vocabulary coverage, averaging, or spam cues.)*

### Phone Spam Filter Recommendation
Write one concise paragraph here selecting the best model for a phone's spam filter using your precision, recall, F1, and false-alarm numbers from `output.txt`, explaining why false alarms (blocking legitimate `ham` messages like personal texts or codes) vs. missed spam (letting junk slip through) matter most on a mobile device.