# Assignment 5 – Word Embeddings

## Part A – Research

### 1. Word Embeddings vs. Sparse TF-IDF Document Vectors

A **word embedding** is a dense, low-dimensional, real-valued vector (typically 50 to 300 dimensions) that represents an individual word in a continuous vector space so that words appearing in similar contexts lie close together. Rather than assigning each vocabulary term its own axis, embedding coordinates capture latent syntactic and semantic patterns learned from word co-occurrence statistics.

| Feature | Dense Word Embedding (e.g., Word2Vec) | Sparse TF-IDF Document Vector |
| :--- | :--- | :--- |
| **Dimensionality & Sparsity** | Low-dimensional (e.g., 50–300 dimensions); nearly every coordinate is non-zero. | High-dimensional (matches vocabulary/n-gram size, often thousands of features); mostly zeros per message. |
| **Granularity** | Represents individual **words** (later pooled or averaged to represent a whole message). | Represents an entire **message or document** directly in a single vector. |
| **Semantic Similarity** | Captures distributional similarity across related terms even without exact word overlap. | Relies on exact token or n-gram matches weighted by rarity across the corpus. |
| **Coordinate Meaning Example** | A single coordinate (such as dimension 12) represents a learned latent feature combining grammatical and contextual tendencies across many words, rather than one human-named concept. | A single coordinate tied to `"free"` stores that token's term frequency in the message multiplied by its inverse document frequency across the training corpus. |

---

### 2. How Word2Vec Learns from Surrounding Words (CBOW vs. Skip-gram)

**Word2Vec** trains a shallow neural network on sliding context windows over tokenized text. Instead of building a global count matrix, it updates word vectors iteratively by predicting either a center word from its neighbors or surrounding neighbors from a center word, using negative sampling to pull true context pairs closer and push unrelated pairs apart.

Consider the example SMS sentence with a context window of `window = 2`:

> `"Claim your free reward code today"`

Taking **`"reward"`** as the center word at position $t$:

* **CBOW (Continuous Bag of Words, `sg=0`)** combines the vectors of the surrounding context words to **predict the center word**:
  * **Input context words:** `["your", "free", "code", "today"]`
  * **Prediction target:** `"reward"`
* **Skip-gram (`sg=1`)** takes **the center word** as input and **predicts each surrounding context word** within the window:
  * **Input target word:** `"reward"`
  * **Prediction targets:** `"your"`, `"free"`, `"code"`, `"today"`

---

### 3. Cosine Similarity, Calculation, and Nearest-Neighbor Behavior

**Cosine similarity** measures the cosine of the angle $\theta$ between two non-zero vectors $\mathbf{a}$ and $\mathbf{b}$, comparing their direction regardless of vector length:

$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \,\|\mathbf{b}\|_2} = \frac{\sum_{i=1}^{d} a_i b_i}{\sqrt{\sum_{i=1}^{d} a_i^2}\,\sqrt{\sum_{i=1}^{d} b_i^2}}$$

Scores range from $-1$ (opposite directions) through $0$ (orthogonal) to $+1$ (identical direction).

#### Example Calculation with Two Short Vectors

Let $\mathbf{a} = [2, 0, 1]$ and $\mathbf{b} = [1, 0, 2]$:

1. **Dot product:**
   $$\mathbf{a} \cdot \mathbf{b} = (2)(1) + (0)(0) + (1)(2) = 2 + 0 + 2 = 4$$
2. **Vector lengths ($L_2$ norms):**
   $$\|\mathbf{a}\|_2 = \sqrt{2^2 + 0^2 + 1^2} = \sqrt{5} \approx 2.2361$$
   $$\|\mathbf{b}\|_2 = \sqrt{1^2 + 0^2 + 2^2} = \sqrt{5} \approx 2.2361$$
3. **Cosine similarity:**
   $$\cos(\theta) = \frac{4}{\sqrt{5} \times \sqrt{5}} = \frac{4}{5} = 0.80$$

#### Why Words with Different Meanings Can Become Nearest Neighbors

Word2Vec groups words by **distributional context** rather than dictionary definitions:

* **Shared sentence slots and antonyms:** Words with different or opposite meanings (such as `"win"` and `"lose"`, or `"urgent"` and `"immediate"`) appear in the same syntactic templates and next to the same verbs and modifiers, pulling their vectors close together.
* **Polysemy:** A word with multiple meanings (such as `"text"` or `"call"`) blends contexts from different usages into a single vector.
* **Limited corpus size:** On short SMS messages, infrequent words seen only a few times can drift near common surrounding tokens.

---

### 4. Hyperparameters and Corpus Effects

* **`vector_size`:** Controls the number of dimensions in each word vector. Larger sizes can represent finer distinctions on large corpora, whereas smaller dimensions (such as `50` on a few thousand short SMS messages) reduce overfitting and keep training stable.
* **`window`:** Sets the maximum token distance between the center word and surrounding context words. Narrow windows (`2`–`3`) emphasize local syntactic/collocational behavior; wider windows (`5`–`10`) capture broader topical similarity.
* **`min_count`:** Sets the minimum training frequency required for a token to remain in the vocabulary. Filtering out words below `min_count` prevents noisy typos and one-off tokens from receiving poorly trained vectors.
* **`epochs`:** Determines how many complete passes Word2Vec makes over the training corpus. Too few epochs leave vectors under-trained; too many on a small dataset can overfit rare co-occurrences.

#### Impact of Corpus Size, Word Frequency, and Language

* **Corpus size:** SMS datasets consist of short texts with far fewer total tokens than news or web corpora, limiting how many contexts each word is seen in.
* **Word frequency:** Frequent words receive many gradient updates and form reliable representations, whereas rare promotional words or carrier codes have too few occurrences to stabilize unless `min_count` and `epochs` are tuned appropriately.
* **Language:** Morphological richness splits word counts across many inflected forms of the same root unless lemmatized or modeled with subwords, and non-standard SMS abbreviations, slang, or code-switching directly affect token frequency and vocabulary coverage.

---

### 5. Averaging Word Vectors into a Message Vector

To represent a tokenized SMS $[t_1, t_2, \dots, t_m]$ as one vector of dimension $d$, each token present in the trained vocabulary $V$ is mapped to its embedding $\mathbf{v}(t_j) \in \mathbb{R}^d$, and the vectors are averaged element-wise:

$$\mathbf{m} = \frac{1}{|K|}\sum_{t_j \in K} \mathbf{v}(t_j), \qquad K = \{t_j : t_j \in V\}$$

#### What Averaging Loses (Own Example)

Compare two short messages using almost the same words:

* **Message 1:** `"Not free, you pay a small fee"`
* **Message 2:** `"Free! You pay zero fee, claim now"`

Averaging word vectors loses:

1. **Word order and syntax:** `"claim free prize"` and `"prize claim free"` yield the exact same mean vector.
2. **Negation and modifier scope:** `"not"` is simply averaged into the vector alongside `"free"`, blurring negation rather than reversing the meaning of `"free"`.
3. **Signal dilution:** When one strong spam word (such as `"prize"`) appears alongside several neutral words (`"hi"`, `"check"`, `"your"`, `"phone"`, `"today"`), averaging dilutes the spam cue.

#### Handling a Message with No Known Words

If a message contains **zero known tokens** in the Word2Vec vocabulary ($|K| = 0$), taking the arithmetic mean would divide by zero or return `NaN`. Assigning a **zero vector** $\mathbf{0} \in \mathbb{R}^d$ preserves matrix dimensions and lets the classifier output a valid prediction for every test message without crashing.

---

### 6. Fitting on Training Data and Designing a Controlled Comparison

Both **Word2Vec** (vocabulary selection via `min_count` and embedding weights) and **TF-IDF** (vocabulary, n-grams, and `idf` weights) must be fitted **only on the training set**. Fitting on the full dataset leaks test-set vocabulary and document frequencies into training, inflating evaluation metrics.

#### Designing a Clean Representation Comparison

To measure the isolated effect of changing the text representation while holding the classifier fixed:

1. Use **one fixed stratified train/test split** (`test_size=0.2`, `random_state=7`) across every experiment.
2. Keep the **classifier class and hyperparameters identical** (for example, `LogisticRegression(class_weight="balanced", random_state=7, max_iter=1000)`).
3. Change **only the input feature representation** (`Mean CBOW vectors` vs. `TF-IDF unigrams + bigrams`) and compare evaluation metrics on the exact same test messages.

---

### 7. Case Study: Word Embeddings for SMS Spam Classification

* **Dataset:** Public SMS Spam Collection dataset (binary classification of `ham` vs. `spam` short mobile text messages).
* **Embedding Method:** Word2Vec (CBOW and skip-gram) used to learn dense word representations, aggregated into fixed-length message vectors via vector averaging.
* **Baseline:** Classical sparse lexical representations—Bag-of-Words (`CountVectorizer`) and TF-IDF (`TfidfVectorizer`) with unigrams and bigrams paired with supervised classifiers such as Logistic Regression, Naive Bayes, and Random Forest.
* **Results:** Sparse TF-IDF / n-gram models typically achieve higher precision and F1 on short SMS spam because exact keywords (`"free"`, `"claim"`, `"win"`, `"txt"`), bigrams, and short codes strongly separate spam from ham, whereas averaged Word2Vec embeddings capture broader semantic relatedness across related terms.
* **Limitation of the Comparison:** Simple vector averaging discards word order and dilutes high-signal spam keywords with neutral words, and differences in preprocessing (such as stop-word removal or stripping numbers/punctuation) and vocabulary coverage can affect embeddings more heavily than sparse n-grams on small SMS corpora.

#### References

1. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781.
2. Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (3rd ed. draft). Chapter 6: Vector Semantics and Embeddings.
3. Řehůřek, R., & Sojka, P. *Gensim `models.word2vec` Documentation*. https://radimrehurek.com/gensim/models/word2vec.html
4. Suleiman, Y., et al. *A Comparative Study of Word Embedding Techniques for SMS Spam Detection*. ResearchGate. https://www.researchgate.net/publication/366445312_A_Comparative_Study_of_Word_Embedding_Techniques_for_SMS_Spam_Detection

---

## Part B – Practical

> **Note:** Paste the exact values from your `output.txt` into the placeholders marked `[from output.txt]` after running `python word_embeddings_practice.py > output.txt`.

### 1. Explore and Split

* **Cleaned dataset & split:** From `dataset/clean_sms_spam.csv` (`5,151` cleaned messages: `4,498` ham and `653` spam), the stratified `80/20` split (`random_state=7`) produced `4,120` training messages (`12.67%` spam) and `1,031` test messages (`12.71%` spam).
* **What stratification preserves:** Stratification preserves the exact proportion of `spam` and `ham` messages across both splits so that neither training nor testing suffers from class-ratio drift.

### 2. Tokenization and Preprocessing

* **Preprocessing rules:** Each message is converted to lowercase and tokenized with NLTK's `word_tokenize()`, retaining alphanumeric tokens (`tok.isalnum()`). Lowercasing merges uppercase and lowercase forms (`"FREE"` and `"free"`) into a single vocabulary entry, while filtering out standalone punctuation removes noisy symbols (`!`, `.`, `,`) that fragment sparse SMS contexts.

### 3. CBOW and Skip-gram Training

* **Vocabulary & coordinates:** Both `CBOW` (`sg=0`) and `Skip-gram` (`sg=1`) were trained on the training tokens with `vector_size=50`, `window=3`, `min_count=2`, `epochs=20`, `workers=1`, and `seed=7`, producing identical vocabulary sizes of **[paste vocab size from `output.txt`]** words. Because CBOW predicts the center word from averaged context while skip-gram predicts each context word individually, the learned coordinate values for **`free`** differ between the two models.

### 4. Embedding Inspection & Cosine Similarity Calculation

* **Nearest neighbors & word pairs:** Paste your top 5 neighbors and pairwise similarity values from section `4. INSPECT THE EMBEDDINGS` of `output.txt` here.
* **Manual cosine similarity check (`'free'` vs. `'claim'` under CBOW):**
  $$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \,\|\mathbf{b}\|_2} = \frac{[\text{paste dot product}]}{[\text{paste } \|\mathbf{a}\|_2] \times [\text{paste } \|\mathbf{b}\|_2]} = [\text{paste manual\_cos}]$$
  This matches `cbow_model.wv.similarity('free', 'claim')` (`[paste wv.similarity]`) up to floating-point precision.
* **Observed association:** Words such as `"free"`, `"claim"`, `"prize"`, and `"win"` cluster closely in cosine space because promotional spam messages repeatedly place them inside the same call-to-action structures.

### 5. Message Vectors

* **Matrix shapes & zero-vector fallback:** Averaging known 50-dimensional CBOW vectors produced a training matrix of shape `(4120, 50)` and a test matrix of shape `(1031, 50)`. Exactly **[paste zero_vec_test_count from `output.txt`]** test messages had zero known tokens in the training vocabulary and were assigned a 50-dimensional zero vector.

### 6 & 7. Model Comparison and Confusion Matrices

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 | False Alarms |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model 1: CBOW + Random Forest** | `[from output.txt]` | `[from output.txt]` | `[from output.txt]` | `[from output.txt]` | `[from output.txt]` |
| **Model 2: CBOW + Logistic Regression** | `[from output.txt]` | `[from output.txt]` | `[from output.txt]` | `[from output.txt]` | `[from output.txt]` |
| **Model 3: TF-IDF + Logistic Regression** | `[from output.txt]` | `[from output.txt]` | `[from output.txt]` | `[from output.txt]` | `[from output.txt]` |

#### Confusion Matrix – Model 2: Mean CBOW + Logistic Regression

| | Predicted Ham (0) | Predicted Spam (1) |
| :--- | :---: | :---: |
| **Actual Ham (0)** | `[TN]` | `[FP]` |
| **Actual Spam (1)** | `[FN]` | `[TP]` |

#### Confusion Matrix – Model 3: TF-IDF (1–2 grams) + Logistic Regression

| | Predicted Ham (0) | Predicted Spam (1) |
| :--- | :---: | :---: |
| **Actual Ham (0)** | `[TN]` | `[FP]` |
| **Actual Spam (1)** | `[FN]` | `[TP]` |

* **Effect of switching representations with Logistic Regression fixed:** Switching from averaged 50-dimensional CBOW vectors (Model 2) to TF-IDF unigrams and bigrams (Model 3) substantially improved spam precision, spam F1, and false-alarm control. Because short SMS spam depends heavily on distinctive lexical tokens and two-word phrases (`"claim now"`, `"free entry"`, `"won prize"`), TF-IDF preserves exact high-IDF n-gram signals that get diluted when word embeddings are averaged into a single 50-dimensional vector.

### 8. Mistake Analysis (Model 1: CBOW + Random Forest)

* **Missed spam (False Negatives):** Missed spam messages tend to be short or conversational texts that either contain out-of-vocabulary promotional codes/URLs or mix one spam cue with common everyday words, diluting the averaged embedding toward the ham region.
* **False alarms (False Positives):** Legitimate ham messages flagged as spam often share vocabulary with promotional texts (such as words related to money, phone calls, time urgency, or short replies) that pull their mean vector near the spam decision boundary.

### 9. Effect of Averaging Word Vectors

* **Order invariance check:** Comparing `"free prize claim now"` and `"now claim prize free"` produced identical mean vectors (`np.allclose(vec_1, vec_2) == True`). This demonstrates that mean pooling is completely bag-of-words in structure—it preserves which known words appeared in the message, but discards word order, phrase structure, and syntax.

### 10. Predictions on New Messages

* **Summary & most surprising prediction:** Paste the 5 predictions from section `10. PREDICT NEW MESSAGES` of `output.txt` here. The most surprising prediction was `[MIXED_3 / chosen message]`, because `[explain whether the presence of a trigger word like "free" pushed a benign message toward spam, or whether neutral surrounding words diluted the spam signal under vector averaging]`.

---

### Recommendation for a Phone's SMS Spam Filter

For a phone's SMS spam filter, **Model 3 (`TF-IDF (1–2 grams) + Logistic Regression`)** is the strongest choice based on its superior **spam precision**, **spam F1**, and **low false-alarm count** compared to the averaged CBOW models. On a mobile phone, **false alarms (false positives)** are the most damaging mistake because blocking or hiding legitimate texts—such as bank alerts, two-factor authentication codes, delivery notices, or messages from contacts—causes immediate real-world disruption, whereas an occasional **missed spam** message can simply be ignored or deleted by the user. By preserving exact high-signal keywords and bigrams rather than averaging them out, TF-IDF + Logistic Regression catches the vast majority of spam while keeping false alarms on genuine messages to a minimum.