# Assignment-5: Word Embeddings 
---

# Part A: Conceptual

1.Word embeddings are a way of representing words as vectors in a multi-dimensional space, where the distance and direction between vectors reflect the similarity and relationships among the corresponding words.

* **Dense vs. Sparse:** Unlike a sparse TF-IDF document vector—which has thousands of dimensions equal to the vocabulary size and contains mostly zeros—a dense word embedding uses a compact, fixed number of dimensions (such as 50 or 300) filled with non-zero real numbers that capture semantic and syntactic relationships.
* **Coordinate examples:** In a dense word embedding, a coordinate captures a latent semantic or syntactic feature shared across words (such as promotional tone or grammatical role), whereas in a sparse TF-IDF vector, a coordinate corresponds to a specific word or n-gram (such as "free" or "claim") and stores its TF-IDF score for that document.

2.Word2Vec is a method for learning a short list of numbers for each word by training a small model to guess which words appear near each other. Words used in similar places end up with similar numbers, so a program can measure how close two words are in meaning. It comes in two versions, skip-gram and CBOW, and they differ in which word the model has to guess.

Using the sentence `{"You", "can", "scale", "grow", "your", "business"}` with a window of 1 around `"scale"`:
* **CBOW (`sg=0`):** Takes the surrounding context words `["can", "grow"]` as input and predicts the center target word `"scale"`.
* **Skip-gram (`sg=1`):** Takes the center target word `"scale"` as input and predicts the surrounding context words `["can", "grow"]`.

3.Cosine Similarity measures the similarity between two non-zero vectors by calculating the cosine of the angle between them.

Two short vectors calculation: Let $\mathbf{x} = [3, 2, 0, 5]$ and $\mathbf{y} = [1, 0, 0, 0]$:
* **Dot product:** $\mathbf{x} \cdot \mathbf{y} = (3 \times 1) + (2 \times 0) + (0 \times 0) + (5 \times 0) = 3$
* **Magnitudes:** $\|\mathbf{x}\|_2 = \sqrt{3^2 + 2^2 + 0^2 + 5^2} = \sqrt{38} \approx 6.1644$, and $\|\mathbf{y}\|_2 = \sqrt{1^2 + 0^2 + 0^2 + 0^2} = 1$
* **Cosine similarity:** $\cos(\theta) = \frac{3}{\sqrt{38} \times 1} \approx 0.4867$

* **Why words with different meanings become nearest neighbors:** Because Word2Vec learns from surrounding context rather than dictionary definitions, words with different or opposite meanings (such as antonyms like "cheap" and "expensive", or words with multiple senses) that appear in similar contexts can point in similar directions in vector space and show high cosine similarity.

4.* **`vector_size`:** Controls the number of dimensions in each word vector; higher values hold more nuance but require more data and compute, while smaller values are more compact and less prone to overfitting on small corpora.
* **`window`:** Controls how many surrounding words on each side of a target word form the context; smaller windows emphasize local grammar/syntax, whereas larger windows capture broader topical similarity.
* **`min_count`:** Sets the minimum frequency required for a word to enter the vocabulary, filtering out rare typos or noise that lack enough examples for stable vectors.
* **`epochs`:** Controls how many full passes the model makes over the training corpus to update weights.
* **Effect of corpus size, word frequency, and language:** Small corpora produce noisier vectors; rare words get few updates or get excluded by `min_count`; and morphologically rich languages, SMS abbreviations/slang, or code-switching split word occurrences across variants, reducing data per token.

5.* **How to average:** Tokenize the message, keep tokens present in the trained Word2Vec vocabulary, retrieve their word vectors, and compute the element-wise mean.
* **What averaging loses:** Averaging discards word order and syntactic/negation structure—for example, "not free today" and "free not today" share the same tokens and average to the same vector despite different meanings, and "not free" blends "not" and "free" without preserving negation scope.
* **Handling messages with no known words:** If a message has no tokens in the vocabulary, return a zero vector of length `vector_size` (e.g., `np.zeros(vector_size)`) so feature dimensions stay consistent for the classifier.

6.TF-IDF, or Term Frequency-Inverse Document Frequency, is a statistical measure used to evaluate the importance of a word in a document relative to a collection of documents, or corpus.

Word2Vec is a neural network-based technique that generates dense vector representations, or embeddings, of words. Developed by Google, Word2Vec represents words in a multi-dimensional space where words with similar meanings appear closer together.

* **Why fit both Word2Vec and TF-IDF on training text only:** Fitting vocabularies, IDF weights, or Word2Vec embeddings on test messages leaks evaluation information into feature construction, making test scores artificially optimistic.
* **How to compare representations with a fixed classifier:** Keep the exact same stratified train/test split and identical classifier hyperparameters and random seed (e.g., `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=7)`), changing only the input feature matrix (Mean CBOW vectors vs. TF-IDF features).

7.**Literature Review:** *A Comparative Study on Word Embeddings in Social NLP Tasks* — Fatma Elsafoury, Steven R. Wilson and Naeem Ramzan (School of Physics, Engineering, and Computing, the University of The West of Scotland, UK)
* **Dataset & setup:** Elsafoury, Wilson, and Ramzan (2021) evaluate word embeddings across social media NLP benchmark datasets (such as sentiment, emotion, hate speech, and irony/sarcasm), comparing static pre-trained embeddings (such as Word2Vec, GloVe, and fastText) and task/domain-adapted embeddings against standard text baselines.
* **Results:** Embeddings aligned with the target social domain and task generally improve performance over generic representations on noisy, informal social text.
* **Limitation:** Static embeddings assign one fixed vector per word type regardless of context (struggling with polysemy and sarcasm in short messages), and differences in preprocessing or corpus domain limit direct transfer to SMS spam.

### References
* Elsafoury, F., Wilson, S. R., & Ramzan, N. (2021). *A Comparative Study on Word Embeddings in Social NLP Tasks*.
* Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (Vector Semantics and Embeddings).
* Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. arXiv:1301.3781.

---

# Part B: Practical

## 1. Explore and Split
* **Dataset summary:** The cleaned dataset contains **5,151** messages with columns `['label', 'text']`, `0` missing values, and `0` duplicate messages. Class counts are **4,498** `ham` and **653** `spam`, giving a **12.68%** spam share.
* **Train / test split:** Using a stratified 80/20 split (`random_state=7`), the training set contains **4,120** messages (**3,598** `ham`, **522** `spam`, **12.67%** spam share) and the test set contains **1,031** messages (**900** `ham`, **131** `spam`, **12.71%** spam share).

## 2. Tokenize
* **Preprocessing & tokenization rules:** Text is converted to lowercase (`lower()`), tokenized using `nltk.word_tokenize()`, and filtered to retain only alphabetic tokens (`token.isalpha()`).
* **Effect on case and punctuation:** Lowercasing merges uppercase and lowercase forms of the same word (e.g., `"FREE"` and `"free"`), while `token.isalpha()` strips punctuation, digits, and emoticons (such as `:)`, `:-)`, `.`, `,`, `!`) so non-word symbols are excluded from the vocabulary.
* **Sample message (before vs. after):**
  * **Before:** `I surely dont forgot to come:)i will always be in touch in with you:-)`
  * **After (tokens):** `['i', 'surely', 'dont', 'forgot', 'to', 'come', 'i', 'will', 'always', 'be', 'in', 'touch', 'in', 'with', 'you']`

## 3. Train CBOW and Skip-gram
* **Training setup:** Both `CBOW` (`sg=0`) and `Skip-gram` (`sg=1`) models were trained strictly on the training tokens (`tr_tokens`) with `vector_size=50`, `window=3`, `min_count=2`, `epochs=20`, `workers=1`, and `seed=7`.
* **Vocabulary sizes:**
  * **CBOW vocabulary size:** `2960`
  * **Skip-gram vocabulary size:** `2960`
* **First five vector coordinates (`'free'`):**
  * **CBOW:** `[ 1.6065055, 0.5455901, 0.24394834, 0.7234533, -0.17883104]`
  * **Skip-gram:** `[ 1.1066574, -0.5084526, -0.08797979, 0.57016605, -0.19655766]`

## 4. Inspect the Embeddings
* **Top 5 nearest neighbors for `'free'`:**
  * **CBOW:** `latest` (`0.9362`), `nokia` (`0.9356`), `entry` (`0.9331`), `orange` (`0.9312`), `phones` (`0.9300`)
  * **Skip-gram:** `calls` (`0.7757`), `unlimited` (`0.7679`), `bluetooth` (`0.7563`), `camera` (`0.7553`), `phones` (`0.7446`)
* **Cosine similarity for two pairs:**
  * **Pair 1 (`'free'`, `'win'`):** CBOW = `0.8590` | Skip-gram = `0.4369`
  * **Pair 2 (`'call'`, `'text'`):** CBOW = `0.7621` | Skip-gram = `0.4973`
* **Manual cosine similarity calculation (Pair 1: `'free'`, `'win'`):**
  $$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \,\|\mathbf{v}\|_2}$$
  * **CBOW:** $\mathbf{u} \cdot \mathbf{v} = 22.3189$, $\|\mathbf{u}\|_2 = 6.4349$, $\|\mathbf{v}\|_2 = 4.0376$, Manual $\cos = 0.8590$ vs. model similarity $= 0.8590$.
  * **Skip-gram:** $\mathbf{u} \cdot \mathbf{v} = 5.7509$, $\|\mathbf{u}\|_2 = 3.6911$, $\|\mathbf{v}\|_2 = 3.5660$, Manual $\cos = 0.4369$ vs. model similarity $= 0.4369$.

## 5. Build Message Vectors
* **Method:** Each message is represented by taking the element-wise mean of the 50-dimensional CBOW vectors for all tokens present in the trained CBOW vocabulary. Messages with no known vocabulary tokens are assigned a 50-dimensional zero vector (`np.zeros(50)`).
* **Matrix shapes & zero vectors:**
  * **Train matrix shape (`X_train_cbow`):** `(4120, 50)`
  * **Test matrix shape (`X_test_cbow`):** `(1031, 50)`
  * **Test messages using zero vector:** `7` (and `6` in the training set).

## 6. Train Three Models
Three models were trained on the exact same stratified training set (`4,120` messages):
1. **TF-IDF + Logistic Regression**
2. **CBOW mean vectors + Logistic Regression**
3. **CBOW mean vectors + Random Forest**

## 7. Evaluate and Compare
* **Comparison table (Test set):**

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 | False Alarms (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | `0.9699` | `0.9902` | `0.7710` | `0.8670` | `1` |
| CBOW mean vectors + Logistic Regression | `0.9661` | `0.9286` | `0.7939` | `0.8560` | `8` |
| CBOW mean vectors + Random Forest | `0.9767` | `0.9652` | `0.8473` | `0.9024` | `4` |

* **Labeled confusion matrices:**
  * **TF-IDF + Logistic Regression** — Rows = True (`ham`, `spam`), Columns = Predicted (`ham`, `spam`):
    `[[899, 1], [30, 101]]` (`TN=899`, `FP=1`, `FN=30`, `TP=101`)
  * **CBOW mean vectors + Logistic Regression** — Rows = True (`ham`, `spam`), Columns = Predicted (`ham`, `spam`):
    `[[892, 8], [27, 104]]` (`TN=892`, `FP=8`, `FN=27`, `TP=104`)
  * **CBOW mean vectors + Random Forest** — Rows = True (`ham`, `spam`), Columns = Predicted (`ham`, `spam`):
    `[[896, 4], [20, 111]]` (`TN=896`, `FP=4`, `FN=20`, `TP=111`)
* **What changed when switching representations while keeping Logistic Regression:** Switching from **TF-IDF** to **CBOW mean vectors** with Logistic Regression slightly lowered overall accuracy (`0.9699` to `0.9661`) and reduced spam precision (`0.9902` to `0.9286`, increasing false alarms from `1` to `8`), while improving spam recall (`0.7710` to `0.7939`, reducing missed spam from `30` to `27`). **CBOW mean vectors + Random Forest** achieved the strongest overall performance (`Accuracy = 0.9767`, `Spam F1 = 0.9024`), showing that non-linear tree splits extract stronger decision boundaries from dense 50-dimensional embeddings than a linear classifier.

## 8. Analyze Mistakes (Model 1: TF-IDF + Logistic Regression)
* **Total missed spam (`true="spam"`, `pred="ham"`):** `30` — Up to 5 examples:
  1. `This message is brought to you by GMW Ltd. and is not connected to the`
  2. `Send a logo 2 ur lover - 2 names joined by a heart. Txt LOVE NAME1 NAME2 MOBNO eg LOVE ADAM EVE 07123456789 to 87077 Yahoo! POBox36504W45WQ TxtNO 4 no ads 150p.`
  3. `3. You have received your mobile content. Enjoy`
  4. `How about getting in touch with folks waiting for company? Just txt back your NAME and AGE to opt in! Enjoy the community (150p/SMS)`
  5. `Hi babe its Chloe, how r u? I was smashed on saturday night, it was great! How was your weekend? U been missing me? SP visionsms.com Text stop to stop 150p/text`
  * **Pattern observed:** Missed spam messages tend to mimic casual conversational chat or subscription/community notices (`"Hi babe its Chloe..."`, `"Enjoy the community..."`, `"You have received your mobile content"`) and avoid high-weight promotional trigger keywords like `"free"`, `"win"`, or `"prize"`.
* **Total false alarms (`true="ham"`, `pred="spam"`):** `1` — Example:
  1. `Waiting for your call.`
  * **Pattern observed:** With only `1` false alarm, there are too few errors to establish a broad group pattern; however, this short message relies heavily on the word `"call"`, which frequently appears in spam call-to-action prompts.

## 9. Inspect the Effect of Averaging
* **Short messages with same known words in different orders:**
  * **Message A tokens:** `['free', 'win', 'call', 'now']`
  * **Message B tokens:** `['now', 'call', 'win', 'free']`
  * **Mean vector A (first 5 values):** `[ 1.0708231, 0.608103, 0.46743, 0.40525225, -0.24706657]`
  * **Mean vector B (first 5 values):** `[ 1.0708231, 0.608103, 0.46742997, 0.40525225, -0.24706657]`
  * **`np.allclose(vec_a, vec_b)`:** `True`
* **What this shows about information available to the classifier:** Because vector addition and averaging are commutative, `np.allclose(vec_a, vec_b)` evaluates to `True`. This demonstrates that mean pooling completely discards word order and syntactic structure, giving the classifier the exact same input representation regardless of how words are ordered in a sentence.

## 10. Predict New Messages (Model 1)
* **Predictions for 5 new messages:**
  1. `URGENT! You won a FREE £1000 prize claim now at http://claim-win.example` -> **Prediction:** `spam`
  2. `Congratulations! Your mobile number has been selected for a cash reward. Reply WIN now.` -> **Prediction:** `spam`
  3. `Hey, are we still meeting at 4 pm for study and review?` -> **Prediction:** `ham`
  4. `Thanks for sending the notes earlier, I will check them tonight.` -> **Prediction:** `ham`
  5. `Can you confirm when you arrive home safely?` -> **Prediction:** `ham`
* **Which prediction surprised you most, and why?** All five custom messages were classified as intended (`2` spam and `3` ham). What stands out most is how confidently Model 1 separated everyday personal coordination messages (`meeting`, `notes`, `confirm`, `home`) from overt promotional spam containing high-IDF trigger words (`urgent`, `free`, `prize`, `claim`, `congratulations`, `cash`, `reward`, `win`), illustrating why TF-IDF achieves `0.9902` precision on clear promotional spam despite lower recall (`0.7710`) on subtler conversational spam.

