# Assignment 4 – Classical Classification

**Student:** Abdrihman Hussein

## Part A – Research

### 1. Supervised Text Classification

**Supervised text classification** is the task of learning a function that maps a piece of text to one or more predefined labels, using a set of examples whose correct labels are already known. Formally, we are given a training set of pairs $(x_i, y_i)$, where $x_i$ is a document or message and $y_i$ is its label, and we want to learn a classifier $f(x)$ that predicts the label of a new, unseen document. The label set is fixed in advance by the designer of the system. Sebastiani (2002) describes this as a form of inductive learning: the learner generalises from the observed examples to a decision rule that should work on future documents, not only on the training set.

The key difference from unsupervised methods such as clustering is the presence of **ground truth**. In clustering, the algorithm discovers groups without being told what they mean. In supervised classification, a human has already decided that a message is spam or ham, or that an article belongs to "sport" or "politics", and the model is trained to reproduce that decision. This makes the quality of the labels a central issue: if the labels are noisy or inconsistent, the model learns the noise.

There are three common label structures:

| Type | What the model predicts | Real-life example |
|---|---|---|
| **Binary** | Exactly one of two labels | A phone's SMS filter decides whether an incoming message is **spam** or **ham** (normal). The UCI SMS Spam Collection is a binary corpus of 5,574 messages labelled spam or ham (Almeida et al., 2011). |
| **Multiclass** | Exactly one label from three or more classes | A news aggregator assigns each article to one section, such as **sport**, **business**, **technology** or **politics**. The 20 Newsgroups corpus is a standard multiclass benchmark with 20 topic labels. |
| **Multilabel** | Any subset of labels, including none or several | A movie database assigns **genres** to a film. A single film can be Action, Science Fiction and Adventure at the same time, so the correct output is a set of labels rather than one label (Tsoumakas & Katakis, 2007). |

Multilabel classification is not the same as multiclass classification with many classes. In multiclass learning the classes are mutually exclusive; in multilabel learning they are not. A document can be both "medical" and "research", and a question on a programming site can carry several tags. The standard evaluation measures also differ: multiclass problems use accuracy and macro-averaged precision/recall, while multilabel problems use measures such as Hamming loss, micro-F1 and macro-F1 over the label set (Zhang & Zhou, 2014).

A useful way to remember the difference is to ask: *how many labels can one example have?* If the answer is "exactly one, and there are two choices", the task is binary. If it is "exactly one, and there are more than two choices", it is multiclass. If it is "zero, one, or several", it is multilabel.

### 2. Train/Test Split, Stratification and Leakage

A supervised model is judged by how well it generalises to data it has never seen. The **train/test split** is the simplest way to estimate that. The labelled data are divided into a **training set**, used to fit the model, and a **test set**, held back and used only once at the end to estimate performance. A typical split is 70–80% for training and 20–30% for testing. The test error is an estimate of the model's **generalisation error**, not of its error on the training data. Training accuracy is almost always optimistic, because the model has already seen those examples.

**Stratification** means preserving the class proportions when splitting. If 13% of the messages are spam, a stratified split produces a training set and a test set that are both about 13% spam. Without stratification, a random split can produce a test set with a very different spam share, especially when the minority class is small. This increases the variance of the performance estimate and can make the test set unrepresentative. Kohavi (1995) showed that stratification reduces the variance of cross-validation estimates, and Forman and Scholz (2010) warn that careless splitting and reporting choices can change the apparent ranking of classifiers. In scikit-learn, `train_test_split(..., stratify=y)` implements this directly (Pedregosa et al., 2011).

**Why duplicates must be removed before splitting.** Data leakage occurs when information that would not be available at prediction time influences training or evaluation (Kaufman et al., 2012). A duplicate message is the clearest case. If the same SMS appears once in the training set and once in the test set, the model can memorise its exact words and then "recognise" it in the test set. The test score rises, but the model has not learned anything that will help with a genuinely new message. The SMS Spam Collection is known to contain many repeated messages, which is why the cleaning step in this assignment removes duplicates before the split. Near-duplicates are a harder version of the same problem: two messages that differ only by a name, a number or a space are effectively the same example. A robust evaluation removes exact duplicates, and for very large collections it also groups near-duplicates so that all versions of a message stay on the same side of the split.

**Why the test set must never influence model choices.** If we try several models, several feature sets and several thresholds, and each time we look at the test score to decide what to do next, the test set stops being an independent estimate. We are effectively fitting the model selection process to the test set. This is called **data snooping** or **selection bias** (White, 2000). The final test score becomes optimistic, because the chosen model is the one that happened to do well on that particular sample, not necessarily the one that will do well on future data. The correct workflow is to use a **validation set** or **cross-validation on the training data** for all decisions (which vectorizer, which classifier, which threshold), and to touch the test set only once, after all choices are frozen. If the test set is used more than once, it should be reported as a validation result, not as an unbiased test result.

### 3. Multinomial Naive Bayes for Text

**Multinomial Naive Bayes (MNB)** is a generative probabilistic classifier. It models the probability that a document belongs to a class, then predicts the class with the highest posterior probability. By Bayes' rule:

$$
P(c \mid d) = \frac{P(c)\,P(d \mid c)}{P(d)}
$$

where $c$ is the class (spam or ham) and $d$ is the document. Because $P(d)$ is the same for every class, it does not affect the ranking, so the classifier computes:

$$
\hat{c} = \arg\max_c \; P(c)\,P(d \mid c)
$$

The **multinomial** part is the model of $P(d \mid c)$. A document is treated as a bag of word counts. If the vocabulary has $V$ words, the likelihood is:

$$
P(d \mid c) \propto \prod_{w \in V} P(w \mid c)^{n_{w,d}}
$$

where $n_{w,d}$ is the number of times word $w$ occurs in document $d$, and $P(w \mid c)$ is the probability of that word in class $c$. These probabilities are estimated from the training counts:

$$
\hat{P}(w \mid c) = \frac{N_{w,c} + \alpha}{N_c + \alpha V}
$$

The smoothing term $\alpha$ (Laplace or Lidstone smoothing) prevents a zero count from making the whole product zero. In practice the product is computed in log space, because multiplying many small probabilities underflows:

$$
\log P(c \mid d) \propto \log P(c) + \sum_{w \in V} n_{w,d} \log P(w \mid c)
$$

This is why MNB is fast: training is just counting words per class, and prediction is a dot product between the document's word counts and the class's log-probability vector. The model is linear in the features, even though it is described probabilistically.

**The "naive" assumption.** MNB assumes that, given the class, every word occurs independently of every other word. In reality, words are strongly dependent: "free" and "prize" tend to appear together in spam, and "how" and "are" tend to appear together in ordinary conversation. The model ignores grammar, word order, negation and phrase structure. This assumption is almost always false, which is why it is called "naive".

**Why it still works well for text.** There are several reasons. First, text classification is often a high-dimensional problem with many weak features, and the naive assumption is a strong regulariser: it reduces the number of parameters from an exponential number of word combinations to one probability per word per class. With limited training data, a simpler model can generalise better than a more expressive one. Second, Domingos and Pazzani (1997) showed that Naive Bayes can still be **optimal under zero-one loss** even when its probability estimates are poorly calibrated, because the decision only requires the correct class to have the highest score, not the exact posterior. Third, Ng and Jordan (2002) showed that a generative classifier such as Naive Bayes can reach its asymptotic error with less training data than a discriminative classifier such as logistic regression, although the discriminative model may have a lower asymptotic error with enough data. Fourth, in text the features are sparse and individually informative; the classifier can often separate the classes even if the independence assumption is wrong. The practical consequence is that MNB is an excellent **baseline**: cheap, fast, interpretable and surprisingly strong, especially on small or medium-sized text datasets.

MNB also has known weaknesses. It is biased by document length and by frequent words, and it can be overconfident. Variants such as **Bernoulli NB** (which models word presence/absence) and **Complement NB** (designed for imbalanced text) often perform better in specific settings (Rennie et al., 2003; Metsis et al., 2006). In this assignment, MNB is used as the classical probabilistic baseline against logistic regression.

### 4. Logistic Regression for Text

**Logistic regression (LR)** is a discriminative classifier. Instead of modelling how each class generates the text, it models the probability of the class directly as a function of the features. For a binary problem, let $x \in \mathbb{R}^d$ be the feature vector of a document (for example, its TF-IDF weights) and let $y = 1$ mean spam. The model is:

$$
P(y = 1 \mid x) = \sigma(w^\top x + b) = \frac{1}{1 + e^{-(w^\top x + b)}}
$$

where $w$ is the weight vector and $b$ is the bias. The quantity $w^\top x + b$ is the **log-odds** (logit):

$$
\log \frac{P(y=1 \mid x)}{P(y=0 \mid x)} = w^\top x + b
$$

Training chooses $w$ and $b$ to maximise the likelihood of the training labels, which is equivalent to minimising the **binary cross-entropy** (log loss):

$$
L(w, b) = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i) \right]
$$

In practice a regularisation term is added, usually L2:

$$
L(w, b) + \lambda \lVert w \rVert_2^2
$$

Regularisation shrinks the weights, prevents overfitting on sparse text features and makes the solution more stable when words are correlated. The optimisation is convex, so a good solver (such as L-BFGS) finds the global optimum. For multiclass problems, the binary sigmoid is replaced by the softmax function, which gives one probability per class.

**What the feature weights mean.** Each weight $w_j$ is the change in the **log-odds of spam** associated with a one-unit increase in feature $j$, holding the other features fixed. A positive weight means the feature pushes the message toward spam; a negative weight means it pushes the message toward ham. With TF-IDF features, a "one-unit increase" is one unit of TF-IDF weight, not one extra occurrence of the word, so the raw size of the coefficient is not directly comparable across features with different document frequencies. With binary features, the interpretation is cleaner: the weight is the log-odds change when the word is present.

**How the weights can be used to inspect what the model learned.** Because the model is linear, we can list the features with the largest positive and negative weights and read them as the words the model associates most strongly with spam and ham. This is a simple form of **model inspection**. For example, a spam classifier trained on SMS data typically gives large positive weights to words such as `free`, `claim`, `prize`, `txt`, `win` and `call`, and negative weights to ordinary conversational words such as `i`, `you`, `me`, `just` and `ok`. The inspection is useful for debugging: if a neutral word such as `tomorrow` has a huge positive weight, the model may have picked up an artefact of the training set rather than a real spam cue.

There are important caveats. First, correlated features share weight: if `free` and `prize` always appear together, the model may give a large weight to one and a small weight to the other, even though both are informative. Second, regularisation shrinks all weights, so the absolute values depend on the regularisation strength. Third, a weight is an association, not a causal effect: it says that the word is predictive in this dataset, not that using the word causes spam. Fourth, the sign can flip when the feature set changes, so the inspection should be done on the final model and interpreted together with the evaluation results. Genkin et al. (2007) show that regularised logistic regression is both effective and computationally practical for large text categorisation problems, and Zhang and Oles (2001) compare it with other regularised linear classifiers for text.

### 5. Precision, Recall, F1 and Accuracy

All four measures are computed from the **confusion matrix** of a binary classifier. For the positive class (spam), the four cells are:

| | Predicted spam | Predicted ham |
|---|---|---|
| **Actual spam** | True Positive (TP) | False Negative (FN) |
| **Actual ham** | False Positive (FP) | True Negative (TN) |

- **Accuracy** is the fraction of all predictions that are correct:

$$
\text{Accuracy} = \frac{TP + TN}{TP + FP + FN + TN}
$$

- **Precision** is the fraction of messages flagged as spam that really are spam:

$$
\text{Precision} = \frac{TP}{TP + FP}
$$

- **Recall** (also called sensitivity or true positive rate) is the fraction of real spam that the classifier catches:

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

- **F1** is the harmonic mean of precision and recall:

$$
F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2TP}{2TP + FP + FN}
$$

Precision and recall trade off against each other. If the classifier flags almost everything as spam, recall rises but precision falls, because many ham messages become false alarms. If it flags only the most obvious spam, precision rises but recall falls, because many spam messages are missed. F1 balances the two; it is high only when both are high. Accuracy weights all four cells equally and therefore hides which kind of error the model makes.

**Why accuracy can be misleading on an imbalanced dataset.** Suppose 95% of messages are ham and 5% are spam. A trivial classifier that predicts "ham" for every message has 95% accuracy, but its spam recall is 0 and its spam precision is undefined (or 0 by convention). The accuracy looks excellent while the classifier is completely useless for the task it was built for. The same problem appears in medical screening, fraud detection and defect detection: the majority class dominates the count, so a model can score well by ignoring the minority class. Saito and Rehmsmeier (2015) show that precision–recall curves are more informative than ROC curves when the positive class is rare, because ROC curves can look optimistic when there are many true negatives. Fawcett (2006) gives a thorough introduction to ROC analysis and explains the relationship between the confusion matrix, true positive rate and false positive rate.

For a spam filter, the choice of metric depends on the cost of the two errors. A **false positive** (a ham message marked as spam) can hide an important message from the user, so it is expensive. A **false negative** (spam left in the inbox) is annoying but usually less harmful. If false alarms are the main concern, precision should be high. If missed spam is the main concern, recall should be high. F1 is a reasonable summary when both errors matter, but it should be reported together with the confusion matrix, not instead of it.

### 6. Handling Class Imbalance

Class imbalance is the situation where one class has far fewer examples than another. In the SMS data, spam is about 13% of the messages, so a model can achieve high accuracy by focusing on ham. There are several families of remedies. Each one changes a different part of the problem, and each one has a cost.

| Method | What it changes | Trade-off |
|---|---|---|
| **Class weights** (`class_weight="balanced"`) | The loss function: errors on the minority class cost more. In scikit-learn, weights are inversely proportional to class frequency. | The model pays more attention to spam and usually recalls more spam, but it can also produce more false alarms. It does not create new information, and it can overfit noisy minority examples. The effect is similar to moving the decision threshold, but it is applied during training. |
| **Random oversampling** | The training data: minority examples are duplicated until the classes are balanced. | Simple and effective for some models, but exact duplication increases the risk of overfitting: the model sees the same spam message many times. |
| **Random undersampling** | The training data: majority examples are removed until the classes are balanced. | Fast and reduces the majority dominance, but it throws away information and can make the model miss legitimate ham patterns. |
| **SMOTE** (synthetic minority oversampling) | The training data: new synthetic minority examples are interpolated between existing minority examples (Chawla et al., 2002). | Adds diversity and often improves minority recall, but synthetic points can be unrealistic, especially in sparse text feature spaces, and can blur the boundary between classes. |
| **Threshold tuning** | The decision rule: instead of 0.5, choose a probability threshold that matches the desired precision/recall trade-off. | Direct and interpretable: the user can choose the operating point. It requires a validation set and reasonably calibrated probabilities, and it does not fix a model that has no signal. |
| **Ensemble methods** (EasyEnsemble, RUSBoost, balanced bagging) | The training procedure: many balanced subsets are trained and combined. | Often more robust than a single resampling pass, but more expensive and harder to explain. |
| **Collect more minority data / better features** | The data and representation | The most fundamental fix, but often slow or impossible. |
| **Cost-sensitive learning / focal loss** | The loss function: misclassification costs or hard-example weighting. | Flexible, but the costs must be chosen and validated; focal loss is mainly used in deep learning. |

The methods are not equivalent. **Resampling** changes the data distribution and therefore what the model learns. **Class weights** change the loss and therefore the effective decision boundary. **Threshold tuning** changes only the final decision, leaving the model's ranking of messages unchanged. In practice, the first question is whether the model produces a useful ranking at all. If it does, threshold tuning is often the cheapest and most transparent fix. If it does not, resampling or cost-sensitive learning may be needed.

He and Garcia (2009) survey the imbalanced-learning literature and emphasise that the right method depends on the data, the classifier and the evaluation measure. King and Zeng (2001) discuss the statistical problems of rare events in logistic regression, including the bias in estimated probabilities. Provost (2000) argues that accuracy is a poor guide for imbalanced problems and that the evaluation should be based on the costs of the different errors. A practical workflow is: (1) choose a metric that reflects the real cost, such as spam recall at an acceptable false-positive rate; (2) use stratified cross-validation on the training set; (3) compare class weights, resampling and threshold tuning on validation data; (4) report the confusion matrix and the chosen operating point, not only a single accuracy number.

### 7. Case Study: Deep Learning to Filter SMS Spam

**Paper:** Roy, P. K., Singh, J. P., & Banerjee, S. (2020). Deep learning to filter SMS Spam. *Future Generation Computer Systems, 102*, 524–533. https://doi.org/10.1016/j.future.2019.09.001

This study is directly relevant because it uses the same public SMS Spam Collection that is used in this assignment. The dataset was created by Almeida et al. (2011) and contains 5,574 English SMS messages: 747 spam (13.40%) and 4,827 not-spam (86.60%). Roy et al. split the data into 66.66% training and 33.33% testing.

**Features.** The paper compares two feature strategies. For the classical models, it extracts 15 handcrafted linguistic features from each message: the number of nouns, adjectives and verbs; the number of "difficult" words; the Flesch Reading Ease score; the Dale–Chall score; message length; set length; the number of stopwords; the total number of words; the number of misspelled words; entropy; and counts of one-letter, two-letter and longer words. For the deep models, it uses pre-trained GloVe word vectors and convolutional kernels over 2-, 3-, 4- and 5-grams, so the model learns its own features from the word sequence.

**Models compared.** The classical models are Naive Bayes, Random Forest, Gradient Boosting, Logistic Regression and a Stochastic Gradient Descent classifier. The deep models are several configurations of a Convolutional Neural Network (1CNN, 2CNN, 3CNN, with and without dropout, and with 10-fold cross-validation) and an LSTM with different dropout rates.

**Results.** The results are a clear lesson in class imbalance. On the original imbalanced data, the classical models looked good on the majority class but failed on spam:

| Model (imbalanced data) | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|
| Naive Bayes | 0.213 | 0.163 | 0.184 |
| Random Forest | 0.154 | 0.021 | 0.036 |
| Gradient Boosting | 0.332 | 0.018 | 0.034 |
| Logistic Regression | 0.000 | 0.000 | 0.000 |
| SGD | 0.129 | 0.022 | 0.037 |

After applying **SMOTE** to balance the training data, the same classical models improved substantially. Gradient Boosting reached spam precision 0.993, recall 0.809 and F1 0.891; Random Forest reached 0.962, 0.763 and 0.851. The deep models performed best: a 3CNN with dropout reached spam precision 0.976, recall 0.918 and F1 0.946, with 98.63% accuracy, and the same model with 10-fold cross-validation reached spam precision 0.985, recall 0.976 and F1 0.980, with 99.44% accuracy.

**What the case study teaches.** First, accuracy alone can hide a broken spam classifier: Logistic Regression had 0.000 spam F1 on the imbalanced data while still classifying the majority class well. Second, resampling can make a large difference when the minority class is rare, but the choice of classifier still matters. Third, deep models can capture word order and context that a bag-of-words model cannot, which is why they reached the best spam recall. The cost is that they need more data, more computation and more tuning. For a small SMS filter, a well-tuned linear model with class weights or threshold tuning is still a strong, explainable baseline.

## Part B – Practical

### Setup

I split the practical work into two scripts. `data_processing_practice.py` explores and cleans the SMS data and writes `dataset/clean_sms_spam_practice.csv`; `classification_practice.py` loads that file, splits it, and trains the five classifiers. The full output was generated with:

```text
python data_processing_practice.py > output.txt
python classification_practice.py >> output.txt
```

The repository does not contain `dataset/sms_spam.csv`, so the processing script checks for that name first and falls back to `dataset/sms_spam_raw.csv`. Every result below comes from `output.txt` or is simple arithmetic on its printed counts.

### Task 1 – Explore

The relevant lines from `output.txt` are:

```text
=== 1) EXPLORE THE RAW DATA ===
Rows: 5582
Columns: ['label', 'text']
Missing text: 20
Duplicate text: 430

Raw label counts:
ham      4822
spam      745
HAM         5
Ham         4
ham.        3
Spam        1
 ham        1
Spam        1

Spam share (labels normalized only for this count): 13.38 %
```

**Answer.** The raw file has 5,582 rows, 20 missing text values and 430 duplicate texts. The labels are written inconsistently (`ham`, `HAM`, `Ham`, `ham.`, `Spam`, and labels with extra spaces), so they must be normalised before training. After normalisation and dropping the missing text, the data contain 4,815 ham and 747 spam messages; spam is 747/5,582 = 13.38% of the raw rows (12.68% after cleaning), close to the 13.4% reported for the UCI SMS Spam Collection (Almeida et al., 2011).

### Task 2 – Clean, save and split

```text
=== 2a) CLEAN THE DATA AND SAVE IT ===
Duplicate values inside the missing-text rows: 19
Rows: 5582 -> 5562 after dropping missing text
Label counts after normalizing:
ham     4815
spam     747

Rows: 5562 -> 5151 after removing duplicate text
Duplicates removed: 411

Final label counts:
ham     4498
spam     653
Final spam share: 12.68 %

Saved cleaned data to: dataset/clean_sms_spam_practice.csv
Saved rows: 5151

=== 2b) LOAD CLEAN DATA AND STRATIFIED TRAIN/TEST SPLIT ===
Rows: 5151
Label counts:
ham     4498
spam     653

Training messages: 4120 | spam share: 12.67 %
Test messages:     1031 | spam share: 12.71 %
Spam share in the full cleaned data: 12.68 %
```

**Answer.** After dropping the 20 missing-text rows and 411 duplicate rows, 5,151 messages remain: 4,498 ham and 653 spam. The split produces 4,120 training messages and 1,031 test messages, with spam shares of 12.67%, 12.71% and 12.68%. The shares are close because `stratify=y` keeps the class proportions in both parts; the small differences come from rounding the class counts to whole messages (522 spam in the 4,120 training rows, 131 in the 1,031 test rows). The raw duplicate count (430) is larger than 411 because 19 of the 20 missing-text rows are duplicate `NaN` values, which disappear when those rows are dropped.

### Task 3 – Five pipelines

The script trained all five pipelines on the same split and printed a full classification report for each; the complete reports are in `output.txt`. The spam row of each report is summarised in the Task 4 table below.

**Answer.** All five models were trained on the same 4,120 training messages and evaluated on the same 1,031 test messages, so the comparison is fair. The reports show that the models differ mainly in how many spam messages they catch, not in how well they recognise ham. The full precision, recall and F1 values for each model are printed in `output.txt` and collected in the next table.

### Task 4 – Comparison table

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|
| 1) CountVectorizer + MultinomialNB | 0.984 | 0.975 | 0.893 | 0.932 |
| 2) TfidfVectorizer + MultinomialNB | 0.953 | 1.000 | 0.634 | 0.776 |
| 3) TfidfVectorizer + LogisticRegression | 0.970 | 0.990 | 0.771 | 0.867 |
| 4) TfidfVectorizer + LogisticRegression (balanced) | 0.982 | 0.938 | 0.916 | 0.927 |
| 5) TfidfVectorizer(stop_words="english") + LogisticRegression (balanced) | 0.978 | 0.922 | 0.901 | 0.911 |

**Answer.** Model 4 has the best spam recall (0.916), followed by model 5 (0.901) and model 1 (0.893). With Naive Bayes, **counts worked much better than TF-IDF on this split**: CountVectorizer + MNB reached recall 0.893 and F1 0.932, while TF-IDF + MNB reached only recall 0.634 and F1 0.776. TF-IDF + MNB had perfect spam precision (1.000), but it caught only 83 of the 131 spam messages and missed 48, whereas the counts model caught 117 and missed 14.

### Task 5 – Confusion matrices

```text
--- 3) TfidfVectorizer + LogisticRegression ---
              Pred: spam  Pred: ham
Actual: spam         101         30
Actual: ham            1        899
TP = 101 | FP = 1 | FN = 30 | TN = 899

--- 4) TfidfVectorizer + LogisticRegression (balanced) ---
              Pred: spam  Pred: ham
Actual: spam         120         11
Actual: ham            8        892
TP = 120 | FP = 8 | FN = 11 | TN = 892
```

**Answer.** For model 3, TP = 101, FP = 1, FN = 30 and TN = 899. For model 4, TP = 120, FP = 8, FN = 11 and TN = 892. The balanced model moves 19 messages from false negatives to true positives and 7 messages from true negatives to false positives, so it catches more spam at the cost of more false alarms.

### Task 6 – Metrics by hand

```text
=== 6) METRICS BY HAND (model 4) ===
TP = 120 | FP = 8 | FN = 11 | TN = 892
Precision = TP / (TP + FP) = 120 / ( 120 + 8 ) = 0.938
Recall    = TP / (TP + FN) = 120 / ( 120 + 11 ) = 0.916
F1        = 2 * P * R / (P + R) = 2 * 0.938 * 0.916 / (0.938 + 0.916) = 0.927

Classification report says: precision 0.938 | recall 0.916 | F1 0.927
Hand calculation matches: True True True
```

**Answer.** The exact values are precision $= 120/128 = 0.9375$, recall $= 120/131 = 0.9160$ and $F_1 = 2(0.9375)(0.9160)/(0.9375+0.9160) = 0.9267$. Rounded to three decimals these are 0.938, 0.916 and 0.927, exactly what the classification report prints. The hand calculation therefore matches the report; the only difference is rounding.

### Task 7 – Class imbalance

```text
=== 7) CLASS IMBALANCE: MODEL 3 vs MODEL 4 ===
Model 3 (no class weight): TP = 101 | FP = 1 | FN = 30 | TN = 899
Model 4 (balanced):        TP = 120 | FP = 8 | FN = 11 | TN = 892
Extra spam caught by balanced model: 19
Extra false alarms caused by balanced model: 7
```

**Answer.** `class_weight="balanced"` caught **19 more spam messages** (120 instead of 101) and caused **7 extra false alarms** (8 instead of 1). Recall rose from 101/131 = 0.771 to 120/131 = 0.916, while precision fell from 0.990 to 0.938. The total number of errors fell from 31 (30 FN + 1 FP) to 19 (11 FN + 8 FP), so on this split the balanced model is better overall, but the improvement is a trade: more spam caught in exchange for more legitimate messages flagged.

### Task 8 – What the model learned

```text
=== 8) WHAT MODEL 4 LEARNED (TF-IDF weights) ===
Top 10 spam words (largest positive weights):
  call                  5.0069
  txt                   4.8318
  text                  3.6146
  free                  3.4710
  claim                 3.2631
  stop                  3.2196
  reply                 3.1988
  mobile                3.1588
  www                   3.1506
  150p                  2.9601

Top 10 ham words (most negative weights):
  me                   -2.9767
  my                   -2.6248
  ok                   -2.0668
  that                 -1.9079
  lt                   -1.8808
  gt                   -1.8742
  come                 -1.7683
  it                   -1.6595
  can                  -1.6399
  how                  -1.6125
```

**Answer.** Most of the positive words make sense: `call`, `txt`, `text`, `free`, `claim`, `reply`, `mobile`, `www` and `150p` are classic SMS-spam cues such as a call to action, a short code, a prize or a price. The negative words are ordinary conversational words (`me`, `my`, `ok`, `that`, `it`, `can`, `how`), which is also expected. Two entries are surprising: `stop` has a positive weight because spam messages often include opt-out instructions such as "text STOP", and `lt`/`gt` are HTML leftovers (`&lt;` and `&gt;`) rather than real words. `call` and `mobile` also appear in normal messages, which explains some of the false alarms in Task 9; and because the weights are TF-IDF units with correlated words sharing weight, the sign and ranking are more meaningful than the exact size.

### Task 9 – Error analysis

```text
=== 9) ERROR ANALYSIS (model 4) ===
Missed spam: 11 | False alarms: 8

Five missed spam messages:
  1. ringtoneking 84484
  2. Sorry I missed your call let's talk when you have the time. I'm on 07090201529
  3. dating:i have had two of these. Only started after i sent a text to talk sport radio last week. Any connection do you think or coincidence?
  4. 2/2 146tf150p
  5. Goal! Arsenal 4 (Henry, 7 v Liverpool 2 Henry scores with a simple shot from 6 yards from a pass by Bergkamp to give Arsenal a 2 goal margin after 78 mins.

Five false alarms:
  1. Host-based IDPS for linux systems.
  2. Have you heard from this week?
  3. Why didn't u call on your lunch?
  4. I liked the new mobile
  5. Waiting for your call.
```

**Answer.** The missed spam has two patterns. First, some messages are extremely short code/number-only texts (`ringtoneking 84484`, `2/2 146tf150p`), so there is almost no word evidence for the model to use. Second, other messages look conversational or informational (`Sorry I missed your call...`, the dating complaint, the Arsenal score alert) and their spam signal is in the sender, the premium-rate number or the subscription context, not in the words. The false alarms show the opposite pattern: normal messages that contain one strong spam word such as `call` or `mobile` (`Why didn't u call...`, `Waiting for your call`, `I liked the new mobile`), even though the rest of the message is ordinary conversation. A bag-of-words model cannot see word order or the surrounding phrase, so it cannot distinguish "call me" from "call this number to claim your prize"; this is the precision cost of the balanced model.

### Task 10 – New messages

| My label | Predicted | Spam probability | Message |
|---|---|---|---:|---|
| spam | spam | 0.933 | Congratulations! You have won a 500 pound Tesco gift card. Call 09061701461 now to claim. |
| spam | spam | 0.986 | URGENT! Your mobile number was selected for a free prize. Text WIN to 80086 today. |
| ham | ham | 0.089 | Hi mum, I will be home around 7. Do you need anything from the shop? |
| ham | ham | 0.188 | Can we move our meeting to Thursday at 10? I have a doctor appointment. |
| unsure | ham | 0.483 | Free entry to the student event tonight, just bring your ID. |

**Answer.** All five predictions agree with my expectation, so none is clearly wrong. The fifth message is uncertain: its spam probability is 0.483, just below the 0.5 threshold, because it contains the spam cue `free` but also ham context (`student event`, `bring your ID`). A small change in the threshold would flip it to spam, which shows that the 0.5 cut-off is a choice and that the probability should not be read as a guarantee.

### Which model would I choose for a phone's spam filter?

On this split I would ship **model 1 (CountVectorizer + MultinomialNB)** as the default phone filter. It has the best accuracy (0.984), the best spam F1 (0.932) and the highest spam precision (0.975) among the models with recall above 0.85; model 4 has the best recall (0.916) but lower precision (0.938) and accuracy (0.982). Model 4 catches 19 more spam than model 3 but also creates 7 extra false alarms, and compared with model 1 its gain in recall is about 2.3 points while its loss in precision is about 3.7 points. For a personal phone I think a **false alarm is worse than a missed spam**: a ham message wrongly hidden can hide a family message, an appointment or a bank alert, whereas missed spam is visible in the inbox and can be deleted. Model 1 is also simpler and cheaper to run on a phone; I would keep model 4 as an optional "strict" mode or tune its threshold when the user wants maximum spam capture.

## References

1. Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. In *Proceedings of the 11th ACM Symposium on Document Engineering* (pp. 259–262). ACM. https://doi.org/10.1145/2034691.2034742
2. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357. https://doi.org/10.1613/jair.953
3. Domingos, P., & Pazzani, M. (1997). On the optimality of the simple Bayesian classifier under zero-one loss. *Machine Learning, 29*(2–3), 103–130. https://doi.org/10.1023/A:1007413511361
4. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010
5. Forman, G., & Scholz, M. (2010). Apples-to-apples in cross-validation studies: Pitfalls in classifier performance measurement. *ACM SIGKDD Explorations Newsletter, 12*(1), 49–57. https://doi.org/10.1145/1882471.1882479
6. Genkin, A., Lewis, D. D., & Madigan, D. (2007). Large-scale Bayesian logistic regression for text categorization. *Technometrics, 49*(3), 291–304. https://doi.org/10.1198/004017007000000245
7. He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239
8. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), 1–21. https://doi.org/10.1145/2382577.2382579
9. King, G., & Zeng, L. (2001). Logistic regression in rare events data. *Political Analysis, 9*(2), 137–163. https://doi.org/10.1093/oxfordjournals.pan.a004868
10. Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. In *Proceedings of the 14th International Joint Conference on Artificial Intelligence* (pp. 1137–1143). Morgan Kaufmann.
11. Metsis, V., Androutsopoulos, I., & Paliouras, G. (2006). Spam filtering with Naive Bayes — Which Naive Bayes? In *Proceedings of the 3rd Conference on Email and Anti-Spam (CEAS)*.
12. Ng, A. Y., & Jordan, M. I. (2002). On discriminative vs. generative classifiers: A comparison of logistic regression and naive Bayes. In *Advances in Neural Information Processing Systems 14* (pp. 841–848). MIT Press.
13. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … VanderPlas, J. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
14. Provost, F. (2000). Machine learning from imbalanced data sets 101. In *Proceedings of the AAAI Workshop on Imbalanced Data Sets*.
15. Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). Tackling the poor assumptions of naive Bayes text classifiers. In *Proceedings of the 20th International Conference on Machine Learning* (pp. 616–623). AAAI Press.
16. Roy, P. K., Singh, J. P., & Banerjee, S. (2020). Deep learning to filter SMS Spam. *Future Generation Computer Systems, 102*, 524–533. https://doi.org/10.1016/j.future.2019.09.001
17. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
18. Sebastiani, F. (2002). Machine learning in automated text categorization. *ACM Computing Surveys, 34*(1), 1–47. https://doi.org/10.1145/505282.505283
19. Tsoumakas, G., & Katakis, I. (2007). Multi-label classification: An overview. *International Journal of Data Warehousing and Mining, 3*(3), 1–13. https://doi.org/10.4018/jdwm.2007070101
20. White, H. (2000). A reality check for data snooping. *Econometrica, 68*(5), 1097–1126. https://doi.org/10.1111/1468-0262.00152
21. Zhang, M.-L., & Zhou, Z.-H. (2014). A review on multi-label learning algorithms. *IEEE Transactions on Knowledge and Data Engineering, 26*(8), 1819–1837. https://doi.org/10.1109/TKDE.2013.39
22. Zhang, T., & Oles, F. J. (2001). Text categorization based on regularized linear classification methods. *Information Retrieval, 4*(1), 5–31. https://doi.org/10.1023/A:1011441423217
