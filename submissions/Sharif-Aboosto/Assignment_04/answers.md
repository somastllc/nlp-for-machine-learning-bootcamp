# Assignment 4 – Classical Text Classification


# Part A – Research

## 1. Supervised text classification

**Supervised text classification** is the task of learning a function that maps a piece of text (a document, sentence, tweet, SMS…) to one or more labels from a fixed, predefined set, using a collection of examples whose correct labels are already known (Sebastiani, 2002; Jurafsky & Martin, Jan. 2025 draft, ch. 4). "Supervised" means the learner is given *input–output pairs* `(text, label)`; it generalises from them so that it can label new, unseen texts. In practice the pipeline has three parts: (i) turn raw text into numeric features (e.g., bag-of-words counts or TF-IDF), (ii) fit a model on the labelled training data, (iii) evaluate on held-out data the model never saw.

The setting is named after how many labels a document can take:

| Type | Definition | Real-life example |
|---|---|---|
| **Binary** | Exactly two mutually exclusive classes; each text gets one. | An SMS filter deciding **spam vs. ham** (this assignment). |
| **Multiclass** | More than two classes, still exactly one per text. | Routing a customer-support email to **one** department: *Billing*, *Technical*, *Sales* or *Returns*. Another example is language identification (Somali, English, Arabic …). |
| **Multilabel** | Each text may receive **any subset** of the labels (zero, one or several). | Tagging a news article or a Stack Overflow question with several topics at once, e.g. *health* + *politics* + *economy*; or toxic-comment detection where one comment can be *insulting* **and** *threatening* (Tsoumakas & Katakis, 2007). |

The key difference between multiclass and multilabel is that multiclass labels compete with each other (softmax / one winner), whereas multilabel labels are treated as separate yes/no decisions, often by training one binary classifier per label ("binary relevance") (Tsoumakas & Katakis, 2007).

## 2. Train/test split, stratification, duplicates and test-set hygiene

**Train/test split.** The labelled data is divided into a **training set**, used to fit the model's parameters, and a **test set**, which is kept aside and used only once at the end to estimate how well the model will perform on new data (Hastie, Tibshirani & Friedman, 2009, §7.2). A model is always better on the data it learned from, so training-set accuracy is an optimistic estimate; only performance on unseen data measures *generalisation*. A common choice is 80/20. When we need to choose hyper-parameters, the training portion is split again into train/validation, or we use *k*-fold cross-validation on the training data.

**Stratification.** A random split can, by chance, put a different proportion of each class into the two sets — a real danger when one class is rare (here only ~12.5 % spam). A **stratified split** samples separately inside each class so that both sets keep (almost) the same class proportions as the full dataset (Kohavi, 1995). This makes the test estimate less noisy and makes train/test comparable.

**Why remove duplicates before splitting.** If the same message appears twice, a random split can put one copy in training and the other in test. The model then gets "tested" on something it has effectively memorised, so the score is inflated and no longer measures generalisation. This is a form of **data leakage** — information from the evaluation data reaching training (Kaufman et al., 2012). Allamanis (2019) found that, for machine-learning models of source code, reported metrics were sometimes inflated by up to 100 % when the test data contained duplicates of the training data, and that real users would see performance up to 50 % worse than reported; the same mechanism applies to SMS datasets, where marketing spam is often sent many times with identical text. Deduplicating *before* the split guarantees every test message is genuinely new.

**Why the test set must never influence model choices.** Every decision (which vectoriser, which classifier, which threshold, which hyper-parameter) is a kind of fitting. If you try many options and keep whichever scores best *on the test set*, you are optimising for that particular sample, and the final test score becomes optimistically biased — it is no longer an independent estimate (Cawley & Talbot, 2010, call this "selection bias in performance evaluation"). The test set should be used once, at the end; model selection should use a validation set or cross-validation on the training data.

## 3. Multinomial Naive Bayes

Naive Bayes is a **generative probabilistic** classifier. It uses Bayes' rule to choose the class *c* that is most probable given the document *d*:

$$\hat{c} = \arg\max_c P(c \mid d) = \arg\max_c P(c)\,P(d \mid c)$$

In the **multinomial** event model (McCallum & Nigam, 1998), a document is treated as a bag of word tokens drawn one at a time from a class-specific distribution over the vocabulary. With word counts $x_w$:

$$\hat{c} = \arg\max_c \Big[\log P(c) + \sum_{w} x_w \log P(w \mid c)\Big]$$

* $P(c)$ — the **prior**, estimated as the fraction of training documents in class *c*.
* $P(w \mid c)$ — the **likelihood** of word *w* in class *c*, estimated as (count of *w* in all documents of class *c* + α) / (total words in class *c* + α·|V|). The **Laplace / additive smoothing** term α (α = 1 by default in scikit-learn) prevents an unseen word from giving zero probability and wiping out the product (Manning, Raghavan & Schütze, 2008, ch. 13).

Training is therefore just counting, and classification is a sum of log-probabilities — very fast, and it works well even with little data.

**The "naive" assumption.** The model assumes that, *given the class*, every word occurrence is **conditionally independent** of the others and of its position. So $P(d\mid c)$ factorises into a product of per-word probabilities. This is clearly false for language — "free" and "prize" co-occur, "New" and "York" are dependent.

**Why it still works for text.**
1. *Classification only needs the right ranking, not the right probabilities.* Domingos & Pazzani (1997) showed that Naive Bayes can be optimal under zero–one loss even when the independence assumption is strongly violated, because errors in the probability estimates often do not change which class has the highest score. Its probabilities are badly calibrated (pushed towards 0 or 1), but the argmax is often correct.
2. *Dependencies tend to cancel out.* Zhang (2004) showed that what matters is how dependencies are distributed across classes; if they are similar in both classes, or work in opposite directions, they cancel.
3. *High-dimensional, sparse data favours simple models.* With tens of thousands of features and few examples, a low-variance model with few parameters to estimate does well; Ng & Jordan (2002) showed that generative Naive Bayes reaches its (higher) asymptotic error much faster than discriminative logistic regression, so it often wins on small training sets.
4. *Many individually weak cues add up.* Spam is signalled by many words ("free", "txt", "claim", "£"), each adding a bit of log-evidence; a sum of independent evidence is a good approximation.

Known weaknesses — sensitivity to document length and to skewed class sizes — were analysed by Rennie et al. (2003), who proposed fixes such as Complement NB.

## 4. Logistic Regression

Logistic Regression is a **discriminative** linear classifier: rather than modelling how documents are generated, it directly models $P(y \mid x)$. For binary classification with a feature vector *x* (e.g., TF-IDF values) it computes a weighted sum and passes it through the sigmoid function:

$$z = b + \sum_j w_j x_j, \qquad P(y = \text{spam} \mid x) = \sigma(z) = \frac{1}{1+e^{-z}}$$

The message is labelled spam if this probability is ≥ 0.5 (i.e., if *z* ≥ 0). The weights are learned by **maximising the (log-)likelihood** of the training labels, equivalently minimising cross-entropy loss, usually with L2 regularisation that keeps weights small to avoid overfitting (Jurafsky & Martin, Jan. 2025 draft, ch. 5). scikit-learn uses L2 with C = 1.0 by default. For more than two classes the sigmoid is replaced by a softmax (multinomial logistic regression).

**What the weights mean.** Each feature (word) has one weight $w_j$:
* $w_j > 0$: the word pushes the prediction **towards the positive class** (spam). Increasing $x_j$ by one unit multiplies the odds of spam by $e^{w_j}$, holding the other features fixed.
* $w_j < 0$: the word is evidence for the negative class (ham).
* $|w_j|$ near 0: the word is uninformative.

The weights live in *log-odds* units, which makes them directly interpretable.

**Using weights to inspect the model.** Because the model is linear, we can sort the coefficient vector and list the words with the largest positive and most negative weights. This shows *what the model relies on* and is a cheap sanity check: if top spam words are "free", "claim", "txt", the model learned something sensible; if a top feature is a name, a date or a formatting artefact, it may be exploiting a quirk of the data (a spurious correlation or leakage). Two caveats: (i) weights are only comparable when features are on similar scales (TF-IDF with L2-normalisation roughly satisfies this), and (ii) correlated features can split or swap weight, so a single weight should not be over-interpreted (Molnar, 2022).

## 5. Precision, recall, F1 and accuracy

All four metrics come from the **confusion matrix**. Taking *spam* as the positive class:

|                  | Predicted spam | Predicted ham |
|---|---|---|
| **Actually spam** | **TP** – true positive (spam caught) | **FN** – false negative (spam missed) |
| **Actually ham**  | **FP** – false positive (false alarm) | **TN** – true negative (ham delivered) |

| Metric | Formula | Question it answers |
|---|---|---|
| **Accuracy** | (TP + TN) / (TP + TN + FP + FN) | What fraction of all predictions were correct? |
| **Precision** | TP / (TP + FP) | Of the messages flagged as spam, how many really were spam? (purity of the spam folder) |
| **Recall** (sensitivity, TPR) | TP / (TP + FN) | Of all real spam, how much did we catch? (coverage) |
| **F1** | 2 · P · R / (P + R) | Harmonic mean of P and R — high only when *both* are high. |

The harmonic mean punishes imbalance: P = 1.0 and R = 0.1 give F1 ≈ 0.18, whereas the arithmetic mean would be 0.55 (Sokolova & Lapalme, 2009).

**Why accuracy misleads on imbalanced data.** Accuracy counts every correct prediction equally, so it is dominated by the majority class. In our cleaned SMS data 87.5 % of messages are ham. A useless model that **always** says "ham" scores 87.5 % accuracy while catching **zero** spam (recall = 0, F1 = 0). Two models with very different usefulness can therefore have similar accuracy. On imbalanced problems one should report per-class precision, recall and F1 (for the minority class), the full confusion matrix, or the precision–recall curve, which Saito & Rehmsmeier (2015) showed to be more informative than ROC curves when positives are rare.

## 6. Methods for handling class imbalance

When one class is rare, a learner that minimises average error can largely ignore it. He & Garcia (2009) group the remedies into data-level, algorithm-level and decision-level methods:

| Method | How it works | Trade-off |
|---|---|---|
| **Class weights (cost-sensitive learning)** | Multiply the loss of each minority-class example by a larger weight. scikit-learn's `class_weight="balanced"` sets $w_c = n / (k \cdot n_c)$, so the rare class counts as much in total as the frequent one (Elkan, 2001; King & Zeng, 2001). | No data is thrown away or invented, and it is one parameter. But the decision boundary moves towards the majority class: **recall of the minority class rises while its precision falls** (more false alarms). Predicted probabilities are no longer calibrated to the true base rate. |
| **Random oversampling** | Duplicate minority examples until classes are balanced. | Simple and keeps all majority information, but repeating the same examples encourages **overfitting** to them; training gets slower. Must be done **only on the training fold**, otherwise duplicates leak into the test set. |
| **Random undersampling** | Drop majority examples. | Fast and balances the classes, but **discards information**; the model may miss many forms of the majority class, and results vary with which examples were dropped. |
| **Synthetic oversampling (SMOTE)** | Create new minority examples by interpolating between a minority point and its nearest minority neighbours (Chawla et al., 2002). | Less overfitting than plain duplication, but synthetic points may be unrealistic and can fall into majority regions (adding noise). For sparse, high-dimensional text vectors, interpolated TF-IDF vectors do not correspond to real messages, so the benefit is often smaller. |
| **Decision-threshold moving** | Keep the trained model, but change the cut-off on $P(\text{spam})$ from 0.5 to another value chosen on validation data (Provost, 2000). | Cheap, needs no retraining, and lets you pick any point on the precision–recall curve. **Lowering** the threshold increases recall but also false alarms; **raising** it does the opposite. It needs a validation set to choose the threshold and reasonably ranked scores. |
| **Choosing an imbalance-aware metric / ensembles** | Optimise F1, PR-AUC or cost; or use ensembles such as balanced bagging. | Does not change the data, but changes what "best" means; ensembles cost more computation. |

The common theme is that **no method gives something for nothing**: they all move the operating point along the precision–recall trade-off. The right choice depends on the *cost* of each type of error in the application.

## 7. Case study – SMS spam filtering (Almeida, Gómez Hidalgo & Yamakami, 2011)

**Paper:** T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New Collection and Results", *Proc. 11th ACM Symposium on Document Engineering (DocEng '11)*, 2011.

**Data.** The authors built and publicly released the **SMS Spam Collection**, the dataset this assignment's `sms_spam.csv` is derived from. According to the collection's official readme (Almeida & Gómez Hidalgo, 2011), it has **5,574** English SMS messages: **4,827 ham (86.6 %)** and **747 spam (13.4 %)**, gathered from four sources:

| Source | Ham | Spam |
|---|---|---|
| *Grumbletext*, a UK forum where phone users publicly report spam texts (extracted manually) | – | 425 |
| NUS SMS Corpus (National University of Singapore; messages from volunteers) | 3,375 | – |
| Caroline Tagg's PhD thesis corpus (University of Birmingham) | 450 | – |
| SMS Spam Corpus v.0.1 Big (Gómez Hidalgo) | 1,002 | 322 |
| **Total** | **4,827** | **747** |

These sources explain two things we see in Part B: the UK origin of much of the spam (the word "uk" and prices like "150p" become strong spam features), and the Singaporean/Indian English of much of the ham (words like "da", "lor"). Our raw file has 5,582 rows with 747 spam after label normalisation, very close to the original.

**Features and models.** Messages were represented as **bags of tokens** (word-level features from simple tokenisers), without heavy preprocessing, because short, informal SMS text loses information easily. The paper compared a range of well-known classifiers on these features, including several **Naive Bayes** variants, **linear Support Vector Machines (SVM)**, decision trees, k-nearest neighbours and boosting, using spam-filtering measures such as the share of spam caught, the share of ham wrongly blocked, accuracy and the Matthews correlation coefficient.

**Results.** **Linear SVM gave the best overall results**, with accuracy of about **97 %**, and later studies on this dataset treat Naive Bayes and SVM over bag-of-words features as the standard baseline to beat. Because the evaluation reports *ham blocked* separately from *spam caught*, the paper also highlights that a usable SMS filter must block **very little legitimate mail**: losing a real message costs the user more than receiving one spam. This is consistent with what we observe in Part B: simple linear models over bag-of-words features are strong, and the main design choice is the trade-off between catching spam and blocking ham.

*Note on verification:* I confirmed the dataset composition from the collection's readme, and the "SVM best, ≈97 % accuracy" result from papers that cite the study. I could not access the full DocEng paper (the publisher and author pages block automated access), so I do not quote its exact per-classifier table here.

---

# Part B – Practical

All numbers below come from my own scripts (`output.txt`): test_size = 0.2, random_state = 7, stratified on the label; spam is the positive class.

## Task 1 – Explore

The raw file has **5,582 rows**, **20 missing texts** and **411 exact duplicate messages**. After decoding HTML entities (`&lt;` → `<`) and collapsing extra spaces, the count rises to **422**: 11 more messages were copies that differed only in formatting. The raw labels are messy (`ham`, `HAM`, `Ham`, `ham.`, `" ham"`, `Spam`…); after stripping spaces, dots and lower-casing there are **4,835 ham and 747 spam**, so **13.38 % of messages are spam**. The dataset is therefore imbalanced roughly 7 : 1.

## Task 2 – Clean and split

I dropped the 20 missing texts (5,582 → 5,562), decoded HTML entities (307 messages had `&lt;`, `&amp;` etc.) and collapsed extra whitespace so that near-identical copies are recognised, then removed the 422 duplicates (5,562 → **5,140 rows**: 4,498 ham, 642 spam, **12.49 % spam**). The split gives **train = 4,112 messages (514 spam, 12.50 %)** and **test = 1,028 messages (128 spam, 12.45 %)**. The shares are almost identical because `stratify=label` samples 20 % *within each class*, so the class ratio is preserved; the tiny difference is only rounding (642 × 0.2 = 128.4 spam must become a whole number).

## Task 3 – Five pipelines

The five classification reports are in `output.txt` (section "TASK 3"). All pipelines were trained on the same 4,112 training messages and tested on the same 1,028.

## Task 4 – Comparison table

| # | Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|---|
| 1 | CountVectorizer + MultinomialNB | **0.9854** | 0.9748 | 0.9062 | **0.9393** |
| 2 | TfidfVectorizer + MultinomialNB | 0.9562 | **1.0000** | 0.6484 | 0.7867 |
| 3 | TfidfVectorizer + LogisticRegression | 0.9650 | 0.9894 | 0.7266 | 0.8378 |
| 4 | TfidfVectorizer + LogisticRegression (balanced) | 0.9805 | 0.9154 | **0.9297** | 0.9225 |
| 5 | TfidfVectorizer(stop_words="english") + LR (balanced) | 0.9786 | 0.9141 | 0.9141 | 0.9141 |

**Model 4 (TF-IDF + balanced LR) has the best spam recall (0.9297)**, catching 119 of 128 spam messages. With Naive Bayes, **counts worked much better than TF-IDF** on this split: spam recall 0.906 vs 0.648 and F1 0.939 vs 0.787. A likely reason is that Multinomial NB is designed for integer counts; TF-IDF values are small fractions, so the fixed smoothing α = 1 is relatively huge and the class prior (87.5 % ham) dominates, pushing borderline messages to ham — hence perfect precision but low recall.

## Task 5 – Confusion matrices

Rows are true labels and columns are predictions (order: ham, spam).

**Model 3 – TF-IDF + LR**

|  | pred ham | pred spam |
|---|---|---|
| true ham | 899 | 1 |
| true spam | 35 | 93 |

**TP = 93, FP = 1, FN = 35, TN = 899.** Very cautious: just one false alarm, but more than a quarter of spam (35/128) gets through.

**Model 4 – TF-IDF + LR, class_weight="balanced"**

|  | pred ham | pred spam |
|---|---|---|
| true ham | 889 | 11 |
| true spam | 9 | 119 |

**TP = 119, FP = 11, FN = 9, TN = 889.** Errors are now split much more evenly between the two types.

## Task 6 – Metrics by hand (model 4)

Using TP = 119, FP = 11, FN = 9, TN = 889:

```
Precision = TP / (TP + FP) = 119 / (119 + 11) = 119 / 130 = 0.9154
Recall    = TP / (TP + FN) = 119 / (119 + 9)  = 119 / 128 = 0.9297
F1        = 2PR / (P + R)  = 2 x 0.9154 x 0.9297 / (0.9154 + 0.9297) = 0.9225
```

All three values **match the spam row of model 4's classification report exactly** (precision 0.9154, recall 0.9297, F1 0.9225).

## Task 7 – Class imbalance (model 3 vs model 4)

`class_weight="balanced"` caught **26 more spam messages** (TP 93 → 119; missed spam 35 → 9) at the cost of **10 extra false alarms** (FP 1 → 11). Weighting the rare spam class about 4× more (4,112 / (2 × 514) ≈ 4.0) moves the decision boundary towards ham, so recall jumps from 0.727 to 0.930 while precision falls from 0.989 to 0.915. Overall F1 improves from 0.838 to 0.923, so on balance it is a good trade for this data.

## Task 8 – What the model learned

| Top spam words (largest +) | weight | Top ham words (most −) | weight |
|---|---|---|---|
| call | +4.98 | me | −2.97 |
| txt | +4.79 | my | −2.50 |
| text | +3.76 | ok | −2.07 |
| uk | +3.37 | that | −2.03 |
| reply | +3.35 | it | −1.94 |
| www | +3.33 | am | −1.69 |
| free | +3.25 | come | −1.62 |
| stop | +3.20 | can | −1.58 |
| 150p | +3.16 | but | −1.57 |
| claim | +3.10 | da | −1.54 |

They make sense: spam words are **calls to action** (call, txt, text, reply, claim), **offers** (free), **links** (www), **prices** (150p = 150 pence per message) and the **opt-out phrase** ("txt STOP"); ham words are personal pronouns and conversational words between friends (me, my, ok, come). Surprising ones: **"uk"** is a top spam signal because much of the spam was collected from a UK forum and mentions UK numbers/sites — a dataset artefact that may not transfer to other countries; **"stop"** is spammy only because of opt-out instructions; and **"da"** is informal Indian/Singaporean English slang ("ok da"), which reflects where the ham messages came from, not a general rule.

## Task 9 – Error analysis (model 4)

Model 4 made 9 missed-spam and 11 false-alarm errors on the test set; the first five of each are printed in `output.txt`.

**Missed spam (FN).** E.g. a football score update ("Goal! Arsenal 4 (Henry…"), a Simpsons quiz, "You will be receiving this week's Triple Echo ringtone shortly", a broken URL "http//tms. widelive.com…". **Pattern:** these are *subscription/content* spam that look like normal content and do **not** contain the typical spam vocabulary (no "call", "txt", "free", "claim"); the broken URL is also split by the tokenizer into meaningless pieces, so "www" is never seen. Two of them sat right at the boundary (p = 0.48–0.50).

**False alarms (FP).** E.g. "Have you heard from this week?", "Why didn't u call on your lunch?", a prepaid account refill notice, "Host-based IDPS for linux systems." **Pattern:** they are **very short** or **transactional** messages that contain one or two spam-associated words ("call", "your", "week", "account", "transaction ID"); with so few words, a single strong spam word dominates the score. Almost all of them have p_spam between 0.5 and 0.65, i.e. weak, borderline decisions, which the balanced class weight pushed over 0.5.

## Task 10 – New messages

| Expected | Message | Predicted | P(spam) |
|---|---|---|---|
| spam | Congratulations! You have won a GBP 500 shopping voucher. Text CLAIM to 80088 now to collect your prize. | spam | 0.988 |
| spam | URGENT: your mobile account will be suspended today. Call 0800 123 456 to verify your details. | spam | 0.911 |
| ham | Hey, are we still meeting at the library at 4? I will bring the notes. | ham | 0.043 |
| ham | Mum says dinner is ready, come home soon and don't forget the bread. | ham | 0.058 |
| ham | Free tonight? We could watch the match at my place, call me when you finish work. | ham | 0.094 |

All five predictions were correct and none was uncertain (no probability between 0.35 and 0.65). The last ham message was a deliberate trap — it contains the strong spam words "free" and "call" — but words like "me", "my" and "tonight" outweighed them, so it stayed at 0.094. The phishing-style message without a prize (0.911) was less confident than the classic prize message (0.988), which suggests the model knows "prize spam" better than "account-security phishing".

## Which model for a phone's spam filter?

For a phone I would choose **model 1 (CountVectorizer + MultinomialNB)**. To follow the rule from Part A (question 2) that the test set must not drive model choice, I made the decision with **5-fold stratified cross-validation on the training set only** (the "EXTRA" sections in `output.txt`):

| Model (5-fold CV, 4,112 training messages, 514 spam) | Spam precision | Spam recall | Spam F1 | False alarms (FP) | Missed spam (FN) |
|---|---|---|---|---|---|
| 1) Count + NB | 0.9588 | 0.9066 | **0.9320** | **20** | 48 |
| 4) TF-IDF + LR balanced, threshold 0.50 | 0.8843 | 0.9222 | 0.9029 | 62 | **40** |
| 4) TF-IDF + LR balanced, threshold 0.65 | 0.9530 | 0.8677 | 0.9084 | 22 | 68 |
| 5) TF-IDF(stop) + LR balanced | 0.8921 | 0.9008 | 0.8964 | 56 | 51 |

Model 1 has the best cross-validated F1, and it raises **about three times fewer false alarms** than model 4 (20 vs 62) while missing only 8 more spam. Even if I raise model 4's threshold to 0.65 to cut its false alarms to 22, it still has more false alarms than model 1 and misses 68 spam against model 1's 48, so model 1 is better on both kinds of error. The test set then confirms this choice rather than making it: model 1 had **TP = 116, FN = 12, FP = 3** against model 4's **TP = 119, FN = 9, FP = 11**, plus the highest test accuracy (0.9854) and F1 (0.9393). On a phone I think a **false alarm is the worse mistake**. A hidden ham could be a bank code, a delivery notice or a message from family that the user never sees, while a missed spam costs only a second to delete. This matches the case study, which measured ham blocked separately because a filter is only usable if it blocks very little real mail. Model 1 is also tiny and fast, which suits a phone.

---

# References

1. Allamanis, M. (2019). The adverse effects of code duplication in machine learning models of code. *Proceedings of the 2019 ACM SIGPLAN Symposium on New Ideas, New Paradigms, and Reflections on Programming and Software (Onward! '19)*. arXiv:1812.06469.
2. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11)*, Mountain View, CA. https://doi.org/10.1145/2034691.2034742
3. Almeida, T. A., & Gómez Hidalgo, J. M. (2011). *SMS Spam Collection v.1 – readme*. UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
4. Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.
5. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
6. Domingos, P., & Pazzani, M. (1997). On the optimality of the simple Bayesian classifier under zero-one loss. *Machine Learning*, 29(2–3), 103–130.
7. Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of IJCAI 2001*, 973–978.
8. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
9. He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 1263–1284.
10. Jurafsky, D., & Martin, J. H. (2025). *Speech and Language Processing* (3rd ed. draft of 12 January 2025), ch. 4 "Naive Bayes, Text Classification, and Sentiment" and ch. 5 "Logistic Regression". https://web.stanford.edu/~jurafsky/slp3/ (in later drafts Naive Bayes moved to Appendix B and logistic regression became ch. 4).
11. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 1–21.
12. King, G., & Zeng, L. (2001). Logistic regression in rare events data. *Political Analysis*, 9(2), 137–163.
13. Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *Proceedings of IJCAI 1995*, 1137–1143.
14. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*, ch. 13 "Text classification and Naive Bayes". Cambridge University Press.
15. McCallum, A., & Nigam, K. (1998). A comparison of event models for Naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*.
16. Molnar, C. (2022). *Interpretable Machine Learning* (2nd ed.), section "Logistic Regression". https://christophm.github.io/interpretable-ml-book/
17. Ng, A. Y., & Jordan, M. I. (2002). On discriminative vs. generative classifiers: A comparison of logistic regression and naive Bayes. *Advances in Neural Information Processing Systems 14*.
18. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
19. Provost, F. (2000). Machine learning from imbalanced data sets 101. *AAAI 2000 Workshop on Imbalanced Data Sets*.
20. Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). Tackling the poor assumptions of Naive Bayes text classifiers. *Proceedings of ICML 2003*, 616–623.
21. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432.
22. Sebastiani, F. (2002). Machine learning in automated text categorization. *ACM Computing Surveys*, 34(1), 1–47.
23. Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management*, 45(4), 427–437.
24. Tsoumakas, G., & Katakis, I. (2007). Multi-label classification: An overview. *International Journal of Data Warehousing and Mining*, 3(3), 1–13.
25. Zhang, H. (2004). The optimality of Naive Bayes. *Proceedings of the 17th International FLAIRS Conference*, 562–567.
