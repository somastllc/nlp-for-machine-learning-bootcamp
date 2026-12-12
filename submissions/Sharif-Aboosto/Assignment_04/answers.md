# Assignment 4 – Classical Classification

## Part A – Research
### 1. Supervised text classification

Definition. Supervised text classification is the task of learning a function that maps a piece of text (a document, sentence, e-mail or SMS) to one or more labels from a predefined set, using a collection of examples whose correct labels are already known (Sebastiani, 2002; Manning, Raghavan & Schütze, 2008, ch. 13). It is "supervised" because the training data carries the answers: the algorithm adjusts its parameters so that its predictions agree with the human-assigned labels, and it is then used to label new, unseen texts. In practice a classifier has two parts: a representation step that turns raw text into numbers (e.g. word counts or TF-IDF vectors), and a learning algorithm (e.g. Naive Bayes or Logistic Regression) that finds a decision rule in that numeric space.

#### Types of classification.

Type Definition	Real-life example

Binary Exactly two mutually exclusive classes; each text gets one of them.	SMS/e-mail spam filtering: each message is spam or ham (Almeida et al., 2011).
Multiclass	More than two classes, but each text gets exactly one.	Routing customer-support tickets to Billing, Technical, Shipping or Account; or language identification.
Multilabel	Each text may receive any subset of the labels (zero, one or several).	Tagging news articles with topics: one Reuters story can be both economy and politics (Lewis et al., 2004; Tsoumakas & Katakis, 2007).

Multiclass problems are often solved by combining binary classifiers (one-vs-rest) or by models with a softmax output; multilabel problems are often decomposed into one independent binary classifier per label ("binary relevance"), which is simple but ignores correlations between labels (Tsoumakas & Katakis, 2007).

### 2. Train/test split, stratification, duplicates and test-set discipline

Train/test split. To estimate how well a model will perform on future data, we hold back part of the labelled data. The model is fitted only on the training set, and its performance is measured once on the test set, which simulates unseen data (Hastie, Tibshirani & Friedman, 2009, ch. 7). A common ratio is 80/20.

Stratification. A random split can, by chance, give the test set a different class mix from the training set. This matters most for rare classes: with ~13% spam, an unlucky split could under-represent spam in the test set and make the metrics unstable. Stratified splitting samples within each class separately so that both sets keep (almost exactly) the original class proportions.

Why remove duplicates before splitting. If the same message appears twice, a random split can put one copy in training and the other in testing. The model then is "tested" on a text it has effectively memorised, so the test score is inflated. This is a form of data leakage: information from the evaluation data reaches training (Kaufman et al., 2012; Kapoor & Narayanan, 2023). SMS spam is especially prone to this because spam campaigns send identical text to many people; in our course dataset 422 of 5,582 messages (7.6%) were duplicates once surrounding spaces were trimmed.

Why the test set must never influence model choices. Every decision made by looking at test results (choosing the vectoriser, tuning C, picking a threshold, selecting "the best" of five models) fits the model a little more to that particular test set. After enough such choices, the test score is no longer an unbiased estimate of future performance; it is optimistically biased (Cawley & Talbot, 2010). Model selection should use a separate validation set or cross-validation on the training data, and the test set should be used once, at the end. (In this assignment we compare models on the test set for teaching purposes; in a real project that comparison would be done with cross-validation.)

### 3. Multinomial Naive Bayes

How it classifies. Multinomial Naive Bayes (MNB) is a generative probabilistic model. It treats a document as a bag of words drawn from a class-specific word distribution. Using Bayes' rule, it picks the class c that maximises

P(c | d) ∝ P(c) · ∏ P(wᵢ | c)^{nᵢ}

where P(c) is the class prior (the share of training documents in class c), P(wᵢ | c) is the probability of word wᵢ in class c, and nᵢ is how often the word occurs in the document (McCallum & Nigam, 1998; Manning et al., 2008, ch. 13). The word probabilities are estimated from training counts with Laplace (add-one) smoothing, so that a word never seen in a class does not make the whole product zero. In practice the computation is done with logarithms, turning the product into a sum: the score for each class is log-prior plus the sum of word log-likelihoods, which makes MNB a linear classifier in log space.

The "naive" assumption. MNB assumes that, given the class, each word occurs independently of every other word and of its position. This is clearly false for language ("free" and "prize" co-occur; "New" predicts "York").

Why it still works. Several reasons are given in the literature:

Classification needs the right ranking, not correct probabilities. Domingos and Pazzani (1997) showed that Naive Bayes can be optimal under zero-one loss even when the independence assumption is badly violated, because errors in the probability estimates often do not change which class has the highest score. Its probabilities are typically over-confident, but the arg-max is often right.
Dependencies can cancel out. Zhang (2004) showed that what matters is how dependencies are distributed between classes; if they push both classes in similar ways, they cancel.
Low variance with many features and little data. MNB has very few parameters per word and needs no iterative optimisation, so it learns well from small training sets; Ng and Jordan (2002) showed that generative models like NB approach their (higher) asymptotic error faster than discriminative models.
Text signal is spread across many words. Many weakly informative words each add a little evidence, which suits an additive log-score.

### 4. Logistic Regression for text

How it classifies. Logistic Regression (LR) is a discriminative model: rather than modelling how documents are generated, it directly models P(class | features). Each document is a feature vector x (e.g. TF-IDF values). LR computes a weighted sum z = w·x + b and passes it through the sigmoid σ(z) = 1/(1 + e^−z) to obtain a probability between 0 and 1 (Jurafsky & Martin, 2024, ch. 5). With the default threshold, the message is labelled positive (spam) when σ(z) ≥ 0.5, i.e. when z ≥ 0. The weights are learned by minimising cross-entropy (log loss) on the training set, usually with L2 regularisation to prevent huge weights on rare words; in scikit-learn this is the default, with strength controlled by C (Pedregosa et al., 2011).

Meaning of the weights. Each feature (word) has one weight. Because z is the log-odds of the positive class, a weight wⱼ says how much the log-odds of spam change when feature j increases by one unit, holding the other features fixed:

large positive weight → the word is evidence for spam;
large negative weight → the word is evidence for ham;
near zero → the word carries little information.

exp(wⱼ) is the multiplicative change in the odds of spam.

Using weights to inspect the model. Sorting the vocabulary by weight and listing the top positive and negative words is a simple, global explanation of what the model has learned. It is useful for (a) sanity checks (do the top words make sense to a human?), (b) spotting dataset artefacts – words that predict the label only because of how the data was collected – and (c) explaining decisions to users. Caveats: weights are only comparable if features are on similar scales (TF-IDF helps), correlated words can share or split weight, and regularisation shrinks weights, so they show association learned by this model, not causation (Molnar, 2022, ch. 5).

### 5. Precision, recall, F1 and accuracy

All four metrics come from the confusion matrix of a binary classifier, taking spam as the positive class:

	Predicted spam	Predicted ham
Actual spam	TP (spam caught)	FN (spam missed)
Actual ham	FP (false alarm)	TN (ham passed)
Metric	Formula	Question it answers
Accuracy	(TP + TN) / (TP + TN + FP + FN)	What share of all predictions is correct?
Precision	TP / (TP + FP)	When the model says "spam", how often is it right?
Recall (sensitivity)	TP / (TP + FN)	Of all the real spam, how much did it catch?
F1	2 · P · R / (P + R)	Harmonic mean of precision and recall; high only if both are high.

(Sokolova & Lapalme, 2009; Manning et al., 2008, ch. 8.)

Why accuracy misleads on imbalanced data. When one class dominates, accuracy is mostly determined by the majority class. In our cleaned data 87.5% of messages are ham, so a "classifier" that labels every message as ham reaches 87.5% accuracy while catching zero spam – recall = 0 and F1 = 0. More subtly, two models can have similar accuracy but very different behaviour on the minority class: our model 3 has 96.5% accuracy but misses 27% of the spam (35 of 128). Precision, recall and F1 for the minority class, and precision–recall analysis more generally, reveal this, which is why they are preferred for imbalanced problems (Saito & Rehmsmeier, 2015; He & Garcia, 2009).

### 6. Methods for handling class imbalance

Imbalance makes a learner optimise mainly for the majority class, so the minority class gets low recall (He & Garcia, 2009). Common remedies:

Method	How it works	Trade-off
Class weights (cost-sensitive learning)	Errors on the minority class get a larger weight in the loss. In scikit-learn, class_weight="balanced" sets each class weight to n_samples / (n_classes × n_in_class) (Pedregosa et al., 2011).	Usually raises minority recall but lowers precision (more false alarms). No data is added or removed, so it is cheap, but the predicted probabilities are no longer calibrated to the true class frequencies (Elkan, 2001; King & Zeng, 2001).
Random oversampling	Duplicate minority examples until classes are balanced.	Keeps all information, but exact copies encourage over-fitting to those examples; must be done on the training set only, after the split, or it leaks into the test set.
Random undersampling	Remove majority examples.	Fast and simple, but throws away potentially useful data, which increases variance.
Synthetic oversampling (SMOTE)	Create new minority points by interpolating between a minority example and its nearest minority neighbours (Chawla et al., 2002).	Less over-fitting than copying, but for sparse text vectors the synthetic points may not correspond to any realistic message, and it can blur the class boundary when the classes overlap.
Moving the decision threshold	Keep the model but label a message spam when P(spam) ≥ t, with t chosen (on validation data) to fit the costs, rather than 0.5.	No retraining; gives a smooth precision/recall trade-off along the PR curve. Requires reasonably ranked probabilities and a validation set; choosing t on the test set is leakage.

All of these move the same underlying trade-off: catching more of the minority class (higher recall) almost always costs more false positives (lower precision). The right balance depends on the relative cost of each error type (Elkan, 2001).

### 7. Case study – Almeida, Gómez Hidalgo & Yamakami (2011; extended 2013)

Data. The authors built the SMS Spam Collection, the same dataset we use in Part B. It contains 5,574 English SMS messages – 4,827 ham (86.6%) and 747 spam (13.4%) – combined from public sources: spam reported by UK users on the Grumbletext website, ham from the NUS SMS Corpus (largely Singaporean students) and from a PhD thesis, plus an earlier SMS spam corpus (Almeida et al., 2011; Almeida et al., 2013).

Features. Messages were represented as bags of tokens. Two tokenisers were compared: tok1 (tokens start with a printable character and domain names are split at dots) and tok2 (split on spaces, tabs, dots, commas, colons and dashes). No stop-word removal or stemming was applied, because in short SMS texts such words can carry information.

Models compared. Many classifiers, mostly with WEKA defaults: seven Naive Bayes variants (basic, multinomial term-frequency, multinomial Boolean, Bernoulli, Boolean, Gaussian, flexible Bayes), boosted NB, Logistic Regression, a multilayer perceptron, linear SVM and SMO, k-nearest neighbours (k = 1, 3, 5), C4.5, boosted C4.5, PART, Random Forest and a minimum-description-length classifier, against trivial baselines. The first 30% of the data (1,674 messages) was used for training and the remaining 70% for testing. Metrics were spam caught (SC, i.e. recall), ham blocked (BH, the false-positive rate), accuracy and Matthews correlation coefficient (MCC).

Results (2013 extended version, selected rows).

Classifier + tokeniser	Spam caught	Ham blocked	Accuracy	MCC
Linear SVM + tok1	83.10%	0.18%	97.64%	0.893
Logistic Regression + tok2	95.48%	2.09%	97.59%	0.899
Boosted NB + tok2	84.48%	0.53%	97.50%	0.887
Bernoulli NB + tok1	54.03%	0.00%	94.00%	0.711

The authors chose linear SVM as the recommended baseline. Logistic Regression actually had a slightly higher MCC and caught far more spam, but it blocked more than 2% of legitimate messages; because the authors regard blocking a real message as the worse error, they preferred SVM. Most plain Naive Bayes variants caught only about half the spam in their setup.

Relevance to Part B. The study shows the same two lessons we see in our own results: (1) accuracies cluster around 97%, so accuracy alone barely separates the models, and (2) the real choice is a trade-off between missed spam and false alarms, which must be decided from the use case. Our much better NB results are mainly explained by our larger training share (80% vs 30%), the removal of duplicates, and scikit-learn's tokenisation.

## Part B – Practical

All numbers below come from output.txt, produced by data_processing_practice.py (input: the course file dataset/sms_spam.csv) and classification_practice.py (split: test_size=0.2, random_state=7, stratify=label).

Comparison table (Task 4)
Model	Accuracy	Spam precision	Spam recall	Spam F1
1. Count + MultinomialNB	0.9854	0.9748	0.9062	0.9393
2. TF-IDF + MultinomialNB	0.9562	1.0000	0.6484	0.7867
3. TF-IDF + LogReg	0.9650	0.9894	0.7266	0.8378
4. TF-IDF + LogReg (balanced)	0.9815	0.9225	0.9297	0.9261
5. TF-IDF(stop words) + LogReg (balanced)	0.9796	0.9213	0.9141	0.9176
Hand calculation for model 4 (Task 6)

Confusion matrix of model 4: TP = 119, FP = 10, FN = 9, TN = 890.

Precision = TP / (TP + FP) = 119 / (119 + 10) = 119 / 129 = 0.9225
Recall = TP / (TP + FN) = 119 / (119 + 9) = 119 / 128 = 0.9297
F1 = 2 × 0.9225 × 0.9297 / (0.9225 + 0.9297) = 0.9261
Accuracy = (119 + 890) / 1028 = 0.9815

All four values match scikit-learn's classification_report (the script prints match=True for each).

### Answers to Tasks 1–10

#### Task 1 – Explore. 
The raw file has 5,582 rows, 20 messages with missing text and 422 duplicate texts (extra copies, after trimming surrounding spaces). The label column was messy – besides ham and spam it contained variants such as "HAM ", "Ham", "ham.", " ham" and "Spam " (15 rows) – so the script normalises them (trim spaces, lower-case, drop the trailing full stop). After that there are 4,835 ham and 747 spam messages, so 13.38% of messages are spam.

#### Task 2 – Clean and split. 
Removing the 20 rows with missing text and 422 duplicates leaves 5,140 messages (12.49% spam). The training set has 4,112 messages (514 spam, 12.50%) and the test set 1,028 messages (128 spam, 12.45%). The shares are almost identical because stratify=label splits each class separately in the same 80/20 ratio; the tiny difference comes only from rounding to whole messages.

#### Task 3 – Five pipelines. 
All five models were trained on the same split, and their classification reports are in output.txt. Every model scores above 95% accuracy, but spam recall ranges from 0.65 to 0.93, which shows how much the ham class dominates accuracy.

#### Task 4 – Comparison. 
Model 4 (TF-IDF + balanced LogReg) has the best spam recall, 0.9297 (119 of 128 spam caught). With Naive Bayes, counts worked much better than TF-IDF on this split: spam F1 0.939 vs 0.787 and recall 0.906 vs 0.648. TF-IDF NB became extremely cautious (precision 1.0 but missed 35% of spam); a likely reason is that TF-IDF shrinks the values of frequent spam words such as "call", "free" and "txt", so the word evidence is too weak to overcome the strong ham prior (87.5%) in a model designed for counts.

#### Task 5 – Confusion matrices. 
Model 3: TP = 93, FP = 1, FN = 35, TN = 899. Model 4: TP = 119, FP = 10, FN = 9, TN = 890. Model 3 is very conservative (only one false alarm but 35 misses), whereas model 4 makes the two kinds of error roughly equal.

#### Task 6 – Metrics by hand. 
See the calculation above: precision 0.9225, recall 0.9297, F1 0.9261 and accuracy 0.9815, all matching the classification report.

#### Task 7 – Class imbalance. 
class_weight="balanced" caught 26 more spam messages (TP 93 → 119; missed spam 35 → 9) at the cost of 9 extra false alarms (FP 1 → 10). With balanced weights each spam training example counts about 4.0 times and each ham about 0.57 times (4,112 / (2 × 514) and 4,112 / (2 × 3,598)), which pushes the decision boundary towards ham. Recall rose from 0.73 to 0.93 while precision fell from 0.99 to 0.92 – the usual trade-off.

#### Task 8 – What the model learned. 
The top spam words are call, txt, text, uk, www, reply, free, stop, 150p, claim; the top ham words are me, my, ok, that, it, lt, gt, am, come, but. These make sense: spam words are calls to action ("call", "txt", "reply", "claim"), offers ("free"), prices per message ("150p"), links ("www"), the UK origin of the spam and opt-out text ("text STOP"), while ham words are personal pronouns and casual chat. The surprising ones are "lt" and "gt": they are leftovers of the HTML codes &lt; and &gt; that appear in the ham source corpus, so the model learned a data-collection artefact rather than real language, which would not help on new phones.

#### Task 9 – Error analysis. 
Missed spam: the missed spam messages mostly avoid the classic spam vocabulary and imitate other kinds of text – a movie quiz, a horoscope-style message, a customer complaint written in capitals, and a ringtone delivery notice ("You will be receiving this week's Triple Echo ringtone shortly"). Because the model relies on keywords such as "free", "txt" and short codes, spam that looks like ordinary content slips through. False alarms: the false alarms are very short ham messages that contain one spam-associated word – "Waiting for your call." (p = 0.944), "I liked the new mobile", "Why didn't u call on your lunch?". In a short message one strong word dominates the score because there is little other text to balance it, and "call" is the model's top spam word.

#### Task 10 – New messages. 
The two classic spam messages (cash prize, free iPhone) were classified as spam with p(spam) = 0.988 and 0.981, and both ham messages were correctly ham (0.035 and 0.082). No prediction was wrong, but the phishing-style message "Hi, I'm from your bank's security team. Please confirm your account details..." was labelled spam with only p(spam) = 0.586, so it is uncertain. It has none of the typical spam vocabulary of this dataset (prize, txt, 150p), which shows the model may struggle with modern phishing that it never saw in training.

Which model for a phone's spam filter?

For a phone I would choose model 1, CountVectorizer + MultinomialNB. On my split it has the highest accuracy (0.985) and the highest spam F1 (0.939), and it catches nearly as much spam as the best-recall model (116 vs 119 of 128) while raising far fewer false alarms: with precision 0.975 it wrongly flagged only 3 of 900 real messages, compared with 10 for model 4 and 10 for model 5. I think a false alarm is the worse mistake for a phone, because a hidden real message (a bank code, a family member's "waiting for your call") can have serious consequences and the user may never see it, whereas a missed spam message is only an annoyance that the user can delete. Naive Bayes is also small and fast, which suits a phone. Before deploying it I would confirm the choice with cross-validation on the training data instead of this single test set, tune the decision threshold on validation data, and retrain on recent messages so that modern phishing (like my uncertain bank message) is covered.

## References

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. In Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11) (pp. 259–262). ACM. https://doi.org/10.1145/2034691.2034742

Almeida, T. A., Gómez Hidalgo, J. M., & Silva, T. P. (2013). Towards SMS spam filtering: Results under a new dataset. International Journal of Information Security Science, 2(1), 1–18.

Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. Journal of Machine Learning Research, 11, 2079–2107.

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. Journal of Artificial Intelligence Research, 16, 321–357.

Domingos, P., & Pazzani, M. (1997). On the optimality of the simple Bayesian classifier under zero-one loss. Machine Learning, 29(2–3), 103–130. https://doi.org/10.1023/A:1007413511361

Elkan, C. (2001). The foundations of cost-sensitive learning. In Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI) (pp. 973–978).

Hastie, T., Tibshirani, R., & Friedman, J. (2009). The elements of statistical learning (2nd ed.). Springer.

He, H., & Garcia, E. A. (2009). Learning from imbalanced data. IEEE Transactions on Knowledge and Data Engineering, 21(9), 1263–1284.

Jurafsky, D., & Martin, J. H. (2024). Speech and language processing (3rd ed. draft), chapters 4 (Naive Bayes) and 5 (Logistic Regression). https://web.stanford.edu/~jurafsky/slp3/

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 6(4), 1–21.

King, G., & Zeng, L. (2001). Logistic regression in rare events data. Political Analysis, 9(2), 137–163.

Lewis, D. D., Yang, Y., Rose, T. G., & Li, F. (2004). RCV1: A new benchmark collection for text categorization research. Journal of Machine Learning Research, 5, 361–397.

Manning, C. D., Raghavan, P., & Schütze, H. (2008). Introduction to information retrieval. Cambridge University Press (ch. 8 and 13).

McCallum, A., & Nigam, K. (1998). A comparison of event models for naive Bayes text classification. In AAAI-98 Workshop on Learning for Text Categorization (pp. 41–48).

Molnar, C. (2022). Interpretable machine learning (2nd ed.). https://christophm.github.io/interpretable-ml-book/

Ng, A. Y., & Jordan, M. I. (2002). On discriminative vs. generative classifiers: A comparison of logistic regression and naive Bayes. In Advances in Neural Information Processing Systems 14 (pp. 841–848).

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLOS ONE, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

Sebastiani, F. (2002). Machine learning in automated text categorization. ACM Computing Surveys, 34(1), 1–47.

Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. Information Processing & Management, 45(4), 427–437.

Tsoumakas, G., & Katakis, I. (2007). Multi-label classification: An overview. International Journal of Data Warehousing and Mining, 3(3), 1–13.

Zhang, H. (2004). The optimality of naive Bayes. In Proceedings of the 17th International Florida Artificial Intelligence Research Society Conference (FLAIRS 2004) (pp. 562–567). AAAI Press.