# Assignment 4: Classical Classification

## Part A: Research

### 1. Supervised text classification: binary, multiclass and multilabel

Supervised text classification means teaching a model to give a text one or more labels by showing it many texts that already have the right labels. The labelled examples are the training data. The model finds a pattern that links the words in a text to its label, and then it uses that pattern on new texts it has never seen. Jurafsky and Martin describe the same setup: a classifier learns weights from a labelled training set and then predicts labels for new inputs [2].

There are three common shapes of this task.

| Type | What the label looks like | Real life example |
|:---|:---|:---|
| Binary | One of exactly two classes | An SMS is `spam` or `ham`. A phone filter does this for every incoming message |
| Multiclass | One class out of more than two. A text gets one and only one label | A news site sorts each article into one section: sports, health, economy or international. The Swahili news study in question 7 has six such classes |
| Multilabel | Each text can get several labels at once, from none up to all of them | A customer support ticket tagged both "billing" and "login problem". Or a news article tagged both "health" and "economy" |

The scikit learn guide defines multiclass as "a classification task with more than two classes" where each sample is labelled with one class only, and multilabel as labelling each sample with m labels out of n possible classes, where m "can be 0 to n_classes inclusive" [1]. Binary is the simplest case of multiclass, with two classes. A multilabel task is usually handled as one yes or no question per label.

### 2. Train test split, stratification, duplicates and the test set

**The train test split.** If a model is tested on the same texts it learned from, the score tells us nothing. The scikit learn guide calls this "a methodological mistake: a model that would just repeat the labels of the samples that it has just seen would have a perfect score but would fail to predict anything useful on yet unseen data" [3]. So part of the data is held out as a test set. The model never trains on it. We use it once at the end, as a stand in for the new messages the model will meet in real life.

**Stratification.** A random split can, by bad luck, put too much of a rare class in one part. With 12 or 13 percent spam, a lucky or unlucky split could change the spam share a lot in a small test set. A stratified split keeps the class percentages the same in both parts. The scikit learn description of stratified folds says they are made "by preserving the percentage of samples for each class" [4]. In `train_test_split` the `stratify` argument asks for the same thing.

**Why remove duplicates before splitting.** Data leakage means using information in training that would not be available when the model is used. The scikit learn guide says it "results in overly optimistic performance estimates" [6]. A duplicate does exactly that. If the same message is in both parts, the model has already seen the test answer and the score looks better than it is. If we split first and remove duplicates after, the copies are already spread over both parts. This reasoning about duplicates is my own application of the leakage rule, since the scikit learn page does not mention duplicates. The authors of the SMS collection in question 7 also checked their data for near duplicates for the same reason [5]. Cleaning also has to come before the split so that messages that only differ in spaces are caught as copies.

**Why the test set must not influence model choices.** The scikit learn guide says "Test data should never be used to make choices about the model" [6]. When we try several models or settings and keep the one with the best test score, we are tuning on the test set. In the guide's words, "knowledge about the test set can leak into the model and evaluation metrics no longer report on generalization performance" [3]. The score of the chosen model is then too optimistic, because we picked it for scoring well on that exact data. The fix is to choose models with a validation set or with cross validation inside the training set, and to keep the test set for one final check [3].

### 3. Multinomial Naive Bayes

Naive Bayes uses Bayes' rule. For a message, it asks which class is the most likely. It picks the class with the highest value of the prior probability of the class times the likelihood of the message given that class. Jurafsky and Martin say the classifier picks "the class which has the highest product of two probabilities: the prior probability of the class P(c) and the likelihood of the document P(d|c)" [2].

Multinomial Naive Bayes is the version for word counts. For each class it learns how likely each word is among all the words in that class. The scikit learn guide gives the smoothed estimate as (N_yi + alpha) divided by (N_y + alpha times n), where N_yi is how often word i appears in class y, N_y is all the word counts in class y, and n is the vocabulary size [7]. Setting alpha to 1 is called Laplace smoothing. It stops a word that was never seen in one class from making the whole probability zero [7]. Because many small probabilities are multiplied, the calculation is done with logarithms to avoid numbers that are too small for the computer [2].

**The naive assumption.** The model assumes that the words are independent of each other once the class is known. Then the likelihood of the whole message is just the product of the likelihoods of its words [2]. The scikit learn guide writes this as P(x_i given y and all the other words) = P(x_i given y) [7]. This is not true in real language. Words like "free" and "prize" appear together much more than chance. The model also treats the text as a bag, so word position does not matter [2].

**Why it still works well for text.** Three reasons stand out.

1. The classifier only needs to find the class with the highest score. The IR book gives an example where the true probabilities are 0.6 and 0.4 but Naive Bayes outputs about 0.99 and 0.01. The numbers are wrong, but the winner is the same. The book puts it this way: "Correct estimation implies accurate prediction, but accurate prediction does not imply correct estimation" [8].
2. Text has thousands of features and each one adds a small piece of evidence. Errors from the independence assumption often push in the same direction for all classes, so the ranking stays right [8].
3. It is fast to train. It counts words once. It also copes well with many noisy features [8].

The scikit learn guide adds a warning: "although naive Bayes is known as a decent classifier, it is known to be a bad estimator, so the probability outputs from `predict_proba` are not to be taken too seriously" [7].

### 4. Logistic Regression

Logistic Regression gives each feature (here, each word or its TF IDF value) a weight. For one message it adds up the feature values times their weights and adds a bias, called the intercept. Jurafsky and Martin write this as z = w · x + b. The sigmoid function turns z into a number between 0 and 1, which is read as the probability of the positive class. If it is above 0.5, the message gets the positive class. They call 0.5 "the decision boundary" [15].

The weights are learned from the training data by making the predicted probabilities close to the true labels. To avoid overfitting, a penalty on large weights is added. Jurafsky and Martin say the regularization term is "used to penalize large weights" [15]. In scikit learn, `C` is the inverse of the regularization strength, so a smaller `C` means a stronger penalty, and regularization is on by default [9].

**What the weights mean.** A positive weight on a word "provides evidence that the instance being classified belongs in the positive class". A negative weight is evidence for the other class. The size of the weight "represents how important that input feature is to the classification decision" [15]. In a spam model, spam is the positive class, so words like "claim" and "free" should get large positive weights and everyday chat words should get negative weights.

**How to inspect what the model learned.** Match the weight vector to the vocabulary, sort it, and read the words at both ends. Jurafsky and Martin say that looking at the weights "can help us interpret why the classifier made the decision it makes" and that this is "enormously important for building transparent models" [15]. A note from me: the weights only show what the model uses from this data. They are not proof that a word causes spam, and a word can have a big weight just because of how the data was collected.

### 5. Precision, recall, F1, accuracy and imbalance

For a two class problem, we call one class positive. For spam, spam is positive. The confusion matrix counts the four results. In scikit learn, row i is the true class and column j is the predicted class [10]. In the order ham, spam, the matrix is tn, fp, then fn, tp.

| | Predicted spam | Predicted ham |
|:---|:---:|:---:|
| **Actual spam** | TP (spam caught) | FN (spam missed) |
| **Actual ham** | FP (false alarm) | TN (ham passed) |

The scikit learn guide and Jurafsky and Martin give the same formulas [10][2]:

* **Precision** = TP / (TP + FP). Of all the messages flagged as spam, how many were spam.
* **Recall** = TP / (TP + FN). Of all the real spam, how many were caught.
* **F1** = 2 × precision × recall / (precision + recall). This is the harmonic mean of the two [2]. It is high only when both are high.
* **Accuracy** = (TP + TN) / all messages. The share of all messages that were classified correctly [10].

**Why accuracy misleads on imbalanced data.** When one class is very large, a model can score high by always predicting that class. Jurafsky and Martin give an example of a classifier that labels 1,000,000 tweets as "not about pie" and reaches 99.99 percent accuracy, but finds none of the tweets about pie, so its recall is 0. They conclude that accuracy is a poor measure "when the goal is to discover something that is rare" [2]. SMS spam is the same. In my data about 12.5 percent of the messages are spam, so a filter that says ham for everything would be right about 87.5 percent of the time (900 of the 1,028 test messages in Part B) and catch no spam. That is why we read precision, recall and F1 for the spam class.

### 6. Handling class imbalance

He and Garcia reviewed the field and describe the common groups of methods and the metrics used to judge them [12]. Each method trades one thing for another.

| Method | What it does | The trade off |
|:---|:---|:---|
| Class weights | Makes mistakes on the rare class cost more during training. In scikit learn, `class_weight="balanced"` sets weights "inversely proportional to class frequencies" as `n_samples / (n_classes * np.bincount(y))` [9] | The model catches more of the rare class (higher recall), but it flags more of the big class by mistake (lower precision). The predicted probabilities are also shifted |
| Random oversampling | Copies rare class examples until the classes are balanced | No information is lost, but the model sees the same examples again and again, so it can overfit them |
| SMOTE | Makes new synthetic examples of the rare class between existing ones. The authors report that mixing minority oversampling with majority undersampling did better in ROC space than undersampling alone [13] | More variety than plain copies, but the synthetic points may not be realistic texts. It was designed for numeric features, so it is harder to use on sparse word vectors (my note) |
| Undersampling | Throws away examples from the big class | Faster training and balanced classes, but real information is lost |
| Changing the decision threshold | Keeps the model but moves the cut off from the default 0.5. scikit learn says the hard coded cut off rules are "most certainly not ideal for most use cases" and offers `TunedThresholdClassifierCV` to pick a better threshold [11] | No retraining is needed. A lower threshold gives more recall and more false alarms. A higher one gives more precision and more missed spam. It depends on how good the probabilities are |

The scikit learn page uses a medical example for the threshold: doctors want high recall because a missed cancer costs much more than an extra test, so they accept more false positives [11]. The same reasoning applies to deciding which mistake is worse in a spam filter.

### 7. Case study: SMS spam filtering on the SMS Spam Collection

**Paper.** Almeida, T. A., Gómez Hidalgo, J. M. and Silva, T. P. (2013). *Towards SMS Spam Filtering: Results under a New Dataset* [5]. It extends the first collection paper by Almeida, Gómez Hidalgo and Yamakami from 2011 [14]. This is the same collection our course data comes from.

**Data.** The SMS Spam Collection has 5,574 English messages: 4,827 ham (86.6 percent) and 747 spam (13.4 percent). The ham comes from Caroline Tag's PhD thesis (450 messages), a 3,375 message subset of the NUS SMS Corpus, and the SMS Spam Corpus v.0.1 Big (1,002). The spam comes from the Grumbletext website (425 messages) and the SMS Spam Corpus v.0.1 Big (322). In total there are 81,175 tokens, about 14.56 per message: 13.18 for ham and 23.48 for spam, so spam messages are longer. The authors call it the largest SMS spam corpus available at that time [5][14]. They also checked for near duplicates with n gram matching when they merged the parts [5].

**Features.** The text was split into word tokens with two tokenizers. The first starts a token with a printable character followed by letters or digits and splits web addresses at dots. The second splits on spaces, tabs, line breaks, dots, commas, colons and dashes. No stop word removal, no stemming and no dimension reduction was used [5].

**Models compared.** About 18 classifiers, mostly from the WEKA toolkit with default settings: Naive Bayes variants, Logistic Regression, linear SVM, SMO, k nearest neighbours, C4.5, PART, Random Forest, and others. Two baselines were a trivial rejector, which calls everything ham, and an EM clustering method. The first 30 percent of messages (1,674) trained the models and the remaining 3,900 tested them. The measures were Spam Caught (SC, which is recall on spam), Blocked Ham (BH, the share of ham wrongly flagged), accuracy and the Matthews correlation coefficient (MCC) [5].

**Results** (best five and the baseline, from the paper's main table) [5]:

| Classifier | Spam caught % | Blocked ham % | Accuracy % | MCC |
|:---|:---:|:---:|:---:|:---:|
| Logistic Regression, tokenizer 2 | 95.48 | 2.09 | 97.59 | 0.899 |
| SVM, tokenizer 1 | 83.10 | 0.18 | 97.64 | 0.893 |
| Boosted Naive Bayes, tokenizer 2 | 84.48 | 0.53 | 97.50 | 0.887 |
| SMO, tokenizer 2 | 82.91 | 0.29 | 97.50 | 0.887 |
| Boosted C4.5, tokenizer 2 | 81.53 | 0.62 | 97.05 | 0.865 |
| Trivial rejector (all ham) | 0.00 | 0.00 | 86.95 | none |

The top five all reached more than 97 percent accuracy. Logistic Regression had the best MCC and caught the most spam, but the authors point out that "it has blocked more than 2% of legitimate messages, against only 0.18% from the SVM". Since they treat blocking a real message as the worse mistake, they chose the SVM as the best result [5].

**What I take from it.** There are two lessons that I see again in my own results in Part B. First, accuracy hides a lot: the trivial rejector scores 86.95 percent without catching one spam, and the top models are within about 0.6 points of each other, while their spam caught goes from 81.5 to 95.5 percent. Second, a model with higher recall often pays with more false alarms, and which one is "best" depends on the cost of each mistake. A limit of the study is that it used one fixed split (first 30 percent for training), not repeated random splits, so small differences between models should not be over read (my comment).

## Part B: Practical

All results below come from my two scripts, `data_processing_practice.py` and `classification_practice.py`. I ran them in Google Colab and saved the print out in `output.txt`. Spam is the positive class. The split is `test_size=0.2`, `random_state=7`, stratified on the label.

### Task 4: comparison table

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
|:---|:---:|:---:|:---:|:---:|
| 1) CountVectorizer + MultinomialNB | 0.985 | 0.975 | 0.906 | 0.939 |
| 2) TfidfVectorizer + MultinomialNB | 0.956 | 1.000 | 0.648 | 0.787 |
| 3) TfidfVectorizer + LogisticRegression | 0.965 | 0.989 | 0.727 | 0.838 |
| 4) TfidfVectorizer + LogisticRegression, balanced | 0.981 | 0.915 | 0.930 | 0.922 |
| 5) TfidfVectorizer with stop words + LogisticRegression, balanced | 0.979 | 0.914 | 0.914 | 0.914 |

The confusion matrix cells of all five models on the 1,028 test messages (128 spam, 900 ham):

| Model | TP | FP | FN | TN |
|:---|:---:|:---:|:---:|:---:|
| 1 | 116 | 3 | 12 | 897 |
| 2 | 83 | 0 | 45 | 900 |
| 3 | 93 | 1 | 35 | 899 |
| 4 | 119 | 11 | 9 | 889 |
| 5 | 117 | 11 | 11 | 889 |

### Task 6: metrics by hand for model 4

From the confusion matrix of model 4: TP = 119, FP = 11, FN = 9, TN = 889.

* Precision = TP / (TP + FP) = 119 / 130 = 0.9154
* Recall = TP / (TP + FN) = 119 / 128 = 0.9297
* F1 = 2 × 0.9154 × 0.9297 / (0.9154 + 0.9297) = 0.9225
* Accuracy = (TP + TN) / all = (119 + 889) / 1028 = 1008 / 1028 = 0.9805

The classification report shows spam precision 0.915, recall 0.930, F1 0.922 and accuracy 0.981, so my numbers match after rounding. The script also prints `Matches sklearn: True`.

### Short answers

**Task 1: explore.** The raw file has 5,582 rows and two columns. 20 messages have no text and 411 texts are exact copies of another. The labels are messy: besides `ham` (4,822) and `spam` (745), there are spelling variants such as `HAM`, `Ham`, `ham.` and ` ham`. After fixing them there are 4,835 ham and 747 spam, so 13.4 percent of the raw rows are spam.

**Task 2: clean and split.** The cleaning removed 20 rows with no text, decoded the HTML codes in 307 messages (for example `&lt;#&gt;` became `<#>`), fixed extra spaces in 428 messages and then dropped 422 duplicates. That left 5,140 messages: 4,498 ham and 642 spam, which is 12.5 percent spam. The spam share fell from 13.4 percent, so spam was copied more often than ham. The split gave 4,112 training messages (514 spam, 12.5 percent) and 1,028 test messages (128 spam, 12.45 percent). The shares are so close because `stratify` keeps the label share equal in both parts.

**Task 3: five pipelines.** All five were trained on the same training set and tested on the same 1,028 messages. The classification reports show high ham scores for every model (ham recall from 0.988 to 1.000), so the difference between the models is almost all on the spam side. That is why the table in task 4 uses the spam scores.

**Task 4: comparison.** Model 4 (balanced Logistic Regression) has the best spam recall at 0.930. With Naive Bayes, counts did better than TF IDF on this split: spam F1 was 0.939 with counts and 0.787 with TF IDF, and recall was 0.906 against 0.648. The TF IDF version never raised a false alarm (precision 1.000) but missed 45 of the 128 spam messages. I did not test why, but a likely reason is that TF IDF values are small fractions, so the smoothing in Naive Bayes counts for more and pushes the model toward the big ham class.

**Task 5: confusion matrices.** Model 3: TP = 93, FP = 1, FN = 35, TN = 899. Model 4: TP = 119, FP = 11, FN = 9, TN = 889. Model 3 almost never flags a real message but misses more than a quarter of the spam. Model 4 misses very little spam but flags 11 real messages.

**Task 6: metrics by hand.** The calculation above gives precision 0.9154, recall 0.9297 and F1 0.9225 for model 4, and it matches the classification report. Precision is below recall because the 11 false alarms are a larger share of what was flagged (130 messages) than the 9 missed spam messages are of all the spam (128 messages).

**Task 7: class imbalance.** The balanced weights caught 26 more spam messages (93 became 119) and cut the missed spam from 35 to 9. The price was 10 more false alarms (1 became 11). That is about 2.6 extra spam caught for each extra false alarm.

**Task 8: what the model learned.** The 10 strongest spam words are `call`, `txt`, `text`, `uk`, `reply`, `www`, `free`, `stop`, `150p` and `claim`. The 10 strongest ham words are `me`, `my`, `ok`, `that`, `it`, `am`, `come`, `can`, `but` and `da`. Most make sense: the spam words ask the reader to act or point to a price or a web address, and the ham words are everyday talk about the writer. Two things surprised me. `uk` and `150p` show that the model learned the habits of this particular data, which comes from the UK. And plain words like `that`, `it` and `but` rank as strong ham words, so the model also learns the style of normal chatting.

**Task 9: error analysis.** The model missed 9 spam messages and raised 11 false alarms. The missed spam often has no typical spam words: for example a football score alert (`Goal! Arsenal 4 ...`) and a calm line like `You will be receiving this week's Triple Echo ringtone shortly. Enjoy it!`. The false alarms often hold a word that the model links to spam: `Why didn't u call on your lunch?` and `missed your Call` both contain `call`, which has the largest spam weight. Another false alarm is a real automatic message about a prepaid account (`Your account has been refilled successfully ...`), which sounds like the notices that spammers send.

**Task 10: new messages.** I wrote five messages. The two spam messages gave `spam` with probabilities 0.97 (the free gift card text) and 0.85 (the locked bank account text). The two ham messages gave `ham` with spam probabilities 0.11 (about class tomorrow) and 0.04 (dinner at home). My tricky ham message, `Free tonight? Call me when you finish work, I have news`, was called ham but with a spam probability of 0.37, because it has `free` and `call`. So none was wrong, but the tricky one was uncertain, and the bank message at 0.85 was less sure than the gift card one. The probabilities of a balanced model should be read with care, because the class weights shift them toward spam.

### Which model for a phone's spam filter?

I would choose model 1, `CountVectorizer` with Multinomial Naive Bayes, and I would let it send flagged messages to a spam folder and not delete them. It has the best accuracy (0.985) and the best spam F1 (0.939), and it still catches 116 of the 128 spam messages (recall 0.906) with only 3 false alarms among 900 real messages. Model 4 catches a bit more spam (119, recall 0.930) but raised 11 false alarms, almost four times as many. Models 2 and 3 have 0 and 1 false alarms, but they miss 45 and 35 spam messages, which is too much. For a phone, I think a false alarm is the worse mistake. A real message sent to the spam folder can be a bank code, a delivery note or a message from a family member that the person never sees, while a missed spam message is only an annoyance that the person can delete. The authors of the SMS collection judged it the same way when they preferred the SVM that blocked 0.18 percent of ham over the Logistic Regression that blocked more than 2 percent [5]. I would be careful with the result, because it comes from one split with only 128 spam messages in the test set, so a difference of a few messages could change. Before I trust it I would repeat the test with cross validation on the training data and look at the false alarms again.

## References

[1] scikit learn developers. User guide, "Multiclass and multioutput algorithms" (version 1.9). https://scikit-learn.org/1.9/modules/multiclass.html

[2] Jurafsky, D. and Martin, J. H. *Speech and Language Processing*, draft. Appendix B, "Naive Bayes, Text Classification, and Sentiment" (draft of August 2026), sections on Naive Bayes classifiers and on evaluation with precision, recall and F measure. https://web.stanford.edu/~jurafsky/slp3/B.pdf

[3] scikit learn developers. User guide, "Cross validation: evaluating estimator performance" (version 1.9). https://scikit-learn.org/1.9/modules/cross_validation.html

[4] scikit learn developers. API documentation for `StratifiedKFold` (version 1.9). https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.StratifiedKFold.html

[5] Almeida, T. A., Gómez Hidalgo, J. M. and Silva, T. P. (2013). Towards SMS Spam Filtering: Results under a New Dataset. https://researchgate.net/profile/Tiago-Almeida-16/publication/258514273_Towards_SMS_Spam_Filtering_Results_under_a_New_Dataset/links/0c96052877c0b0251c000000/Towards-SMS-Spam-Filtering-Results-under-a-New-Dataset.pdf

[6] scikit learn developers. "Common pitfalls and recommended practices", section on data leakage (version 1.9). https://scikit-learn.org/1.9/common_pitfalls.html

[7] scikit learn developers. User guide, "Naive Bayes" (version 1.7). https://scikit-learn.org/1.7/modules/naive_bayes.html

[8] Manning, C. D., Raghavan, P. and Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. Section "Properties of Naive Bayes". https://nlp.stanford.edu/IR-book/html/htmledition/properties-of-naive-bayes-1.html

[9] scikit learn developers. API documentation for `LogisticRegression`, parameters `class_weight` and `C`. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

[10] scikit learn developers. User guide, "Metrics and scoring: quantifying the quality of predictions" (version 1.0), sections on accuracy, the confusion matrix, and precision, recall and F measure. https://scikit-learn.org/1.0/modules/model_evaluation.html

[11] scikit learn developers. User guide, "Tuning the decision threshold for class prediction" (version 1.9). https://scikit-learn.org/1.9/modules/classification_threshold.html

[12] He, H. and Garcia, E. A. (2009). Learning from Imbalanced Data. *IEEE Transactions on Knowledge and Data Engineering*, 21(9), 1263 to 1284. https://doi.org/10.1109/TKDE.2008.239

[13] Chawla, N. V., Bowyer, K. W., Hall, L. O. and Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321 to 357. https://arxiv.org/abs/1106.1813

[14] Almeida, T. A., Gómez Hidalgo, J. M. and Yamakami, A. (2011). Contributions to the study of SMS Spam Filtering: New Collection and Results. *Proceedings of the 2011 ACM Symposium on Document Engineering (DocEng 2011)*. Dataset description: https://homepage.cs.uiowa.edu/~cremer/courses/cs1210/hw/hw4/readmeSMScollection.txt

[15] Jurafsky, D. and Martin, J. H. *Speech and Language Processing*, draft. Chapter 4, "Logistic Regression and Text Classification" (August 2025 draft). https://web.stanford.edu/~jurafsky/slp3/old_aug25/4.pdf
