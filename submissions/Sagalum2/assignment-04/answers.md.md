# Assignment 4: Text Classification and Spam Detection

# Part A – Research:&#32;

## 1. Supervised text classification

### Definition

Text classification means giving a piece of text (a document, an email, an SMS) one or more labels from a fixed list of classes (Manning, Raghavan & Schütze, 2008). It is called *supervised* when the computer learns from examples that humans have already labelled. The most common way to build such a system today is supervised machine learning (Jurafsky & Martin, 2026, Appendix B). Some older systems use hand-written rules instead, but rules break easily when the data changes.

The work has two steps:

1. **Training.** The model sees many texts with their correct labels and learns which words or patterns go with which label.
2. **Prediction.** The model sees a new text it has never seen and chooses a label.

Because computers cannot read words directly, each text is first turned into numbers (for example, how many times each word appears). The model then works with these numbers.

### Binary, multiclass and multilabel

The three types differ in how many labels exist and how many a text can receive. Tsoumakas and Katakis (2007) describe them like this: in single-label learning, each example gets exactly one label from a set of labels. If the set has two labels, the problem is binary (they note it is called *filtering* for text). If the set has more than two, it is multiclass. In multilabel classification, an example can get a whole *set* of labels at once.

| Type | How many labels per text? | Real-life example |
| --- | --- | --- |
| **Binary** | Exactly 1, from 2 choices | An SMS app decides if a message is *spam* or *not spam* (ham). |
| **Multiclass** | Exactly 1, from 3 or more choices | A news website puts each article into *one* section: sports, politics, business or health. |
| **Multilabel** | 0, 1 or many, from a list | A news article about a football club's tax problems can get both *sports* and *business* tags. Tsoumakas and Katakis (2007) say text documents often belong to more than one conceptual class. |

A simple way to remember: in multiclass the classes *compete* (only one wins), and in multilabel they *do not compete* (several can be true together). A common way to solve multilabel problems is to train one yes/no classifier for each label (Tsoumakas & Katakis, 2007).

## 2. Train/test split, stratification, duplicates and the test set

### Train/test split

A model that is tested on the same texts it learned from can simply memorise them, and its score will look too good. To avoid this, we cut the data into two parts. The **training set** is used to learn. The **test set** is kept aside and used only to estimate how well the model will work on new messages. For example, `test_size=0.2` puts 20% of the data in the test set. Setting `random_state` to a fixed number makes the random cut repeatable.

### Stratification

In *stratified* splitting, the split keeps the same share of each class in both parts. In scikit-learn, `train_test_split` does this when you pass the labels to `stratify` (scikit-learn developers, n.d.-a), and `StratifiedKFold` does the same for cross-validation by keeping the percentage of each class in every fold (scikit-learn developers, n.d.-b).

Why does this matter? Imagine only 13% of messages are spam. With a purely random split, the test set might happen to contain, say, 8% or 18% spam. A test set with very few spam messages gives a noisy recall score. Stratification removes this luck factor. In my own Part B run, the spam share was 12.67% in training and 12.71% in testing, which are almost the same.

### Why remove duplicates *before* splitting

A duplicate is the same text appearing more than once. Allamanis (2019) describes three kinds: copies inside the training set, copies inside the test set, and **cross-set** copies that appear in both. The cross-set kind is the dangerous one. When the test set contains a message the model has already seen in training, the model only has to remember it. The score then measures memory, not the ability to handle new messages. Allamanis (2019) found that reported scores can be inflated by as much as 100% on duplicated code datasets compared with de-duplicated ones. His data was source code, but the idea is the same for SMS: the test must be new.

Duplicates also hurt in other ways. Copies inside the training set give that message extra weight, and copies inside the test set count the same message several times in the score.

We must remove them *before* the split. If we split first, copies are already spread across both sets and some are already cross-set. Removing duplicates first makes sure every message lives in only one place.

This is not only theory for SMS data. The authors of the SMS Spam Collection later checked it for near-duplicates created by the way the collection was built, and concluded that its construction did not produce them (Gómez Hidalgo, Almeida & Yamakami, 2012). Still, when I counted the file I used in Part B, I found 411 repeated texts, so exact duplicates need to be checked by the person using the data.

### Why the test set must not influence model choices

Every time you look at the test score and then change something (the model, the settings, the features), you are using the test set to make decisions. After many such rounds the model is tuned to that particular test set, and the final score becomes too optimistic. Cawley and Talbot (2010) show that this kind of over-fitting in model selection can be as large as the real differences between algorithms, and that it causes selection bias in the reported performance. The scikit-learn guide gives the same warning for choosing a decision threshold: using the same data for training and for tuning risks over-fitting (scikit-learn developers, n.d.-c).

The usual solution:

- Make choices using **cross-validation or a separate validation set taken from the training data**.
- Look at the test set **once**, at the very end, to report the final result.
- Fit tools such as the vocabulary and TF-IDF weights on the training data only (a `Pipeline` does this automatically), so no information from the test set leaks in. This last point is a general good practice rather than something taken from one specific source above.

## 3. Multinomial Naive Bayes

### How it classifies a text

Naive Bayes is a *generative* classifier. It builds a model of how each class would produce text, and then asks which class most likely produced the message in front of it (Jurafsky & Martin, 2026, Appendix B). The multinomial version uses word counts. In simple steps:

1. **Prior.** From the training data, find how common each class is (for example, 13% spam and 87% ham).
2. **Word probabilities.** For each class, find how likely each word is. For example, "free" is more likely in spam than in ham.
3. **Score a new message.** For each class, combine the prior with the probability of every word in the message. Because many small probabilities are multiplied, programs usually add their logarithms instead to avoid very tiny numbers.
4. **Choose** the class with the higher score.

Words never seen in one class would give a probability of zero and ruin the whole product, so a small amount is added to every count. This is called smoothing, and it is part of the standard method described by Manning et al. (2008, Ch. 13).

### The "naive" assumption

The model assumes that, *once we know the class*, the words are independent of each other: seeing one word tells you nothing about the chance of seeing another (Raschka, 2014). The multinomial model also ignores word position (Manning et al., 2008). Of course, this is not true in real language. For example, "free" and "prize" often appear together in spam. That is why the method is called naive.

### Why it still works well for text

- **Classification only needs the right winner, not exact probabilities.** Domingos and Pazzani (1997) show that the Bayesian classifier can still make the best choice even when the independence assumption is badly broken. They explain that its probability *estimates* are only optimal if independence holds, but the final *class decision* can still be correct. This is why Naive Bayes can be a good classifier while giving poor probability values.
- **Many words give evidence together.** A message with "free", "claim", "call now" and a phone number gets pushed toward spam by many small clues, and a few wrong clues do not change the winner.
- **It needs little data and is fast.** It only needs counts, so it works with small training sets and high-dimensional word features. Raschka (2014) notes that the assumption is often violated in practice, yet Naive Bayes is known to perform well anyway.

A weakness: its probabilities are often too extreme (very close to 0 or 1), so they should not be trusted as real confidence values.

## 4. Logistic Regression

### How it classifies a text

Logistic regression is a *discriminative* classifier: instead of modelling how text is generated, it learns directly which features separate the classes (Jurafsky & Martin, 2026, Appendix B). It works in three steps (Jurafsky & Martin, 2025, Ch. 5):

1. **Features.** Turn the text into numbers, for example one number per word (a count or a TF-IDF value).
2. **Weighted sum.** Multiply each feature by its own weight, add them up, and add a bias term. This sum is called *z*.
3. **Sigmoid.** Pass *z* through the sigmoid function, which squeezes any number into a value between 0 and 1. This value is the probability of the class (for example, spam). If it is above the decision boundary of 0.5, the message is labelled spam.

The weights and bias are learned from the training data by gradient descent, which tries to reduce the cross-entropy loss (Jurafsky & Martin, 2025, Ch. 4).

### What the weights mean

Each word has one weight. The weight shows how important that feature is for the decision. A **positive** weight pushes toward the positive class (spam here), and a **negative** weight pushes toward the other class (ham). A larger absolute value means a stronger push (Jurafsky & Martin, 2025, Ch. 5).

### Using weights to inspect the model

We can look inside the model by pairing each weight with its word from the vocabulary, sorting the list, and reading the strongest words at both ends. This helps in three ways:

- **Sanity check.** Do the top words make sense? Words like "free" and "claim" should lean spam.
- **Finding artefacts.** In my Part B run, the words "lt" and "gt" had strong ham weights. They are leftovers of web-style codes for the `<` and `>` characters in the dataset, not real words, so the model learned something about how the data was written.
- **Explaining errors.** If a message was wrongly flagged, we can see which words pushed it over the line.

Some cautions, based on general understanding of linear models: weights depend on how the features are scaled, words that often appear together can share or split their weight, and a weight shows *association* in the data, not a cause.

## 5. Precision, recall, F1 and accuracy

### The confusion matrix

All basic measures for a binary classifier come from the four counts of the confusion matrix (Saito & Rehmsmeier, 2015). Here spam is the "positive" class.

|  | **Predicted spam** | **Predicted ham** |
| --- | --- | --- |
| **Actually spam** | TP (true positive: spam caught) | FN (false negative: spam missed) |
| **Actually ham** | FP (false positive: real message blocked) | TN (true negative: ham correctly passed) |

### The measures

| Measure | Formula | Plain meaning |
| --- | --- | --- |
| **Accuracy** | (TP + TN) / (TP + TN + FP + FN) | Out of all messages, how many did we get right? |
| **Precision** | TP / (TP + FP) | When the model says "spam", how often is it right? (Also called positive predictive value.) |
| **Recall** | TP / (TP + FN) | Out of all real spam, how much did we catch? |
| **F1** | 2 × precision × recall / (precision + recall) | One number that balances precision and recall (their harmonic mean). |

Precision and recall pull against each other. Catching more spam usually means blocking a few more good messages. F1 is high only when both are reasonably high. The more general F-beta score is also a harmonic mean, and a beta above 1 gives more weight to recall (Saito & Rehmsmeier, 2015).

### Why accuracy can mislead on imbalanced data

Accuracy counts every message equally, so the large class dominates it. A small example (made up by me to show the idea): in 1,000 messages, 50 are spam. A "filter" that calls everything ham gets TN = 950, FN = 50, TP = 0 and FP = 0.

| Measure | Result |
| --- | --- |
| Accuracy | 950 / 1000 = **95%** |
| Recall for spam | 0 / 50 = **0%** |
| F1 for spam | **0** |

The model looks excellent yet catches no spam at all. The same happens with real data. After cleaning, the SMS file I used has about 12.7% spam, so a model that always says "ham" would score about 87% accuracy while being useless. Saito and Rehmsmeier (2015) make a related point: on imbalanced data, the choice of evaluation measure is often underestimated, and precision-based measures give a more informative view than some popular alternatives such as the ROC plot.

So for imbalanced problems, report precision, recall and F1 *for the minority class*, and look at the full confusion matrix.

## 6. Handling class imbalance

When one class is much smaller, a model tends to favour the large class, because that gives low overall error. He and Garcia (2009) review the main answers: change the data (sampling), change the cost of errors (cost-sensitive learning), and related methods. A third, simple idea is to change the decision threshold after training.

| Method | What it does | What you gain | What you pay (trade-off) |
| --- | --- | --- | --- |
| **Class weights** (cost-sensitive learning) | Makes mistakes on the rare class count more in the training loss. In scikit-learn, `class_weight="balanced"` sets weights opposite to class frequency. | No data is added or removed. The model pays more attention to spam. | More false alarms. It is also hard to choose the right costs, because a cost matrix is not always easy to define (He & Garcia, 2009). |
| **Oversampling** (copy or create rare-class examples) | Adds more minority examples. Random oversampling repeats existing ones. SMOTE creates *new, synthetic* minority points between a minority example and its neighbours (Chawla et al., 2002). | The model sees a balanced training set. Chawla et al. (2002) found that combining SMOTE with undersampling gave better ROC-space results than undersampling alone. | Repeating examples can make the model memorise them (over-fitting; this is a general risk I am stating from understanding). Training takes longer. SMOTE was designed with numeric features, so it is less natural for sparse word features. |
| **Undersampling** (remove majority-class examples) | Deletes some ham messages so the classes are closer. | Faster training, balanced data. | Throws away real information, which can hurt the model on the large class. |
| **Threshold moving** | Keeps the trained model but lowers the cut-off for "spam" from the usual 0.5. | Cheap: no retraining. You can slide along the precision/recall trade-off to fit your need. | Higher recall costs lower precision. The threshold must be chosen on separate validation data, or by cross-validation, because tuning on the training data risks over-fitting (scikit-learn developers, n.d.-c). |

Two extra points. First, resampling should only be applied to the *training* data. The test set must keep its natural class balance, otherwise the score no longer describes real use. Second, Zhou and Liu (2006) compared sampling and threshold-moving for neural networks and found that almost all techniques helped on two-class tasks, but most did not help on multiclass tasks, so the best method depends on the problem.

In my Part B experiment, this trade-off was visible. Switching Logistic Regression to `class_weight="balanced"` caught 19 more spam messages but caused 7 more false alarms.

## 7. Case study: SMS spam filtering

**Paper:** Almeida, Gómez Hidalgo and Yamakami (2011), *Contributions to the study of SMS spam filtering: new collection and results*, ACM Symposium on Document Engineering.

**Why this study?** Before it, the main problem for researchers was that there were very few public SMS spam datasets for testing and comparing classifiers. SMS texts are also very short, which can make content-based filters work worse (Almeida et al., 2011, abstract). The authors offered a new real, public and non-encoded collection, which they described as the largest they knew of, and compared several established machine learning methods on it.

### Data

The SMS Spam Collection v.1 contains 5,574 English messages: 4,827 ham (86.6%) and 747 spam (13.4%) (UCI Machine Learning Repository, n.d.; collection read-me file). It was built from four sources:

| Source | Content |
| --- | --- |
| Grumbletext website (UK forum) | 425 spam messages, manually extracted |
| NUS SMS Corpus | 3,375 randomly chosen ham messages |
| Caroline Tagg's PhD thesis | 450 ham messages |
| SMS Spam Corpus v.0.1 Big | 1,002 ham and 322 spam messages |

The data is clearly imbalanced, which makes the issues from Sections 5 and 6 directly relevant.

### Features

The features were based on simple tokenization: the text is split into tokens by punctuation and spaces, and each unique token becomes a feature (Tan, Goharian & Sherr, n.d.). The study used two tokenizer variants, called *tok1* and *tok2*.

### Models compared

The paper compared a range of established methods. Later papers by the same research group list, among others, Support Vector Machines, boosted Naive Bayes, SMO, boosted C4.5, PART, Random Forest, 1-nearest-neighbour and several Naive Bayes variants (Almeida, Gómez Hidalgo & Silva, 2013).

### Results

The abstract of the 2011 paper reports that the Support Vector Machine outperformed the other classifiers, so it can serve as a good baseline for future comparison. The table below shows selected rows from the results list in the follow-up paper by Almeida et al. (2013). SC% is spam caught (recall), BH% is ham blocked (false alarm rate), and MCC is the Matthews correlation coefficient.

| Model + tokenizer | SC% | BH% | Accuracy % | MCC |
| --- | --- | --- | --- | --- |
| SVM + tok1 | 83.10 | 0.18 | 97.64 | 0.893 |
| Boosted Naive Bayes + tok2 | 84.48 | 0.53 | 97.50 | 0.887 |
| Random Forest + tok2 | 65.23 | 0.12 | 95.36 | 0.782 |
| Multinomial Boolean NB + tok1 | 51.87 | 0.00 | 93.72 | 0.695 |
| 1-Nearest-Neighbour + tok2 | 43.81 | 0.00 | 92.70 | 0.636 |
| Basic Naive Bayes + tok1 | 48.53 | 1.42 | 92.05 | 0.600 |

### Summary

- The best models caught about 83–84% of spam while blocking well under 1% of good messages. The follow-up table sorts models by MCC, a measure that uses all four confusion-matrix counts.
- This table supports Section 5. The 1-nearest-neighbour model has 92.70% accuracy, which looks high, yet it catches only 43.81% of spam. Accuracy alone would hide this.
- It also supports Section 6: some models reach 0% blocked ham, but only by letting much more spam through, which is the precision/recall trade-off.
- **Limits:** the collection is small, was gathered from a limited set of sources, and the messages are in English only. Results may not carry over to other languages or to newer kinds of spam. I could not open the full text of the original 2011 paper, so the table above comes from the follow-up paper that gathers results; readers should check each row against the original sources before relying on it.

# Part B – Report: SMS Spam Classification

*All numbers come from my own scripts, `data_processing_practice.py` and `classification_practice.py`. The full printed output is in `output.txt`. Split: `test_size=0.2`, `random_state=7`, stratified on the label.*

## Comparison table (Task 4)

Spam is the positive class. Test set: 1,031 messages, 131 of them spam.

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
| --- | --- | --- | --- | --- |
| 1. CountVectorizer + MultinomialNB | 0.9835 | 0.9750 | 0.8931 | 0.9323 |
| 2. TF-IDF + MultinomialNB | 0.9534 | 1.0000 | 0.6336 | 0.7757 |
| 3. TF-IDF + LogisticRegression | 0.9699 | 0.9902 | 0.7710 | 0.8670 |
| 4. TF-IDF + LogisticRegression (balanced) | 0.9816 | 0.9375 | 0.9160 | 0.9266 |
| 5. TF-IDF (stop words) + LogisticRegression (balanced) | 0.9777 | 0.9219 | 0.9008 | 0.9112 |

## Hand calculation for model 4 (Task 6)

Confusion matrix of model 4: TP = 120, FP = 8, FN = 11, TN = 892.

- Precision = TP / (TP + FP) = 120 / (120 + 8) = 120 / 128 = **0.9375**
- Recall = TP / (TP + FN) = 120 / (120 + 11) = 120 / 131 = **0.9160**
- F1 = 2 × P × R / (P + R) = 2 × 0.9375 × 0.9160 / (0.9375 + 0.9160) = **0.9266**

These match the classification report for spam (0.9375, 0.9160, 0.9266).

## Short answers to tasks 1–10

**1. Explore.** The raw file has 5,582 rows, 20 missing texts and 411 duplicate texts. After fixing the label spellings there are 4,835 ham and 747 spam messages, so spam is 13.38% of the raw data.

**2. Clean and split.** Cleaning removed 431 rows and left 5,151 messages (4,498 ham, 653 spam, 12.68% spam). The training set has 4,120 messages with 12.67% spam, and the test set has 1,031 messages with 12.71% spam. The shares are close because `stratify` makes the split keep the same class share in both parts.

**3. Five pipelines.** All five were trained on the same split, and their classification reports are printed in `output.txt`. The table above summarises them.

**4. Comparison.** Model 4 (TF-IDF + balanced Logistic Regression) has the best spam recall, 0.9160. With Naive Bayes, raw counts worked clearly better than TF-IDF on this split: recall was 0.8931 against 0.6336, and F1 was 0.9323 against 0.7757. TF-IDF Naive Bayes had perfect precision (1.0) but missed more than a third of the spam.

**5. Confusion matrices.**

| Model | TP | FP | FN | TN |
| --- | --- | --- | --- | --- |
| 3. TF-IDF + LogReg | 101 | 1 | 30 | 899 |
| 4. TF-IDF + LogReg (balanced) | 120 | 8 | 11 | 892 |

**6. Metrics by hand.** See the calculation above. My hand results match the classification report exactly, and the script also checks this automatically.

**7. Class imbalance.** `class_weight="balanced"` caught 19 more spam messages (TP went from 101 to 120). It also caused 7 extra false alarms (FP went from 1 to 8). Missed spam fell from 30 to 11, so the trade looks worthwhile if a few more blocked ham messages are acceptable.

**8. What the model learned (model 4).**

| Strongest spam words | Weight | Strongest ham words | Weight |
| --- | --- | --- | --- |
| call | +5.01 | me | −2.98 |
| txt | +4.83 | my | −2.62 |
| text | +3.61 | ok | −2.07 |
| free | +3.47 | that | −1.91 |
| claim | +3.26 | lt | −1.88 |
| stop | +3.22 | gt | −1.87 |
| reply | +3.20 | come | −1.77 |
| mobile | +3.16 | it | −1.66 |
| www | +3.15 | can | −1.64 |
| 150p | +2.96 | how | −1.61 |

Most of these make sense. The spam words are calls to action, premium-rate or shortcode wording and web addresses ("call", "txt", "free", "claim", "www", "150p"). The ham words are personal and casual ("me", "my", "ok", "come"). Two things surprised me: "lt" and "gt" are leftovers of web-style codes for `<` and `>`, so they are data artefacts and not real words, and "call" is the strongest spam word even though real friends also say "call".

**9. Error analysis (model 4).** The model missed 11 spam messages and raised 8 false alarms in the test set.

| Missed spam (predicted ham) | False alarms (ham predicted spam) |
| --- | --- |
| ringtoneking 84484 | Host-based IDPS for linux systems. |
| Sorry I missed your call let's talk when you have the time. I'm on 07090201529 | Have you heard from this week? |
| dating:i have had two of these. Only started after i sent a text to talk sport radio last week. Any connection do you think or coincidence? | Why didn't u call on your lunch? |
| 2/2 146tf150p | I liked the new mobile |
| Goal! Arsenal 4 (Henry, 7 v Liverpool 2 Henry scores with a simple shot from 6 yards from a pass by Bergkamp to give Arsenal a 2 goal margin after 78 mins. | Waiting for your call. |

*Pattern in missed spam:* the spam either looks like normal chat (a friendly sentence with a phone number, a conversational dating message, a football update) or is a very short code with almost no spam words ("ringtoneking 84484", "2/2 146tf150p"). The model relies on typical spam vocabulary, so spam without it slips through.

*Pattern in false alarms:* these are very short, harmless messages that contain words the model links with spam, such as "call" and "mobile". With so few words, one strong spam word can decide the result. For "Host-based IDPS for linux systems." I could not see a clear reason in the text.

**10. New messages (model 4).**

| Message | Intended | Predicted | P(spam) |
| --- | --- | --- | --- |
| CONGRATULATIONS! You have won a FREE $1000 gift card. Click http://claim-prize.example now to claim your reward! | spam | spam | 0.9846 |
| URGENT: Your bank account is suspended. Call 0800 123 456 immediately to verify your details and avoid closure. | spam | spam | 0.8229 |
| Win a free iPhone! Text WIN to 80085 now. Reply STOP to opt out. T&Cs apply. | spam | spam | 0.9886 |
| Hey, are we still meeting for lunch tomorrow? Let me know what time works for you. | ham | ham | 0.0437 |
| I'll be late to the lecture, please save me a seat and send me the slides afterwards. | ham | ham | 0.1182 |

All five predictions were correct and none was uncertain. The bank-account message was the least confident (0.82). My messages are fairly obvious, so this is not a strong test. The error analysis suggests that a polite, chat-style spam message would be harder for this model.

## Which model for a phone's spam filter?

I would choose **model 1, CountVectorizer + MultinomialNB**. On my test split it has the highest accuracy (0.9835) and the highest spam F1 (0.9323), with spam precision of 0.9750 and recall of 0.8931. From these numbers, that means about 117 of 131 spam messages caught and only 3 false alarms among 900 ham messages, whereas model 4 caught 120 spam but raised 8 false alarms (and model 3 raised only 1 false alarm but missed 30 spam). For a phone, I think a **false alarm is the worse mistake**: a real message (a bank code, a delivery notice, a friend) that goes into the spam folder may never be read, while a missed spam message can simply be deleted. Model 1 gives a good balance, catching nearly 9 in 10 spam messages while blocking almost no real ones. If the phone maker wanted to be even more careful about real messages, model 3 would be the safest choice, but it lets through about one spam in four. One caution: I compared the models on a single split of 131 spam messages, so small differences (for example, a few messages) could change with another split; in a real product I would confirm the choice with cross-validation on the training data before using the test set once.

## References

Allamanis, M. (2019). The adverse effects of code duplication in machine learning models of code. *Proceedings of the 2019 ACM SIGPLAN International Symposium on New Ideas, New Paradigms, and Reflections on Programming and Software (Onward!)*. https://arxiv.org/abs/1812.06469

Almeida, T. A., Gómez Hidalgo, J. M., & Silva, T. P. (2013). Towards SMS spam filtering: Results under a new dataset. *International Journal of Information Security Science, 2*(1). https://www.researchgate.net/publication/258514273\_Towards\_SMS\_Spam\_Filtering\_Results\_under\_a\_New\_Dataset

Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11)*, 259–262. https://doi.org/10.1145/2034691.2034742

Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research, 11*, 2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357. https://doi.org/10.1613/jair.953

Domingos, P., & Pazzani, M. (1997). On the optimality of the simple Bayesian classifier under zero-one loss. *Machine Learning, 29*(2–3), 103–130. https://doi.org/10.1023/A:1007413511361

Gómez Hidalgo, J. M., Almeida, T. A., & Yamakami, A. (2012). On the validity of a new SMS spam collection. *Proceedings of the 11th IEEE International Conference on Machine Learning and Applications (ICMLA)*, 240–245.

He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239

Jurafsky, D., & Martin, J. H. (2025). Logistic regression and text classification. In *Speech and Language Processing* (3rd ed. draft, Ch. 4). https://web.stanford.edu/\~jurafsky/slp3/

Jurafsky, D., & Martin, J. H. (2026). Naive Bayes, text classification, and sentiment. In *Speech and Language Processing* (3rd ed. draft, Appendix B). https://web.stanford.edu/\~jurafsky/slp3/B.pdf

Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to information retrieval* (Ch. 13: Text classification and Naive Bayes). Cambridge University Press. https://nlp.stanford.edu/IR-book/

Raschka, S. (2014). Naive Bayes and text classification I: Introduction and theory. arXiv:1410.5329. https://arxiv.org/abs/1410.5329

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

scikit-learn developers. (n.d.-a). *sklearn.model\_selection.train\_test\_split*. https://scikit-learn.org/stable/modules/generated/sklearn.model\_selection.train\_test\_split.html

scikit-learn developers. (n.d.-b). *sklearn.model\_selection.StratifiedKFold*. https://scikit-learn.org/stable/modules/generated/sklearn.model\_selection.StratifiedKFold.html

scikit-learn developers. (n.d.-c). *Tuning the decision threshold for class prediction* (User Guide). https://scikit-learn.org/stable/modules/classification\_threshold.html

Tan, H., Goharian, N., & Sherr, M. (n.d.). *Identifying the pertinent features of SMS spam*. Georgetown University. https://ir.cs.georgetown.edu/downloads/pp052-SMS-SpamDetection-camera-ready.pdf

Tsoumakas, G., & Katakis, I. (2007). Multi-label classification: An overview. *International Journal of Data Warehousing and Mining, 3*(3), 1–13.

UCI Machine Learning Repository. (n.d.). *SMS Spam Collection* \[Data set; dataset by T. A. Almeida & J. M. Gómez Hidalgo\]. https://doi.org/10.24432/C5CC84

Zhou, Z.-H., & Liu, X.-Y. (2006). Training cost-sensitive neural networks with methods addressing the class imbalance problem. *IEEE Transactions on Knowledge and Data Engineering*. https://sci2s.ugr.es/keel/pdf/algorithm/articulo/2006%20-%20IEEE\_TKDE%20-%20Zhou\_Liu.pdf
