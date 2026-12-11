# Assignment 6: Sentiment Analysis

## Part A: Research

### 1. Sentiment analysis at three levels

Jurafsky and Martin define sentiment analysis as "the categorization of sentiment, the positive or negative orientation that a writer expresses toward some object" [3]. Liu is more exact about what an opinion is: "a positive or negative view, attitude, emotion or appraisal on f from an opinion holder", where f is the feature, or aspect, of the thing being judged [1]. So a full opinion has three parts: who holds it, what it is about, and how positive or negative it is.

Liu describes three levels at which the task can be done [1]. I use a hotel for every example.

| Level | What it decides | Example |
|:---|:---|:---|
| Document level | The general sentiment of the author in a whole opinionated text [1] | A full guest review that says "Lovely stay, I would come back" is positive overall |
| Sentence level | First whether a sentence is subjective or objective, then, if it is subjective, whether it is positive or negative [1] | "The hotel has 120 rooms" is objective and has no sentiment. "The staff were rude" is subjective and negative |
| Aspect level | Which features the writer commented on, and what the opinion on each one is [1] | In "The location was perfect but the room was tiny", the location is positive and the room is negative |

The levels fit different needs. The document level is the simplest, and it is the level of my practical work: one review in, one score out. But it hides the mixed review above, where the overall result of a document level model would sit somewhere in the middle and tell the hotel nothing about what to fix. Liu also points out that subjective sentences are only a part of the sentences that carry opinions, because an objective sentence can still imply one (for example "the room has no window") [1].

### 2. Classification, regression and ordinal targets

**The difference.** A classification model predicts one label from a fixed list, such as `positive` or `negative`. A regression model predicts a number on a scale, such as a review score of 7.4. Pang and Lee note that multi class sentiment classification "can also be naturally formulated as a regression problem" [2].

**When to predict a class, and when a number.**

* Predict a class when the output leads to a decision with a few outcomes, for example to flag a review for a manager, to send it to a team, or to count how many reviews are positive. It also fits when the labels come from people as categories, and the exact distance between them does not matter.
* Predict a number when the degree matters: to rank reviews from worst to best, to follow the average satisfaction of a hotel over months, or to choose your own cut off later (for example "everything under 5 is urgent") without retraining. A number keeps more information than a label.

**Ordinal targets.** Star ratings are ordered categories. Four stars is above three stars, but nobody guarantees that the step from one to two stars is the same size as the step from four to five. They can be treated either way, and both ways lose something.

* As classification, the model treats the ratings as unrelated labels. Predicting 2 stars for a 3 star review is a mistake of the same size as predicting 5 stars. This ignores the order.
* As regression, the model gets the order and the distances, so a miss by one star is a smaller error than a miss by three. But it assumes that the steps are equal, and it gives answers such as 3.4 that must be rounded if a star count is needed.

Pang and Lee studied this problem on movie reviews. They treat the labels as points in a metric space, where "three stars" is closer to "four stars" than to "one star" [4]. They also mention ordinal regression, which "only considers the ordering on labels, rather than any explicit distances between them", as a third way [4]. In their human test, two readers could always tell two reviews apart when the ratings were three or more notches apart, but only 69 percent of the time when they were one notch apart [4]. So neighbouring ratings are hard to separate even for people, which is another reason to prefer an error measure that gives credit for being close. My hotel data has 36 different score values between 2.5 and 10, which is too fine for a class per score, so a number is the natural target.

### 3. Linear Regression on TF IDF features, and why it overfits

A TF IDF matrix has one column for each word (or word pair) and one row for each review. Linear Regression learns one weight for each column, plus an intercept. To predict, it multiplies each TF IDF value of a review by the weight of its word, adds all of them up, and adds the intercept. The scikit learn guide says that it fits the weights "to minimize the residual sum of squares between the observed targets in the dataset, and the targets predicted by the linear approximation", written as the minimum over w of the squared length of (Xw − y) [7]. A word with a positive weight pushes the predicted score up, and a word with a negative weight pushes it down.

**Why it overfits when there are more word features than examples.** Each weight is a free number that the model can set. If a review is a row of the table and a word is a column, a model with more columns than rows has more free numbers than facts to explain. James and co authors write that when the number of features p is larger than the number of examples n, "there is no longer a unique least squares coefficient estimate", and that when p is close to n, "the least squares estimates will be extremely variable" [10]. A tiny example: with 3 reviews and 10 words, many different sets of weights can fit the three training scores exactly, so the training error can be zero even if the weights are nonsense. In real text it gets worse when word pairs are used, because most of them appear in only one or two reviews. A word pair that appears in one review alone can get exactly the weight needed to fix the error of that review, which is memorizing and not learning a pattern. The result is a model with a very small error on the training reviews and a large error on new ones. The scikit learn guide adds that when columns are strongly related to each other, the least squares estimate "becomes highly sensitive to random errors in the observed target, producing a large variance" [7].

### 4. Regularization, Ridge and Lasso

Regularization means adding a penalty for large weights to the thing the model tries to minimize, so the model must balance fitting the training data against keeping the weights small. A model with small weights is simpler and less able to memorize noise.

**Ridge (L2).** Ridge keeps the squared error and adds the sum of the squared weights times a number alpha. The scikit learn guide writes it as the minimum over w of ‖Xw − y‖² + α‖w‖², and says "the complexity parameter α ≥ 0 controls the amount of shrinkage: the larger the value of α, the greater the amount of shrinkage" [7]. With alpha at zero, Ridge is the same as ordinary Linear Regression. With a very large alpha, all weights are pushed close to zero, and the model predicts nearly the same score for every review. In the language of James and co authors, a larger penalty means "decreased variance but increased bias" [10]. The best alpha is in between, and it is chosen by trying a grid of values and picking the one with the smallest cross validation error [10]. Ridge shrinks weights toward zero, but it does not set them exactly to zero, so every word keeps a small weight.

**Lasso (L1).** Lasso uses the sum of the absolute values of the weights as its penalty. The scikit learn guide writes its objective as (1 / 2n) × ‖Xw − y‖² + α‖w‖₁ and calls it a linear model "that estimates sparse coefficients, i.e., it is able to set coefficients exactly to zero" [7]. James and co authors say the same thing: the L1 penalty has the effect of "forcing some of the coefficient estimates to be exactly equal to zero" [10].

| | Ridge (L2) | Lasso (L1) |
|:---|:---|:---|
| Penalty | Sum of squared weights | Sum of absolute weights |
| Effect on weights | Shrinks all of them toward zero | Shrinks them and sets many exactly to zero |
| Result for text | Keeps all words, each with a small weight | Keeps a short list of words, which is easier to read |
| Role of alpha | Larger alpha means more shrinkage | Larger alpha means more shrinkage and more zeros |

A note from me: the same name `alpha` does not mean the same size in the two models, because scikit learn divides the Lasso error term by two times the number of examples and does not do this for Ridge [7]. So the values of alpha cannot be compared directly between them.

### 5. MAE, RMSE, R² and baselines

Let y be the true score, ŷ the predicted score, ȳ the mean of the true scores, and n the number of examples. The formulas below are the ones given in the scikit learn guide [8].

* **MAE** (mean absolute error) = (1 / n) × Σ |y − ŷ|. The average size of the miss, in score points.
* **MSE** (mean squared error) = (1 / n) × Σ (y − ŷ)².
* **RMSE** (root mean squared error) is the square root of the MSE. It is "a measure in the same units as the target variable" [8].
* **R²** = 1 − Σ (y − ŷ)² / Σ (y − ȳ)². The guide says it "represents the proportion of variance (of y) that has been explained by the independent variables in the model" [8].

**When RMSE is more useful than MAE.** RMSE squares each error before averaging, so one big miss counts much more than several small ones. A miss of 3 points counts as much as nine misses of 1 point. This is the better measure when large errors are much worse than small ones. MAE treats every point of error the same, and it is the easier one to explain: "on average we are 0.9 points off". If RMSE is much larger than MAE, a few large errors are hiding behind a good average.

**Negative R².** R² compares the model to a very simple one. The scikit learn documentation says a constant model that always predicts the average y "would get an R² score of 0.0" and that the score "can be negative (because the model can be arbitrarily worse)" [9]. So a negative R² means the model is worse than just predicting the mean of the data. This is possible on a test set, for example when an overfitted model makes large errors on new data.

**Why compare with a baseline.** An error number has no meaning by itself. An MAE of 0.9 sounds small, but if predicting the same number for everybody gives an MAE of 1.3, the model only improved things a little. The scikit learn guide offers dummy estimators for this: `DummyRegressor` with the `mean` or `median` strategy always predicts the mean or the median of the training scores and ignores the text [8]. The guide's table says that the mean is the best constant for squared error and the median is the best constant for absolute error [8]. So with skewed scores the two baselines can disagree, and the fair one for MAE is the median.

### 6. Challenges in sentiment analysis, and negation

**Negation.** Pang and Lee write that "handling negation can be an important concern in opinion and sentiment related analysis" [2]. A bag of words model sees `good` in `not good` and counts it as a positive word. Liu adds a warning: "negation words must be handled with care because not all occurrences of such words mean negation", with "not only … but also" as an example [1].

**Mixed opinions.** A review can praise one thing and criticize another, and the order can matter. Pang and Lee write that "order effects can completely overwhelm frequency effects", with an example where positive words dominate but the last sentence makes the overall sentiment negative [2]. Pang, Lee and Vaithyanathan give a related example: "How could anyone sit through this movie?" contains no single word that is clearly negative [5].

**Sarcasm.** "Sarcasm and irony can be quite difficult to detect" [2]. A sarcastic review such as "Great, another night with no hot water" has a positive word and a negative meaning, and word counts see only the positive word.

**Domain differences.** Liu writes that "sentiment classification is highly sensitive to the domain from which the training data is extracted", and shows the word `unpredictable`, which is negative for steering in a car review and positive for a plot in a movie review [1]. Pang and Lee say the same [2]. A model trained on hotel reviews may be wrong on restaurant reviews.

**One method for negation: the NOT tag.** Pang, Lee and Vaithyanathan "added the tag NOT to every word between a negation word and the following punctuation mark", an idea they took from Das and Chen [5]. Example: `The breakfast was not good, but the staff were great` becomes `the breakfast was not NOT_good , but the staff were great`, and a longer one such as `I did not like the room` becomes `I did not NOT_like NOT_the NOT_room`. Now `NOT_good` is a different feature from `good`, and the model can learn that it is negative.

**Its limitation.** The tag is based on punctuation and not on grammar, so it does not know how far the negation reaches. Wiegand and co authors say "a negation does not negate every word in a sentence", and that tagging every word up to the next punctuation mark is "not only linguistically inaccurate but also increases the feature space with more sparse features" [6]. In `I did not like the room`, the tag lands on `the` and `room` too. The same survey notes that Pang and co authors found only a small improvement from the extra features [6]. And a plain flip of polarity misses strength, since "not bad" and "good" may have the same direction but not the same strength [6].

### 7. Case study: predicting a rating from review text

**Paper.** Pang, B. and Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales. *Proceedings of the 43rd Annual Meeting of the Association for Computational Linguistics (ACL 2005)* [4]. I did not find a study with hotel reviews or an African language that I could check, so I use this early and well known study of rating prediction. It is on movie reviews in English.

**Task.** Rating inference: predict how many stars the author gave, instead of only positive or negative. The authors treat the ratings as points on a scale, where neighbouring ratings are closer to each other [4].

**Data.** Four collections of movie reviews, each written by a single author, with 1,770, 902, 1,307 and 1,027 reviews. Explicit rating words and objective sentences were removed. The labels were grouped into 3 classes (negative, middle, positive) and into 4 classes. A fifth rating category had too few reviews (about 5 percent), so those were merged into the next class [4]. They also used a larger set of 5,394 reviews from 496 authors for an extra test, but the authors say they were not confident about those labels [4].

**Models compared.** All built with SVM light default settings [4]:

* One versus all (OVA): one binary SVM classifier for each rating label.
* Regression: a linear SVM regression, with the number predicted and then turned into a label.
* Metric labeling: a method that adjusts the output of the first two so that similar reviews get similar labels. The similarity was based on the percentage of positive sentences in a review.

I could not confirm from the text I read what exact word features the SVMs used, so I do not describe them.

**Results.** The measure was accuracy with 10 fold cross validation. For the three class task, "OVA significantly outperforms regression for all four authors" [4]. Metric labeling improved the results in both settings [4]. On the larger 496 author set (whose labels the authors doubted), the three class accuracies were: baseline 52.4 percent, regression 61.4, regression with metric labeling 61.5, OVA 65.4, OVA with metric labeling 66.3. For four classes they were 38.8, 51.9, 52.7, 53.8 and 54.6 percent [4]. The paper shows its main comparison as plots, not as numbers in the text, so I only quote what I could read.

**What I take from it, and its limits.** Treating ratings as ordered gives some gain (metric labeling), but a plain classifier was strong, and which of the two ways works better depends on the number of classes. The study has limits: each data set has one author, which removes differences between how authors use the scale, but the authors call this a "serious issue" for real data with many authors. They also report no agreement between human labelers, and they tested only supervised learning [4]. It also predicts accuracy on 3 or 4 classes and not a fine score, so it does not give an error in points like MAE.

## Part B: Practical

All results below come from my two scripts, `data_processing_practice.py` and `regression_practice.py`. I ran them in Google Colab and saved the print out in `output.txt`. The split is `test_size=0.2`, `random_state=7`, and every model uses `TfidfVectorizer(ngram_range=(1, 2), min_df=2)` unless the task says otherwise. In all error numbers, a smaller value is better, except for R², where a larger value is better.

### Task 5: comparison table

| Model | Train MAE | Test MAE | Test RMSE | Test R² | Gap (test MAE minus train MAE) |
|:---|:---:|:---:|:---:|:---:|:---:|
| 1) TF IDF + LinearRegression | 0.030 | 2.003 | 2.600 | −1.500 | 1.973 |
| 2) TF IDF + Ridge alpha=0.1 | 0.264 | 1.007 | 1.305 | 0.370 | 0.743 |
| 3) TF IDF + Ridge alpha=1 | 0.600 | 0.897 | 1.177 | 0.488 | 0.297 |
| 4) TF IDF + Ridge alpha=10 | 0.890 | 0.943 | 1.232 | 0.439 | 0.053 |
| 5) TF IDF with stop words + Ridge alpha=1 | 0.633 | 0.930 | 1.220 | 0.450 | 0.297 |

The two baselines from task 3, on the same test set:

| Baseline | Test MAE | Test RMSE | Test R² |
|:---|:---:|:---:|:---:|
| Always the training mean (8.368) | 1.315 | 1.645 | 0.000 |
| Always the training median (8.8) | 1.257 | 1.697 | −0.065 |

### Task 6: metrics by hand

Model 3, first five test reviews. The error is the prediction minus the true score.

| Review | True score | Predicted | Error | Absolute error | Squared error |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 8.8 | 8.459 | −0.341 | 0.341 | 0.116 |
| 2 | 9.6 | 8.806 | −0.794 | 0.794 | 0.630 |
| 3 | 2.9 | 5.719 | 2.819 | 2.819 | 7.947 |
| 4 | 9.6 | 9.243 | −0.357 | 0.357 | 0.127 |
| 5 | 7.1 | 9.550 | 2.450 | 2.450 | 6.001 |

* MAE = (sum of absolute errors) / 5 = 6.76 / 5 = 1.3519
* RMSE = square root of ((sum of squared errors) / 5) = square root of (14.821 / 5) = square root of 2.9642 = 1.7217

`mean_absolute_error` gave 1.3519 and `root_mean_squared_error` gave 1.7217 on the same five reviews, so my numbers match (the script prints `Matches sklearn: True`).

### Short answers

**Task 1: explore.** The raw file has 30,000 rows and no missing values. It has 2,262 `No Positive` and 7,914 `No Negative` placeholders. The score has 36 different values between 2.5 and 10, with a mean of 8.382 and a median of 8.8. The median is above the mean, so most scores are high and a thin tail of low scores pulls the mean down.

**Task 2: clean and split.** The row counts after each step were: 30,000 at the start, 30,000 after dropping missing values, joining the texts and fixing spaces, 29,983 after removing 17 empty reviews, and 29,379 after removing 604 duplicates. The script emptied 2,272 positive and 7,965 negative texts, which is a few more than the placeholders, because some texts were already blank. The split gave 23,503 training reviews (mean score 8.368) and 5,876 test reviews (mean 8.382). I do not use `stratify` because the target is a number and not a class. A stratified split needs a few classes with enough members, and this target has 36 score values, some of them rare. With so many reviews, a random split already gives almost the same mean in both parts.

**Task 3: baselines.** The median baseline has the lower MAE (1.257 against 1.315), and the mean baseline has the lower RMSE (1.645 against 1.697). The median is the number that gives the smallest absolute error, and the mean is the number that gives the smallest squared error. The scores are skewed (the mean 8.368 is below the median 8.8), so the median sits closer to a typical review and wins on MAE, while the mean is better at limiting the big misses that RMSE punishes.

**Task 4: five pipelines.** All five models were trained on the same 23,503 reviews. Model 1 has 61,286 features, more than twice as many as training reviews, and it has a train MAE of 0.030 and a test MAE of 2.003. The Ridge models are all much better on the test set, with test MAE between 0.897 and 1.007, against the baseline of 1.257.

**Task 5: comparison.** Model 1, plain Linear Regression, overfits most: its training MAE is 0.030, its test MAE is 2.003, and its test R² is −1.5, which is worse than the baseline mean. As alpha grows (0.1, 1, 10) the gap between test and train MAE shrinks (0.743, 0.297, 0.053), because the training error rises (0.264, 0.600, 0.890) while the test error first falls and then rises again (1.007, 0.897, 0.943). I picked alpha = 1 because it had the lowest test MAE, and that is a problem: the test set was used to make a choice, so the test score of that model is no longer a fair estimate for new data. The proper way is to choose alpha with cross validation inside the training data (or a separate validation set), and to use the test set only once at the end.

**Task 6: metrics by hand.** On these five reviews the MAE is 1.3519 and the RMSE is 1.7217, and both match scikit learn. The RMSE is larger because two reviews (3 and 5, with errors of 2.819 and 2.450) make up 13.948 of the total squared error of 14.821, which is about 94 percent. Squaring makes these two big misses count much more than the three small ones.

**Task 7: clipping.** The lowest prediction of model 3 is 1.747, and the highest is 11.6. One prediction is below 2.5 and 302 are above 10, and no real score can be outside that range. After clipping, MAE went from 0.8971 to 0.8835, RMSE from 1.1765 to 1.1703, R² from 0.4881 to 0.4936, and the share of predictions within 1 point from 64.77 to 65.11 percent. Clipping helped a little. Every true score is between 2.5 and 10, so a prediction outside that range is always farther from the truth than the edge, and moving it to the edge can only reduce the error. The gain is small because only about 5 percent of the predictions were outside the range.

**Task 8: negation.** Model 3 predicted 7.04, 4.85 and 5.32 for my three negated reviews, and model 5 predicted 8.70, 8.58 and 9.23. The English stop word list contains `not`, so model 5 removes it, and the bigram `not good` is not a feature in model 5 (it is one in model 3). For `The room was not clean`, model 5 only sees `room` and `clean`, which look like praise, so it predicts 8.58. Model 3 keeps `not` and the word pairs, so it lowers the scores. Even so, model 3 gave 7.04 for `The breakfast was not good`, which is not as low as I expected.

**Task 9: what the model learned.** The most negative words are `rude`, `dirty`, `not`, `terrible`, `worst`, `poor`, `bad`, `nothing everything`, `broken` and `horrible`. The largest positive ones are `excellent`, `amazing`, `perfect`, `beautiful`, `not to`, `great`, `fantastic`, `best`, `not far` and `fault`. Most make sense. The surprising word is `fault`, with a positive weight of +2.425, and the 229 training reviews that contain it have a mean score of 9.159, against 8.368 for all. The three examples show why: guests write `Could not fault our stay at all`, `Can t fault the hotel` and `Couldn t fault it for the price`, which are praise. The model sees only the word, not the negation around it, so it learned that `fault` goes with high scores. The positive weights of `not to` and `not far` come from similar phrases.

**Task 10: error analysis.** The model pulls its predictions toward the middle. Reviews with a true score of 2.5 get an average prediction of 6.53, and reviews with a true score near 10 get 9.09. The biggest overestimates are low scores with short or odd text, for example `Nothing Every thing` (true 3.3, predicted 9.13) and `Cruel uncompromising booking staff` (true 2.5, predicted 8.13), which has no strong negative word. The biggest underestimates are high scores with a short complaint, for example `No regrigerator` (true 9.6, predicted 4.96) and `bed sheaths were not clean` (true 9.2, predicted 4.68). The text and the score do not always agree: a guest can mention one small problem and still give a very high score, or write polite words and give a very low score.

**Task 11: new reviews.** Model 3 gave my two positive reviews 10.0 and 10.0, my two negative reviews 3.75 and 5.37, and my mixed review 7.41. All of them are in the right direction. The most surprising was Negative 2 (`The air conditioning was broken and nobody fixed it. Terrible value for the price`), which got 5.37, although `broken` and `terrible` have large negative weights, and it scored higher than I thought. Both positive reviews sit at exactly 10.0, the top of the scale, because the predictions are clipped there.

### Would I use model 3 to find unhappy guests, and is an MAE of about 0.9 good enough?

I would use model 3 as a first filter, but not on its own, and an MAE of about 0.9 is not good enough for this job. The number itself is a real improvement: the clipped MAE is 0.8835 against 1.257 for the best baseline, and R² is 0.49. But 0.9 is an average over all reviews, and most reviews are happy and easy to predict. The average hides that the error is largest where the hotel needs it. Guests with a true score of 2.5 get an average prediction of 6.53, guests with a 3 get 5.99, and guests with a 4 get 6.40, so a really unhappy guest usually looks like a middle one. Only 65.11 percent of the clipped predictions are within 1 point of the true score. For this use, I think overestimating a score is the worse mistake. When the model says 9 for a guest who gave 3, as it did for `Nothing Every thing`, an unhappy person is never seen and gets no answer from the hotel. Underestimating only costs a staff member a minute to read a review that was fine, like `No regrigerator`, which scored 9.6 but was predicted 4.96. So I would set the alarm level generously, and let a person read every flagged review. I would also add a rule for the words with the strongest weights, such as `rude`, `dirty` and `terrible`, or train a classifier for the target "unhappy guest" directly, since the model is weak at the low end. Before using it, I would choose alpha with cross validation, because I chose it here with the test set, and I would check how many truly unhappy guests it catches at the chosen level.


## References

[1] Liu, B. Sentiment Analysis and Subjectivity. Chapter in the *Handbook of Natural Language Processing*, 2nd edition (the copy I read does not print the year or publisher). https://www.cs.uic.edu/~liub/FBS/NLP-handbook-Liub-final.pdf

[2] Pang, B. and Lee, L. (2008). Opinion Mining and Sentiment Analysis. *Foundations and Trends in Information Retrieval*, 2(1 to 2), 1 to 135. https://www.ccs.neu.edu/home/vip/teach/IRcourse/IR_surveys/omsa.pdf

[3] Jurafsky, D. and Martin, J. H. *Speech and Language Processing*, draft. Chapter 4, "Logistic Regression and Text Classification" (August 2025 draft). https://web.stanford.edu/~jurafsky/slp3/old_aug25/4.pdf

[4] Pang, B. and Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales. *Proceedings of ACL 2005*. https://arxiv.org/abs/cs/0506075

[5] Pang, B., Lee, L. and Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. *Proceedings of EMNLP 2002*. https://arxiv.org/abs/cs/0205070

[6] Wiegand, M., Balahur, A., Roth, B., Klakow, D. and Montoyo, A. (2010). A survey on the role of negation in sentiment analysis. *Proceedings of the Workshop on Negation and Speculation in Natural Language Processing*, pages 60 to 68. https://aclanthology.org/W10-3111/

[7] scikit learn developers. User guide, "Linear Models" (Ordinary Least Squares, Ridge regression, Lasso). https://scikit-learn.org/stable/modules/linear_model

[8] scikit learn developers. User guide, "Metrics and scoring: quantifying the quality of predictions" (version 1.7), regression metrics and dummy estimators. https://scikit-learn.org/1.7/modules/model_evaluation.html

[9] scikit learn developers. API documentation for `r2_score` (version 1.9). https://scikit-learn.org/1.9/modules/generated/sklearn.metrics.r2_score.html

[10] James, G., Witten, D., Hastie, T. and Tibshirani, R. *An Introduction to Statistical Learning*. Chapter 6, "Linear Model Selection and Regularization". Read through course notes that quote it: https://stat153.berkeley.edu/spring-2026/build/Ch6_Regularization-5e007e3f9a3a640e16d9179054e1ed39.pdf
