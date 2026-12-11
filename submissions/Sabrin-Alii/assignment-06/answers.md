# Assignment 6 – Sentiment Analysis

## Part A – Research

### 1. What is sentiment analysis?

Sentiment analysis is a natural language processing task that identifies opinions, feelings, evaluations, or attitudes expressed in text. It can identify whether an opinion is positive or negative, and some systems also estimate its strength or predict a numerical rating (Liu, 2012; Pang & Lee, 2008).

- **Document-level:** The system gives one overall sentiment to a complete document or review. For example, a hotel may receive one overall positive label for a long review that mostly praises its location, rooms, and staff.
- **Sentence-level:** The system identifies the sentiment expressed in an individual sentence. For example, in the sentence “The room was clean, but the Wi-Fi was slow,” the first part is positive and the second part is negative.
- **Aspect-based:** The system identifies the particular feature being discussed and the sentiment about that feature. For example, a hotel review may express positive sentiment about the staff, negative sentiment about breakfast, and neutral sentiment about the location.

These levels answer different questions: the overall opinion, the opinion in each sentence, and the opinion about each feature or aspect (Liu, 2012).

### 2. Classification and regression

**Classification** predicts a category, such as positive, neutral, or negative. **Regression** predicts a numerical value, such as a review score of 7.8. A sentiment task should use classification when the intended result is a label, and regression when the distance between predicted and actual values matters (for example, predicting how many rating points a review deserves).

Star ratings are ordinal because their order matters: five stars indicate a more positive rating than four stars. They can be treated as classes, but ordinary classification does not automatically treat a one-star mistake as smaller than a four-star mistake. They can also be treated numerically with regression, where predicting 4.5 instead of 5 is a smaller error than predicting 1.5. Regression is useful when the rating scale has meaningful numerical distances, although it assumes those distances can be treated approximately equally. An ordinal model is another option when the order matters but equal spacing is not a safe assumption (Pang & Lee, 2008; James et al., 2023).

### 3. Linear Regression with TF-IDF and overfitting

TF-IDF converts each review into a sparse numerical vector. Each column represents a word or phrase, and its value reflects how important that term is in the review compared with the collection of reviews. With unigrams and bigrams, features may include both a single word such as `clean` and a two-word phrase such as `very clean` (scikit-learn, n.d.-a).

Linear Regression learns one coefficient for each feature. It predicts a review score by adding the intercept to the weighted TF-IDF values: \(\hat y = \beta_0 + \sum_j x_j\beta_j\). When there are more features than training reviews, the model may fit the training data extremely closely without learning patterns that generalize to new reviews. Many word features are also rare or correlated, which can make the estimated coefficients unstable and increase the difference between training and test error (James et al., 2023).

### 4. Regularization: Ridge and Lasso

Regularization adds a penalty to the regression objective so that the model does not rely too heavily on very large coefficients. **Ridge regression (L2)** minimizes the residual sum of squares plus a penalty on the squared coefficients: \(\text{RSS} + \alpha\sum_j\beta_j^2\). It shrinks coefficients toward zero, usually without making them exactly zero. The `alpha` parameter controls the penalty strength: a larger value produces more shrinkage, while a value that is too large can make the model underfit. Ridge was developed as a response to unstable least-squares estimates when predictors are correlated (Hoerl & Kennard, 1970; scikit-learn, n.d.-b).

**Lasso (L1)** uses the sum of the absolute coefficient values: \(\text{RSS} + \alpha\sum_j|\beta_j|\). It can force some coefficients to become exactly zero, so it can perform feature selection. Ridge usually keeps all features with smaller weights, while Lasso can produce a simpler model with fewer active features (Tibshirani, 1996).

### 5. Regression metrics and baselines

Let \(y_i\) be the true score, \(\hat y_i\) the predicted score, and \(n\) the number of reviews.

- **Mean Absolute Error (MAE):** \(\displaystyle MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|\). It is the average absolute prediction error in score points.
- **Root Mean Squared Error (RMSE):** \(\displaystyle RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}\). It also uses score points, but squaring errors makes large mistakes count more.
- **Coefficient of determination (R²):** \(\displaystyle R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat y_i)^2}{\sum_{i=1}^{n}(y_i-\bar y)^2}\), where \(\bar y\) is the mean true score. A value of 1 is perfect; 0 is equivalent to predicting the test-set mean as a reference; a negative value means the model performs worse than that constant-mean reference on the evaluated data (scikit-learn, n.d.-c, n.d.-d, n.d.-e).

RMSE is especially useful when very large prediction errors are more costly than several small errors, because squaring gives large errors greater influence. A model should be compared with a simple baseline, such as always predicting the training mean or median, to check whether its text features genuinely improve prediction. The baseline must be calculated from training data only so the test data do not influence the model-building process.

### 6. Challenges in sentiment analysis

Four important challenges are **negation, mixed opinions, sarcasm, and domain differences**. Negation can reverse a word's polarity: “clean” is positive, but “not clean” is negative. Mixed opinions occur when one review praises one aspect and criticizes another, such as friendly staff but poor Wi-Fi. Sarcasm can express the opposite of the literal words, as in “Wonderful, another hour waiting for check-in.” Domain differences matter because a word can have different meanings in different contexts; for example, “unpredictable” may be positive when describing a story but negative when describing hotel service (Pang & Lee, 2008; Wiegand et al., 2010).

One method for handling negation is **negation-scope marking**. After detecting a negation word, a system marks the words inside its scope, for example changing “not clean” into `NOT_clean`. This keeps the negation information attached to the affected word. The limitation is that detecting the exact scope is difficult: punctuation, clauses, expressions such as “not only,” implicit negation, and double negatives can confuse a simple rule-based method (Wiegand et al., 2010).

### 7. Case study: predicting hotel ratings from online reviews

Nikolić, Stojanović, and Marjanović (2026) studied hotel-rating prediction using 26,675 Booking.com reviews from 819 hotels; 26,384 reviews remained after their cleaning process. They used a chronological training, validation, and test split, and compared a TF-IDF Ridge baseline with recurrent neural networks and transformer models. Their text representation included unigram and bigram TF-IDF features, while additional experiments used reliability and review-related features such as repetition, review length, and the difference between title and review sentiment.

Their strongest classical model, TF-IDF Ridge with reliability features, achieved an MAE of 0.5913 and an R² of 0.7182. DistilBERT achieved the best overall reported result, with an MAE of 0.4370, RMSE of 0.6979, and R² of 0.8217. The study also showed that overall rating accuracy and the ability to detect low-rated reviews are not exactly the same goal. Its results are useful evidence that text can predict hotel scores, but they should not be compared directly with this assignment's results because the data preparation, split strategy, and model inputs differ (Nikolić et al., 2026).

---

## Part B – Practical

### Task 1: Explore the raw data

The CSV contains **30,000 rows** and has no missing values in the three required columns. It contains 2,262 `No Positive` placeholders and 7,914 `No Negative` placeholders; there are **36 different score values**, and the mean `Reviewer_Score` is **8.382**.

### Task 2: Clean and split

After replacing placeholders, joining the two review fields, and normalizing whitespace, 30,000 rows remained. Removing 17 empty reviews and 604 duplicate review texts left **29,379 cleaned reviews**; the 80/20 split produced 23,503 training reviews (mean 8.368) and 5,876 test reviews (mean 8.382). We did not use `stratify` because the target is a numerical review score rather than a class label.

### Task 3: Baselines

The mean baseline had MAE **1.3149** and RMSE **1.6445**. The median baseline had MAE **1.2569** and RMSE **1.6968**, so the median had the lower MAE because the median minimizes absolute error, while the mean is more closely connected to squared-error minimization.

### Task 4: Five regression pipelines

All five models used the required unigram-and-bigram TF-IDF representation with `min_df=2`, except that Model 5 additionally removed English stop words. The models were fitted on the same training split, and their training MAE, test MAE, test RMSE, and test R² are reported in the comparison table below.

### Task 5: Compare models and overfitting

| Model | Training MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| 1. TF-IDF + LinearRegression | 0.0298 | 2.0025 | 2.5999 | -1.4996 |
| 2. TF-IDF + Ridge (alpha=0.1) | 0.2643 | 1.0075 | 1.3048 | 0.3704 |
| 3. TF-IDF + Ridge (alpha=1) | 0.6004 | **0.8971** | **1.1765** | **0.4881** |
| 4. TF-IDF + Ridge (alpha=10) | 0.8902 | 0.9430 | 1.2319 | 0.4388 |
| 5. TF-IDF + Ridge (alpha=1, English stop words) | 0.6334 | 0.9304 | 1.2195 | 0.4501 |

Model 1 overfits the most: its training MAE is only 0.0298, but its test MAE rises to 2.0025 and its R² is negative. As Ridge `alpha` increases from 0.1 to 1 to 10, the training/test MAE gap decreases from 0.7431 to 0.2966 to 0.0528, showing stronger regularization; however, alpha=10 has a slightly worse test MAE than alpha=1. Choosing alpha by repeatedly checking the test set makes the test set part of model selection and can give an overly optimistic final estimate; proper tuning should use cross-validation or a validation set within the training data, then evaluate once on the untouched test set.

### Task 6: Hand calculation of MAE and RMSE

For the first five test reviews, the error is calculated as prediction minus true score. The absolute errors are averaged for MAE, and the squared errors are averaged and square-rooted for RMSE.

| Review | True score | Model 3 prediction | Error | Absolute error | Squared error |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.800 | 8.459 | -0.341 | 0.341 | 0.116 |
| 2 | 9.600 | 8.806 | -0.794 | 0.794 | 0.630 |
| 3 | 2.900 | 5.719 | 2.819 | 2.819 | 7.947 |
| 4 | 9.600 | 9.243 | -0.357 | 0.357 | 0.127 |
| 5 | 7.100 | 9.550 | 2.450 | 2.450 | 6.001 |

The hand-calculated MAE is **1.351928**, and the hand-calculated RMSE is **1.721681**. Both values exactly match the corresponding scikit-learn calculations on the same five reviews.

### Task 7: Clip predictions to the rating scale

Model 3's raw test predictions ranged from **1.7472** to **11.6000**, outside the valid 2.5–10 scale. After clipping, MAE improved from 0.8971 to **0.8835**, RMSE improved from 1.1765 to **1.1703**, and R² improved from 0.4881 to **0.4936**; 65.11% of clipped predictions were within one point of the true score. Clipping helped slightly because it corrected 303 predictions that were outside the possible rating range, although it cannot fix errors that remain inside the range.

### Task 8: Negation and stop-word removal

Model 3 keeps English stop words and Model 5 removes them; `not` is present in Model 3's learned vocabulary but absent from Model 5's vocabulary. For “The hotel room was not clean and the bathroom smelled bad,” Model 3 predicted 5.470, while Model 5 predicted 6.903, showing how removing `not` can make a negative phrase look more positive. The effect is not always in one direction because removing stop words also changes other words and phrases in the TF-IDF representation.

### Task 9: What the model learned

Model 3 gave strongly negative weights to words such as `rude` (-5.90052), `dirty` (-5.58208), and `not` (-5.14840), while words such as `excellent` (3.16675), `amazing` (3.13384), and `fault` (2.42501) had positive weights. The positive weight for `fault` may look surprising, but the training examples use phrases such as “Could not fault our stay” and “Can't fault the hotel,” where the word appears in positive reviews. This shows that a word's learned weight reflects how it appears across the training texts, not only its isolated dictionary meaning.

### Task 10: Error analysis

The mean predicted score generally increases as the rounded true-score band increases, from 5.988 for the 3-point band to 9.092 for the 10-point band. Large overestimates often occurred for very short, unusual, or ambiguous reviews, where there was too little familiar sentiment information; large underestimates included very short complaint-like phrases and mixed reviews where a negative detail appeared beside a high true score. Text and score do not always agree because a guest's numerical score may reflect several hotel ratings or experiences that are not fully explained in the written comments.

### Task 11: Five new reviews

Model 3 predicted **9.47** and **9.39** for the two positive reviews, **4.81** and **5.60** for the two negative reviews, and **6.48** for the mixed review. These predictions broadly follow the wording: positive language receives higher scores, negative language receives lower scores, and the mixed review receives a middle score. The model is not guaranteed to interpret every negation or mixed opinion correctly.

### Practical decision: finding unhappy hotel guests

I would use Model 3 as an initial screening tool, but not as the only method for identifying unhappy guests. Its test MAE is 0.8971 before clipping and 0.8835 after clipping, with 65.11% of predictions within one point of the true score; this is useful as a first estimate, but an error close to one rating point can still hide an unhappy guest. For this purpose, overestimating a genuinely low score is especially harmful because the hotel may fail to contact a dissatisfied guest, so the system should be checked for its ability to detect low scores and staff should review uncertain or borderline cases.

---

## References

Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634

James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). *An introduction to statistical learning: With applications in Python*. Springer. https://doi.org/10.1007/978-3-031-38747-0

Liu, B. (2012). *Sentiment analysis and opinion mining*. Morgan & Claypool Publishers. https://doi.org/10.1007/978-3-031-02145-9

Nikolić, M., Stojanović, M., & Marjanović, M. (2026). Hotel rating prediction from online guest feedback using reliability modeling and neural text analysis. *Computers, 15*(6), Article 374. https://doi.org/10.3390/computers15060374

Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135. https://doi.org/10.1561/1500000011

scikit-learn developers. (n.d.-a). *TfidfVectorizer*. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

scikit-learn developers. (n.d.-b). *Ridge*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html

scikit-learn developers. (n.d.-c). *Mean absolute error*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html

scikit-learn developers. (n.d.-d). *Root mean squared error*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html

scikit-learn developers. (n.d.-e). *R² score*. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html

Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B (Methodological), 58*(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x

Wiegand, M., Balahur, A., Roth, B., Klakow, D., & Montoyo, A. (2010). A survey on the role of negation in sentiment analysis. In *Proceedings of the Workshop on Negation and Speculation in Natural Language Processing* (pp. 60–68). University of Antwerp. https://aclanthology.org/W10-3111/
