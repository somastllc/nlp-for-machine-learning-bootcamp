# Assignment 6 – Sentiment Analysis (Part A – Research)

## 1. Sentiment Analysis & Granularity Levels
Sentiment analysis is a natural language processing technique that identifies whether text expresses a positive, negative, neutral, or more specific opinion or emotion. It turns unstructured feedback, including reviews, support messages, surveys, and social posts, into information people can compare and act on.

* **Document-level sentiment analysis:** Creates an overall sentiment score, which measures the emotional direction of an entire document. Document-level sentiment analysis treats the complete text as a single unit of opinion and assigns one polarity label across all content.
  * *Real-life example:* A traveler writes a full hotel review praising the clean rooms and friendly check-in while noting minor traffic outside, and the system assigns a single overall positive rating to the entire review.
* **Sentence-level sentiment analysis:** Creates sentence-specific sentiment classification, which identifies emotional changes throughout a document. Sentence-level sentiment analysis evaluates each sentence independently and assigns sentiment labels at the sentence level.
  * *Real-life example:* In a multi-sentence customer review, *"The breakfast buffet had great variety."* is labeled positive, whereas *"The air conditioning in our room was noisy all night."* is labeled negative.
* **Aspect-level sentiment analysis:** Creates attribute-specific sentiment measurement, which evaluates opinions toward individual features or characteristics. Aspect-level sentiment analysis classifies sentiment for specific aspects rather than the overall document.
  * *Real-life example:* In a hotel stay review, the aspect **staff service** receives a positive sentiment polarity while the aspect **Wi-Fi speed** receives a negative sentiment polarity.

---

## 2. Classification vs. Regression & Ordinal Targets
The difference between Classification and Regression. Both are supervised learning techniques, but they solve different types of problems depending on the nature of the target variable.

Classification predicts categories or labels like spam/not spam, disease/no disease, etc.

Regression predicts continuous values like price, temperature, sales, etc.

* **When to predict a class vs. a number:** Predict a class when the downstream action is categorical routing or decision-making—such as sorting reviews into positive, neutral, or negative buckets or flagging complaints for immediate escalation. Predict a number when fine-grained degree, intensity, or continuous aggregation matters—such as estimating a continuous satisfaction score, ranking items smoothly, or computing average ratings across reviews.
* **Ordinal targets (such as star ratings):** Star ratings (for example, 1 to 5 stars or decimal rating scales) have a natural ordered ranking from lower to higher satisfaction. Treating star ratings as **classification** treats each star level as a separate category without assuming equal intervals between consecutive stars, whereas treating them as **regression** exploits their ordering to predict a continuous score along the scale (which can then be thresholded, rounded, or clipped to valid bounds), at the cost of assuming uniform spacing between levels and allowing non-integer or out-of-range outputs before post-processing.

---

## 3. Linear Regression on TF-IDF Features & High-Dimensional Overfitting
When predicting a numerical score from TF-IDF features, each review is represented as a feature vector $\mathbf{x} = (x_1, x_2, \dots, x_p)$ containing TF-IDF weights for unigrams and bigrams, and Linear Regression computes a continuous prediction via a weighted sum plus an intercept:

$$\hat{y} = w_0 + \sum_{j=1}^{p} w_j x_j$$

During training, the model adjusts the intercept $w_0$ and feature weights $w_1, \dots, w_p$ to minimize squared prediction error across the training reviews.

* **Why it overfits when there are more word features than training examples:** When the number of TF-IDF features $p$ is larger than or comparable to the number of training examples $n$ ($p > n$, which happens easily once n-grams and sparse terms accumulate), the linear system has more parameters than observations. The model can fit random co-occurrences and noise specific to individual training reviews—assigning large weights to idiosyncratic terms that appear in only a few training texts—leading to low training error but poor generalization on unseen test reviews.

---

## 4. Regularization: Ridge (L2) vs. Lasso (L1)
Linear regression is a fundamental concept in machine learning that aims to establish a linear relationship between a dependent variable and one or more independent variables.

Regularization is a set of methods for reducing overfitting in machine learning models. Typically, regularization trades a marginal decrease in training accuracy for an increase in generalizability.

* **How Ridge (L2) changes Linear Regression and what `alpha` controls:** Ridge regression adds an L2 penalty term to the least-squares objective so that large weights are penalized during optimization:
  $$\mathcal{L}_{\text{Ridge}} = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} w_j^2$$
  The hyperparameter $\alpha \ge 0$ controls the strength of this penalty: a small $\alpha$ stays closer to unregularized linear regression, while a larger $\alpha$ shrinks weights more strongly toward zero to curb overfitting—though setting $\alpha$ too high can cause underfitting and pull predictions too close to the average.
* **Comparing Ridge (L2) with Lasso (L1):** While Ridge penalizes squared weights ($\alpha \sum_{j=1}^{p} w_j^2$) and shrinks weights smoothly without forcing them to exact zero, Lasso applies an L1 penalty ($\alpha \sum_{j=1}^{p} |w_j|$) that can shrink less informative feature weights all the way to **zero**, performing built-in feature selection and producing sparser models.

---

## 5. Error Metrics (MAE, RMSE, $R^2$) & Baseline Comparison
Mean Absolute Error measures the average absolute difference between actual and predicted values. It treats all errors equally, regardless of their direction and provides results in the same unit as the target variable, making it easy to interpret.

$$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

Root Mean Squared Error is the square root of MSE. It maintains the strong penalty for large errors while converting the result back to the original unit of the target variable, improving interpretability.

$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

R-squared represents the proportion of variance in the target variable that is explained by the regression model. It provides insight into how well the model captures underlying data patterns.

$$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}$$

* **When RMSE is more useful than MAE:** RMSE is more useful when large errors are especially undesirable—such as severe rating misses on strongly negative or positive reviews—because squaring errors before taking the square root gives greater weight to large residuals than to small ones.
* **What a negative $R^2$ means and why compare with a simple baseline:** A negative $R^2$ means the model fits worse on the evaluation data than simply predicting the mean score $\bar{y}$ for every example (often due to severe overfitting or distribution shift). Comparing every regression model against simple baselines (such as predicting the training mean or median) provides a clear benchmark showing whether the model's text features actually improve upon a constant guess.

---

## 6. Challenges in Sentiment Analysis
Based on the survey *Challenges and Issues in Sentiment Analysis: A Comprehensive Survey* (Raghunathan & Kandasamy, *IEEE Access*, 2023) and broader NLP research, key sentiment analysis challenges include:

* **Negation:** Negation terms (such as *"not"*, *"never"*, or *"no"*) can flip or alter the sentiment of nearby words (for example, *"not good"* differs from *"good"*).
* **Mixed opinions:** Reviews often contain both positive and negative remarks across different parts of an experience, making a single overall sentiment judgment less straightforward.
* **Sarcasm:** Sarcastic text expresses negative sentiment using seemingly positive words or ironic phrasing, which can mislead models that rely on surface word polarity.
* **Domain differences:** Words and expressions can carry different sentiment strengths or usages across domains (such as hotels, movies, or products), so a model trained in one domain may struggle in another.
* **Handling negation and its limitation:** One approach is **negation scope marking / prefixing** (such as tagging words inside a negation window after a cue like *"not"* with a `NOT_` prefix so negated terms are distinguished from non-negated ones). A key limitation is that rule-based or fixed-window scope boundaries can over-extend across clauses or miss complex phrasing, while creating extra negated tokens can increase sparsity for rare terms.

---

## 7. Case Study: Predicting Ratings from Text
Using the case study *Can Text Summaries Help Predict Ratings? A Case Study of Movie Reviews* (Saggion, Lloret, & Palomar, *LNCS* 7337, pp. 271–276, 2012):

* **Data:** The study focuses on movie reviews and investigates whether condensed text summaries derived from review text can support rating prediction compared against full review tex.
* **Features & Models Compared:** It examines text representations from full reviews versus extractive/summarized text versions across supervised rating prediction / regression or ordinal scoring setups to test how much rating signal is preserved in shorter summaries.
* **Results:** Summarized review text can retain core evaluative cues for rating prediction and reduce text length, though compressing reviews can also drop fine-grained sentiment details or nuances present in the complete review text depending on the summarization and prediction setup.

---
## References

[1] N. Raghunathan and S. Kandasamy, "Challenges and issues in sentiment analysis: A comprehensive survey," *IEEE Access*, vol. 11, pp. 69626–69642, 2023. Available: https://doi.org/10.1109/ACCESS.2023.3293041
[2] H. Saggion, E. Lloret, and M. Palomar, "Can text summaries help predict ratings? A case study of movie reviews," in *Natural Language Processing and Information Systems*, ser. Lecture Notes in Computer Science, vol. 7337, pp. 271–276, 2012. Available: https://doi.org/10.1007/978-3-642-31178-9_33


## Part B – Practical Report

### Task 5: Model Comparison Table

| Model | Train MAE | Test MAE | Test RMSE | Test R² | MAE Gap (Test − Train) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. TF-IDF + `LinearRegression()` | 0.0386 | 1.7814 | 2.2874 | -0.9190 | 1.7428 |
| 2. TF-IDF + `Ridge(alpha=0.1)` | 0.2726 | 0.9915 | 1.2915 | 0.3882 | 0.7190 |
| 3. TF-IDF + `Ridge(alpha=1)` | 0.6066 | 0.8923 | 1.1735 | 0.4949 | 0.2858 |
| 4. TF-IDF + `Ridge(alpha=10)` | 0.8926 | 0.9491 | 1.2395 | 0.4365 | 0.0566 |
| 5. TF-IDF (`stop_words="english"`) + `Ridge(alpha=1)` | 0.6362 | 0.9315 | 1.2227 | 0.4517 | 0.2953 |

---

### Task 6: Metrics by Hand (First 5 Test Reviews, Model 3)

| Row | True Score ($y_i$) | Predicted Score ($\hat{y}_i$) | Absolute Error ($|y_i - \hat{y}_i|$) | Squared Error ($(y_i - \hat{y}_i)^2$) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 9.2000 | 8.6689 | 0.5311 | 0.2820 |
| 2 | 9.2000 | 8.4211 | 0.7789 | 0.6068 |
| 3 | 8.3000 | 8.7191 | 0.4191 | 0.1756 |
| 4 | 9.2000 | 9.0014 | 0.1986 | 0.0394 |
| 5 | 9.6000 | 9.2062 | 0.3938 | 0.1551 |

* **Hand MAE:**
  $$\text{MAE} = \frac{0.5311 + 0.7789 + 0.4191 + 0.1986 + 0.3938}{5} = \frac{2.3215}{5} = 0.4643$$
  *(Matches `sklearn.metrics.mean_absolute_error`: **0.4643**)*

* **Hand RMSE:**
  $$\text{RMSE} = \sqrt{\frac{0.2820 + 0.6068 + 0.1756 + 0.0394 + 0.1551}{5}} = \sqrt{\frac{1.2589}{5}} = \sqrt{0.2518} = 0.5018$$
  *(Matches `sklearn.metrics.root_mean_squared_error`: **0.5018**)*

---

### Short Answers (Tasks 1–11)

1. **Task 1 (Explore):** The raw dataset contains **30,000** rows with no missing values, alongside placeholder strings (`"No Negative"` and `"No Positive"`) where guests left one section blank. `Reviewer_Score` has distinct numeric ratings on a **2.5 to 10.0** scale with an overall mean of approximately **8.37**, showing a strong skew toward high ratings.
2. **Task 2 (Clean and Split):** Removing placeholders, joining positive and negative comments, normalizing whitespace, dropping **17** empty reviews (`29,983`), and removing **592** duplicates leaves **29,391** clean reviews, split into **23,712** training rows (mean `8.373`) and **5,929** test rows (mean `8.367`). We do not use `stratify` because `Reviewer_Score` is a continuous/many-valued numeric target rather than a small set of discrete class labels.
3. **Task 3 (Baselines):** The **Train Median** baseline (`8.8000`) achieves a lower MAE (**1.2643**) than the **Train Mean** baseline (`8.3727`, MAE **1.3202**), though Mean has a lower RMSE (`1.6512` vs `1.7071`). Median minimizes MAE mathematically because it is the optimal point minimizing the sum of absolute deviations, especially in a left-skewed score distribution.
4. **Task 4 (Five Pipelines):** Unregularized `LinearRegression()` memorizes training n-grams (`Train MAE = 0.0386`) and fails badly on test data (`Test MAE = 1.7814`), whereas Ridge regularization drastically improves generalization. **Model 3 (`Ridge(alpha=1)`)** achieves the best overall performance (`Test MAE = 0.8923`, `Test RMSE = 1.1735`, `Test R² = 0.4949`).
5. **Task 5 (Comparison Table):** **Model 1 (`LinearRegression`)** overfits the most, with a huge Train–Test MAE gap of **1.7428** and a negative $R^2$ (`-0.9190`). As `alpha` increases from `0.1` to `1` to `10`, the Train–Test gap shrinks steadily (`0.7190` $\rightarrow$ `0.2858` $\rightarrow$ `0.0566`) as stronger L2 penalties suppress extreme feature weights. Selecting `alpha` on the test set causes data leakage and optimistic bias; instead, `alpha` should be tuned via cross-validation (`RidgeCV` or `GridSearchCV`) strictly within the training set.
6. **Task 6 (Metrics by Hand):** Computing the errors across the first five test reviews by hand gives $\sum |e_i| = 2.3215$ (**MAE = 0.4643**) and $\frac{1}{5}\sum e_i^2 = 0.2518$ (**RMSE = 0.5018**). Both figures match scikit-learn's `mean_absolute_error` and `root_mean_squared_error` to four decimal places.
7. **Task 7 (Keep Predictions on the Scale):** Model 3's unclipped predictions range from **3.3138** to **11.3418**, exceeding the valid `10.0` maximum. Clipping predictions to `[2.5, 10.0]` reduces Test MAE from `0.8923` to **0.8768**, lowers RMSE from `1.1735` to **1.1660**, raises $R^2$ to **0.5013**, and places **65.56%** of predictions within 1.0 point of the true score because out-of-range predictions above `10.0` are pulled closer to the true ceiling.
8. **Task 8 (Negation):** On the three negated sentences, **Model 3** predicts much lower, realistic scores (`6.7508`, `4.9127`, `6.3619`) than **Model 5** (`8.7676`, `8.4520`, `8.4478`). Because `stop_words="english"` strips out `"not"` (as well as `"no"` and `"was"`), Model 5 deletes the negation cue and treats `"not good"` and `"not clean"` as purely positive words (`"good"`, `"clean"`).
9. **Task 9 (What the Model Learned):** Model 3's top negative weights (`rude: -6.1491`, `terrible: -5.4150`, `dirty: -5.3010`, `not: -5.1002`) and positive weights (`excellent: +2.8497`, `amazing: +2.7230`, `perfect: +2.6523`) align well with hotel sentiment. A surprising positive feature is **`fault` (`+2.6731`)**, which receives a high positive weight because satisfied guests frequently write phrases like *"no fault"* or *"couldn't fault anything"* alongside `9.0–10.0` ratings.
10. **Task 10 (Error Analysis):** Mean predicted scores rise monotonically across rounded true score buckets—from **6.4205** (for `2.0`) up to **9.1231** (for `10.0`)—showing regression toward the mean at the extremes. Top overestimates occur when guests write polite, mixed, or ironic praise despite giving a `2.5` score (e.g., *"Excellent..."*), whereas top underestimates occur when guests give a `10.0` rating while listing minor complaints in the negative box (e.g., *"rooms are not pokey..."*); thus, review text and numeric scores do not always align.
11. **Task 11 (New Reviews):** Clipped Model 3 predicts **10.0000** and **9.2610** for the two positive reviews, **3.2702** and **3.5767** for the two negative reviews, and **7.9837** for the mixed review. None of the predictions were surprising—each accurately reflects the sentiment polarity and intensity of the input text.

---

### Deployment Recommendation (Hotel Unhappy-Guest Detection)

I would use **Model 3 (with clipping to `[2.5, 10.0]`)** as an automated triage and early-warning tool rather than a standalone decision-maker, because an MAE of **0.8768** (with **65.56%** of predictions within 1 point of the true rating and $R^2 = 0.5013$) is accurate enough to separate clearly dissatisfied guests (predicted scores around `3–6`) from satisfied guests (`8.5–10`), even though it cannot distinguish fine half-point differences. For detecting unhappy guests, **overestimating** scores is far worse than underestimating: an overestimate produces a false negative where an angry guest's review is predicted as high (such as our `2.5` true reviews predicted above `8.4`), causing the hotel to miss a service failure and lose the customer, whereas an underestimate merely flags a satisfied guest for harmless human review.
