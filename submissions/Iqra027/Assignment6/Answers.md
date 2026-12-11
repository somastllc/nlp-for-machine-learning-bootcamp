# Assignment 6 – Sentiment Analysis

## Part A – Research

### 1. Sentiment Analysis and Its Three Levels

**Sentiment analysis** (also known as opinion mining) is the study of how people express feelings, attitudes, judgments, and opinions in text toward a subject like a hotel, product, brand, or service. Rather than just counting positive or negative words on their own, sentiment analysis looks at how wording and context shape the overall opinion.

Depending on how fine-grained we want the analysis to be, it is commonly divided into three levels:

* **Document-level sentiment analysis** treats an entire text as expressing one overall sentiment toward a single main target.
  * *Real-life example:* Reading a guest's entire combined hotel review—both what they liked and what they disliked—and predicting a single rating score from `2.5` to `10.0`.
* **Sentence-level sentiment analysis** evaluates each individual sentence inside a review or text to see whether that sentence is positive, negative, or neutral.
  * *Real-life example:* Looking at a hotel review where one part says *"Everything was good"* (positive) and another part says *"the rooms were slightly lacking in sound proofing"* (mildly negative).
* **Aspect-based sentiment analysis (ABSA)** identifies specific features or attributes (*aspects*) mentioned in the text and figures out the sentiment for each aspect separately.
  * *Real-life example:* In a hotel stay, separating sentiment toward **soundproofing**, **staff/service**, **cleanliness**, and **pricing/deposits** instead of lumping them into one number.

---

### 2. Classification vs. Regression (and Ordinal Ratings)

The difference between **classification** and **regression** comes down to whether the model predicts a discrete category or a continuous number:

* **Classification** assigns each input to one of a set of distinct labels or classes (for example, *positive* vs. *negative*, or *low* / *medium* / *high* ratings). Every wrong label is treated as a mismatch, without built-in distance between categories.
* **Regression** predicts a continuous numeric value on a scale (such as a hotel score from `2.5` to `10.0`). Because the output is a number, closeness matters: predicting `9.0` for `10.0` is only a small miss, while predicting `4.0` for `10.0` is a large miss.

**When to choose which:** Classification makes more sense when the goal is sorting text into separate buckets (like *complaint*, *praise*, or *question*). Regression makes more sense when the target represents degree or intensity along a numeric scale, like a guest's rating score (`2.5` to `10.0`).

**Ordinal targets (such as star ratings):** Star ratings (like 1 to 5 stars) are **ordinal**—their order matters, even though the step between two stars is not always equal from one level to the next. Regression keeps the natural numeric ordering and allows smooth predictions along the scale (with clipping to valid limits), while classification treats each star rating as a separate category without using numeric distance unless ordinal methods are added.

---

### 3. Linear Regression on TF-IDF Features and Overfitting

**TF-IDF** turns review text into numerical features for unigrams and bigrams (`ngram_range=(1, 2)`), giving higher weight to terms that appear frequently in a specific review while being less common across the whole dataset.

Linear Regression predicts a review score $\hat{y}$ by multiplying each TF-IDF feature by a learned weight $w_j$ and adding an intercept $b$:

$$\hat{y} = b + \sum_{j=1}^{p} w_j x_j$$

It fits those weights and intercept by minimizing squared error (the Residual Sum of Squares) on the training set:

$$\text{RSS} = \sum_{i=1}^{n} \left(y_i - \hat{y}_i\right)^2$$

**Why overfitting happens:** When there are many features compared to the number of training examples—in your run, **14,389** features across **3,856** training reviews—an unregularized linear model has enough flexibility to assign large weights to rare words or phrases that just happen to line up with certain training scores. That lets it fit the training set almost to perfection (**Training MAE = 0.003**), while hurting generalization on unseen test reviews (**Test MAE = 1.250**, **Test R² = 0.154**, with predictions reaching up to **12.50**).

---

### 4. Regularization: Ridge ($L_2$) vs. Lasso ($L_1$)

**Regularization** reins in model complexity by adding a penalty for large weights to the training objective, stopping the model from relying on extreme weights for noisy or rare features.

**Ridge regression ($L_2$)** penalizes the sum of squared weights:

$$\mathcal{L}_{\text{Ridge}} = \sum_{i=1}^{n} \left(y_i - \hat{y}_i\right)^2 + \alpha \sum_{j=1}^{p} w_j^2$$

* **What `alpha` controls:** `alpha` controls how strongly weights are shrunk toward zero. Increasing `alpha` pulls weights down more strongly—reducing variance and overfitting—whereas setting it too small leaves more room to overfit, and setting it too large can cause underfitting.

| Aspect | Ridge ($L_2$) | Lasso ($L_1$) |
| :--- | :--- | :--- |
| **Penalty** | $\alpha \sum_{j=1}^{p} w_j^2$ | $\lambda \sum_{j=1}^{p} \lvert w_j \rvert$ |
| **Weight shrinkage** | Shrinks weights smoothly toward zero without forcing them to exact zero | Drives weak or redundant weights to **exact zero** (feature selection) |
| **Correlated features** | Spreads weight smoothly across related n-grams | Tends to pick one feature and zero out similar ones |

---

### 5. MAE, RMSE, and $R^2$

For true scores $y_i$, predicted scores $\hat{y}_i$, and sample mean $\bar{y}$ over $n$ reviews:

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}\lvert y_i - \hat{y}_i\rvert, \quad \text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^2}, \quad R^2 = 1 - \frac{\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^2}{\sum_{i=1}^{n}\left(y_i - \bar{y}\right)^2}$$

* **When RMSE is more useful than MAE:** Because RMSE squares errors before taking the square root, large errors have a much bigger impact than small ones. It is more useful when big misses are especially costly.
* **What a negative $R^2$ means:** A negative $R^2$ means the model's squared error is worse than simply predicting the average score $\bar{y}$ for every review.
* **Why compare against a simple baseline:** A simple baseline (like always predicting the training mean or median) shows what error you get without using the text at all, so you can see how much real signal your model adds.

---

### 6. Sentiment Challenges and Negation Handling

* **Negation:** Words like *not*, *no*, and *never* flip or change the meaning of nearby words (*"clean"* vs. *"not clean"*).
* **Mixed opinions:** Guests often like one part of a stay and dislike another, making a single score harder to predict.
* **Sarcasm:** People sometimes use positive words ironically when they are actually unhappy.
* **Domain differences:** The same word can mean different things across domains—for example, a phrase that sounds neutral or fine in one context can signal a problem in a hotel review.

**Handling negation (and its limitation):** Keeping negation words and including bigrams (`ngram_range=(1, 2)`) helps capture two-word negations like `"not clean"` or `"no parking"`. The main limitation is that bigrams only connect neighboring words—if a negation is separated from the word it modifies by several words or a clause, or used sarcastically, a bigram can miss it.

---

### 7. Case Study: Predicting Hotel Review Ratings from Text

Studies predicting numeric hotel ratings from online reviews (such as Booking.com reviews) often compare **TF-IDF + Ridge regression** against neural network or transformer models on guest review text. These studies show that TF-IDF + Ridge is a fast, solid baseline that captures clear positive and negative phrases well, while neural/transformer models handle context and mixed phrasing better—though predicting exact scores remains challenging when ratings are heavily skewed toward high values or when a guest's written review does not match their numeric score.

---

### References

1. Liu, B. (2020). *Sentiment Analysis: Mining Opinions, Sentiments, and Emotions* (2nd ed.). Cambridge University Press.
2. Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. *Foundations and Trends in Information Retrieval*, 2(1–2), 1–135.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

---
---

## Part B – Practical

### Comparison Table (Task 5)

| Model | Train MAE | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| 1. TF-IDF + `LinearRegression()` | `0.003` | `1.250` | `1.607` | `0.154` |
| 2. TF-IDF + `Ridge(alpha=0.1)` | `[add from practice run]` | `[add from practice run]` | `[add from practice run]` | `[add from practice run]` |
| 3. TF-IDF + `Ridge(alpha=1)` | `0.588` | `1.004` | `1.323` | `0.427` |
| 4. TF-IDF + `Ridge(alpha=10)` | `[add from practice run]` | `[add from practice run]` | `[add from practice run]` | `[add from practice run]` |
| 5. TF-IDF (`stop_words="english"`) + `Ridge(alpha=1)` | `[add from practice run]` | `0.996` *(clipped)* | `1.319` *(clipped)* | `[add from practice run]` |

---

### Hand Calculation on First Five Test Reviews (Task 6)

For the first five test reviews $(y_i, \hat{y}_i)$ under Model 3:

* Error: $e_i = y_i - \hat{y}_i$, absolute error: $\lvert e_i \rvert = \lvert y_i - \hat{y}_i \rvert$, squared error: $e_i^2 = (y_i - \hat{y}_i)^2$
* $\text{MAE}_5 = \frac{1}{5}\sum_{i=1}^{5} \lvert e_i \rvert$ and $\text{RMSE}_5 = \sqrt{\frac{1}{5}\sum_{i=1}^{5} e_i^2}$

*(Add the exact 5 test review scores, Model 3 predictions, and hand vs. `sklearn` MAE/RMSE numbers from your `regression_practice.py` run here.)*

---

### Short Answers for Tasks 1–11

1. **Explore:** The raw dataset starts with **4,875** rows and columns `Positive_Review`, `Negative_Review`, and `Reviewer_Score`, with **1** missing value in `Negative_Review` and **1** in `Reviewer_Score`. There are **369** `'No Positive'` placeholders and **1,319** `'No Negative'` placeholders, **30** unique score values from **2.50** to **10.00**, a mean score of **8.38**, and a median of **8.80** (with reviews that have no complaint averaging **9.32** vs. **8.03** when a complaint is written).
2. **Clean and split:** Dropping empty/missing text moves rows from **4,875** to **4,873**, and removing duplicates brings it to **4,821** (**4,820** non-null cleaned rows in the regression run, with a median length of **21.0** words and mean score of **8.38**). The 80/20 split gives **3,856** training reviews (mean **8.39**) and **964** test reviews (mean **8.31**). We do not use `stratify` because `score` is continuous rather than discrete classes, and rare decimal scores cannot be grouped into balanced class strata.
3. **Baselines:** Always predicting the training mean (**8.39**) gives a test MAE of **1.384** and test RMSE of **1.749**. Because scores are skewed toward high ratings (median **8.80** vs. mean **8.38**), the median baseline gives the lower MAE since the median minimizes absolute error while the mean minimizes squared error and gets pulled down by lower scores.
4. **Five pipelines:** `LinearRegression` overfits heavily with **0.003** train MAE vs. **1.250** test MAE, **1.607** test RMSE, and **0.154** test R², whereas `Ridge(alpha=1)` reaches **0.588** train MAE, **1.004** test MAE, **1.323** test RMSE, and **0.427** test R². Run `regression_practice.py` to record the `alpha=0.1`, `alpha=10`, and `stop_words="english"` results on `random_state=7`.
5. **Comparison table:** `LinearRegression` overfits most because its training MAE (**0.003**) is tiny compared to its test MAE (**1.250**), whereas `Ridge` shrinks weights and narrows the train–test gap as `alpha` increases. Picking `alpha` by looking at the test set leaks test information and gives an overly optimistic result; instead, pick `alpha` using cross-validation or a validation split on the training set.
6. **Metrics by hand:** Calculating $\lvert y_i - \hat{y}_i \rvert$ and $(y_i - \hat{y}_i)^2$ by hand across the first five test reviews and taking the mean (and square root of average squared error) matches `mean_absolute_error` and `root_mean_squared_error` on those five reviews.
7. **Keep predictions on the scale:** Raw test predictions went up to **12.50** for `LinearRegression` and ranged from **4.49** to **10.40** for `Ridge`. Clipping `Ridge` predictions to `[2.5, 10.0]` improved test MAE slightly to **0.999**, RMSE to **1.320**, and R² to **0.429**, with **61.4%** of test predictions within `1.0` point of the true score. Clipping helps because scores outside `2.5–10.0` are outside the rating scale and pulling extreme predictions back into bounds reduces error.
8. **Negation:** On `"The room was not clean"`, keeping stopwords predicted **6.57**, while `stop_words="english"` jumped to **8.50**; on `"The staff were not helpful"`, keeping stopwords predicted **7.40** vs. **8.89** with stopwords removed. Because `stop_words="english"` strips words like `"not"`, the model loses the negation and treats `"clean"` or `"helpful"` as unnegated praise.
9. **What the model learned:** The top negative words (`'dirty'`, `'terrible'`, `'nothing everything'`, `'no'`, `'not'`, `'rude'`, `'booking'`, `'poor'`, `'star'`, `'old'`) and top positive words (`'great'`, `'excellent'`, `'wonderful'`, `'loved'`, `'perfect'`, `'fault'`, `'best'`, `'comfy'`, `'amazing'`, `'brilliant'`) mostly make intuitive sense. `'fault'` is a surprising positive feature because guests often write phrases like *"couldn't fault"* when praising a stay.
10. **Error analysis:** Across rounded true score bands (`2.0` to `10.0`), average predictions ranged from **6.71** to **8.93** (with `2.0` averaging **7.38** and `10.0` averaging **8.93**), showing regression toward the mean. Big overestimates included `"THE PHOTOS ON THE WEBSITE ARE MISLEADSING"` (true `2.5`, pred `7.83`) where a misspelled word missed the vocabulary, while big underestimates included `"rooms are not pokey"` (true `10.0`, pred `6.00`), showing that review text and scores do not always match.
11. **New reviews:** Model 3 predicted **8.40** for *"Great location and very friendly staff, the room was spotless"*, **6.99** for *"Breakfast was good but the room was small"*, **8.03** for *"The bed was comfortable but the wifi did not work"*, and **4.86** for *"The room was dirty and the staff were rude"*. The **8.03** prediction on the Wi-Fi complaint was surprisingly high because positive words like `"comfortable"` and `"bed"` outweighed the Wi-Fi complaint.

### Practical Assessment: Finding Unhappy Guests

I would **not** rely on Model 3 alone to spot unhappy guests, and an MAE of around **0.9–1.0 points** is not accurate enough on its own for that purpose. With an average error around `1.0` point and low score bands averaging **6.71–7.38** in predicted score due to regression toward the mean, many unhappy guests would get scores that look fairly normal. When trying to find unhappy guests, **overestimating** a score is worse than underestimating it: overestimating makes an unhappy guest look satisfied so the hotel misses a chance to follow up, whereas underestimating mainly triggers an extra check (though a lower alert threshold or a dedicated dissatisfaction classifier would be safer).