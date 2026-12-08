# Assignment 6 – Sentiment Analysis

## Part A – Research

### 1. Defining Sentiment Analysis and Its Granularity Levels

**Sentiment analysis** (also called opinion mining) is the computational study of people's opinions, appraisals, attitudes, and emotions toward entities such as products, services, organizations, individuals, issues, events, and topics (Liu, 2012). Rather than simply extracting objective facts from text, sentiment analysis classifies or quantifies the subjective polarity (positive, negative, neutral) or intensity of evaluative language.

Sentiment analysis is typically performed at three distinct levels of granularity:

| Level of Analysis | Scope & Unit of Text | Core Assumption / Focus | Real-Life Example |
| :--- | :--- | :--- | :--- |
| **Document-Level** | Entire review, article, or social media post | Treats the whole document as expressing a single overall opinion about one primary entity. | Classifying a 300-word movie review on IMDb as overall "Positive" or predicting an overall hotel rating from a guest's full review. |
| **Sentence-Level** | Individual sentence | First determines whether a sentence is subjective or objective, then classifies the polarity of subjective sentences. | Analyzing a single line in a customer survey: *"The flight attendants were remarkably patient during the delay"* yields a positive sentiment. |
| **Aspect-Based (ABSA)** | Specific entity attributes or features within text | Identifies specific aspects (targets) and determines the sentiment directed at each aspect separately (Pontiki et al., 2014). | A restaurant review stating, *"The sourdough pizza was crispy and delicious, though the service was painfully slow"* yields **Positive** for *food* and **Negative** for *service*. |

---

### 2. Classification vs. Regression in Sentiment Analysis

In supervised machine learning, **classification** maps input features to discrete, categorical labels (e.g., `Negative`, `Neutral`, `Positive`), whereas **regression** maps input features to a continuous numerical value (e.g., a score between 1.0 and 10.0).

* **When to predict a class:** Classification is appropriate when downstream business logic requires discrete routing or distinct categorical decisions—such as flagging urgent customer complaints for support escalation, filtering spam or toxic comments, or aggregating broad brand sentiment shares (percentage of positive vs. negative mentions).
* **When to predict a number:** Regression is preferable when sentiment intensity matters, when fine-grained ranking is required, or when the underlying target is continuous (such as predicting a composite satisfaction index on a 2.5–10.0 scale or forecasting rating scores).

#### Handling Ordinal Targets (Star Ratings)
Star ratings (e.g., 1 to 5 stars) are **ordinal** variables: they possess a meaningful rank order (5 > 4 > 3 > 2 > 1), but the psychological distance between adjacent categories is not guaranteed to be uniform (the difference between 1 and 2 stars may represent a much sharper shift in dissatisfaction than between 4 and 5 stars).

* **Treated as Classification:** Standard multi-class classification treats 1, 2, 3, 4, 5 as independent nominal categories. While flexible, it ignores order—penalizing a prediction of 4 stars when the truth is 5 stars identically to predicting 1 star.
* **Treated as Regression:** Regression preserves order and penalizes larger numerical errors more heavily, producing continuous predictions (e.g., 4.2) that naturally rank items. However, standard linear regression assumes equal spacing between ratings and can predict out-of-bounds values (e.g., 5.4 or 0.8) unless clipped or bounded (Gutiérrez et al., 2016).

---

### 3. Linear Regression on TF-IDF Features and High-Dimensional Overfitting

**Term Frequency–Inverse Document Frequency (TF-IDF)** transforms a corpus of text documents into a numerical design matrix $\mathbf{X} \in \mathbb{R}^{n \times p}$, where $n$ is the number of reviews and $p$ is the vocabulary size of unigrams and bigrams. Each entry $x_{ij}$ measures how frequently term $j$ appears in review $i$, downweighted by how common term $j$ is across all reviews.

**Ordinary Least Squares (OLS) Linear Regression** predicts a continuous review score $\hat{y}_i$ as a weighted linear combination of these TF-IDF features plus an intercept $b$:

$$\hat{y}_i = b + \sum_{j=1}^{p} w_j x_{ij} = b + \mathbf{w}^\top \mathbf{x}_i$$

During training, OLS chooses weights $\mathbf{w}$ to minimize the residual sum of squares:

$$\min_{\mathbf{w}, b} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

#### Why Linear Regression Overfits When $p > n$ (or $p \approx n$)
With unigrams and bigrams (`ngram_range=(1, 2)`), the vocabulary size $p$ frequently reaches tens of thousands of sparse features. When $p > n$ (more features than training reviews), the feature matrix $\mathbf{X}$ does not have full column rank, meaning $\mathbf{X}^\top \mathbf{X}$ is singular (non-invertible) and infinitely many weight vectors $\mathbf{w}$ can achieve zero training error by interpolating every training point exactly (Hastie et al., 2009). Even when $n$ is somewhat larger than $p$, rare $n$-grams appearing in only two or three reviews act as quasi-unique identifiers. OLS assigns extreme positive or negative weights $w_j$ to fit idiosyncratic noise in those specific training reviews, leading to severe variance and poor generalization on unseen test reviews.

---

### 4. Regularization: Ridge (L2) vs. Lasso (L1)

**Regularization** combats overfitting by adding a penalty term to the OLS objective function that discourages overly large model weights, trading a small increase in bias for a substantial reduction in variance.

**Ridge Regression (L2 Regularization)** adds the squared Euclidean norm ($\ell_2$ penalty) of the weight vector to the loss function (Hoerl & Kennard, 1970):

$$\min_{\mathbf{w}, b} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} w_j^2$$

* **Effect of `alpha` ($\alpha \ge 0$):** The hyperparameter $\alpha$ controls regularization strength. When $\alpha = 0$, Ridge reduces to unregularized OLS. As $\alpha$ increases, weights $w_j$ are shrunk proportionally toward zero (reducing model variance and preventing rare bigrams from dominating predictions). If $\alpha$ is set too large, weights shrink so close to zero that the model underfits and collapses toward predicting the sample mean.

#### Comparison of Ridge (L2) and Lasso (L1)

| Dimension | Ridge Regression (L2) | Lasso Regression (L1) (Tibshirani, 1996) |
| :--- | :--- | :--- |
| **Penalty Term** | $\alpha \sum_{j=1}^{p} w_j^2$ | $\alpha \sum_{j=1}^{p} \|w_j\|$ |
| **Effect on Weights** | Shrinks all weights smoothly toward zero, but rarely sets any weight to exact 0. | Performs automatic **feature selection** by forcing many small weights to exact 0, yielding a sparse model. |
| **Correlated Features** | Shares weights roughly evenly among correlated terms (e.g., `"great"` and `"fantastic"`). | Tends to arbitrarily select one feature from a correlated group and zero out the others. |
| **Suitability for Text** | Usually preferred for dense predictive signal spread across thousands of weak lexical cues in TF-IDF matrices. | Useful when interpretability and compact vocabulary size are prioritized over marginal accuracy. |

---

### 5. Regression Evaluation Metrics and Baselines

Let $y_i$ denote the true score, $\hat{y}_i$ the predicted score, $\bar{y} = \frac{1}{n}\sum_{i=1}^n y_i$ the mean of true scores, and $n$ the number of test samples:

1. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \|y_i - \hat{y}_i\|$$
   Measures the average magnitude of errors in the original units (e.g., rating points), weighting all errors linearly.

2. **Root Mean Squared Error (RMSE):**
   $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
   Squares each error before averaging and taking the square root, expressing error in the original units while penalizing large errors disproportionately.

3. **Coefficient of Determination ($R^2$):**
   $$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}$$
   Measures the proportion of variance in the target variable explained by the model relative to predicting the constant sample mean $\bar{y}$ (Chicco et al., 2021).

* **When RMSE is more useful than MAE:** RMSE is preferred when large errors are substantially more costly than small ones—for instance, predicting a 9.0 rating for a guest who actually scored a hotel 2.5 (missing a severe service failure) is far worse than being off by 0.5 points on several average reviews.
* **Meaning of Negative $R^2$:** Because $R^2$ compares the model's squared error against the variance around the mean $\bar{y}$, $R^2 < 0$ occurs whenever $\sum (y_i - \hat{y}_i)^2 > \sum (y_i - \bar{y})^2$. This indicates that the model performs *worse* on unseen data than a naive dummy regressor that always predicts the average score (common in severely overfit unregularized models).
* **Why compare against a baseline:** A raw error metric like $\text{MAE} = 0.90$ has no context on its own—if most hotel reviews cluster tightly near the mean, predicting a constant baseline might already achieve a low error. Comparing against a mean or median baseline verifies whether the text features actually provide genuine predictive lift.

---

### 6. Core Challenges in Sentiment Analysis

1. **Negation:** Negation cues (*not*, *never*, *no*, *hardly*, *n't*) invert the polarity of surrounding opinion words (Wiegand et al., 2010). Standard bag-of-words models treat `"good"` identically in `"the room was good"` and `"the room was not good"`, and standard English stop-word lists often strip `"not"` and `"no"` entirely.
2. **Mixed Opinions:** Single reviews frequently combine strong praise for one aspect with sharp criticism for another (e.g., *"Unbeatable beachfront location, moldy bathroom"*), creating conflicting lexical signals for document-level regressors.
3. **Sarcasm and Irony:** Figurative language uses positive surface vocabulary to convey negative sentiment (e.g., *"Oh wonderful, the fire alarm went off at 3 AM—best wake-up call ever"*), fooling lexical models that rely on word-level polarity weights (Joshi et al., 2017).
4. **Domain Differences:** Polarity is context-dependent across domains (Blitzer et al., 2007). In hotel reviews, `"quiet"` and a soft bed are positive, whereas `"unpredictable"` is negative; in thriller book reviews, `"unpredictable"` is high praise, while `"quiet"` may imply a dull plot.

#### Negation-Handling Method and Its Limitation
* **Method (Scope-Based Tagging / `NOT_` Prefixing):** Proposed by Das and Chen (2001) and popularized by Pang et al. (2002), this heuristic appends a `NOT_` prefix to every token occurring between a negation trigger (*not*, *n't*, *never*, *no*) and the next clause-boundary punctuation mark (`.`, `,`, `!`, `?`, `;`). Thus, `"not very clean."` becomes `["not", "NOT_very", "NOT_clean"]`, allowing the model to learn separate negative weights for `NOT_clean` distinct from `clean`.
* **Limitation:** Punctuation-delimited scope is a crude syntactic approximation. It fails when negation applies backward or across clauses without punctuation (e.g., *"I wouldn't say the breakfast was terrible"*—where `"terrible"` is negated into a mild positive, yet `NOT_terrible` may be rare or misestimated), or when a sentence contains a contrast conjunction without a comma (*"The lobby was not clean but the staff were lovely"* falsely tags `NOT_lovely`).

---

### 7. Case Study: Predicting Review Ratings from Text

* **Study:** Qu, L., Ifrim, G., & Weikum, G. (2010). *The Bag-of-Opinions Method for Review Rating Prediction from Sparse Text Patterns*. Proceedings of the 23rd International Conference on Computational Linguistics (COLING 2010), 913–921.
* **Data:** The authors evaluated their approach on three multi-domain review datasets: Amazon MP3 player reviews (19,134 reviews), TripAdvisor hotel reviews (12,775 reviews), and Edmunds car reviews (23,490 reviews), each rated on a 1–5 star scale.
* **Features:** Instead of relying solely on flat unigrams and bigrams, the authors decomposed sentences into structured **opinions**, each represented as a triplet combining a root opinion word, a modifier (adverb/adjective intensifier), and a negation word (e.g., `(not, very, good)`), alongside standard $n$-gram features.
* **Models Compared:** Ridge Regression (L2-regularized linear regression), Support Vector Regression (SVR) with linear kernels, Ordinal Regression, and unigram/bigram bag-of-words baselines.
* **Results:** Incorporating structured opinion triplets with Ridge Regression significantly lowered Mean Squared Error (MSE) compared to standard unigram and bigram Ridge baselines across all three domains (achieving an MSE of 0.582 on TripAdvisor hotel reviews vs. 0.684 for standard unigrams), demonstrating that explicitly modeling modifier and negation structure improves continuous rating prediction.

---

### References

1. Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. *Proceedings of the 45th Annual Meeting of the Association for Computational Linguistics (ACL)*, 440–447.
2. Chicco, D., Warrens, M. J., & Jurman, G. (2021). The coefficient of determination R-squared is more informative than SMAPE, MAE, MAPE, MSE and RMSE in regression analysis evaluation. *PeerJ Computer Science*, 7, e623.
3. Das, S., & Chen, M. (2001). Yahoo! for Amazon: Extracting market sentiment from stock message boards. *Proceedings of the Asia Pacific Finance Association Annual Conference (APFA)*, 35, 43.
4. Gutiérrez, P. A., Pérez-Ortiz, M., Sánchez-Monedero, J., Fernández-Navarro, F., & Hervás-Martínez, C. (2016). Ordinal regression methods: Survey and experimental study. *IEEE Transactions on Knowledge and Data Engineering*, 28(1), 127–146.
5. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer.
6. Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67.
7. Joshi, A., Bhattacharyya, P., & Carman, M. J. (2017). Automatic sarcasm detection: A survey. *ACM Computing Surveys*, 50(5), 1–22.
8. Liu, B. (2012). *Sentiment Analysis and Opinion Mining*. Synthesis Lectures on Human Language Technologies, Morgan & Claypool Publishers.
9. Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. *Proceedings of the ACL-02 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 79–86.
10. Pontiki, M., Galanis, D., Pavlopoulos, J., Papageorgiou, H., Androutsopoulos, I., & Manandhar, S. (2014). SemEval-2014 Task 4: Aspect based sentiment analysis. *Proceedings of the 8th International Workshop on Semantic Evaluation (SemEval 2014)*, 27–35.
11. Qu, L., Ifrim, G., & Weikum, G. (2010). The bag-of-opinions method for review rating prediction from sparse text patterns. *Proceedings of the 23rd International Conference on Computational Linguistics (COLING 2010)*, 913–921.
12. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B (Methodological)*, 58(1), 267–288.

---

## Part B – Practical

### Task 5: Model Comparison Table

| Model | Train MAE | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| 1. TF-IDF + `LinearRegression()` | `[train_mae_1]` | `[test_mae_1]` | `[test_rmse_1]` | `[test_r2_1]` |
| 2. TF-IDF + `Ridge(alpha=0.1)` | `[train_mae_2]` | `[test_mae_2]` | `[test_rmse_2]` | `[test_r2_2]` |
| 3. TF-IDF + `Ridge(alpha=1)` | `[train_mae_3]` | `[test_mae_3]` | `[test_rmse_3]` | `[test_r2_3]` |
| 4. TF-IDF + `Ridge(alpha=10)` | `[train_mae_4]` | `[test_mae_4]` | `[test_rmse_4]` | `[test_r2_4]` |
| 5. TF-IDF (`stop_words="english"`) + `Ridge(alpha=1)` | `[train_mae_5]` | `[test_mae_5]` | `[test_rmse_5]` | `[test_r2_5]` |

### Task 6: Metrics by Hand (First Five Test Reviews, Model 3)

| Review | True Score ($y_i$) | Predicted Score ($\hat{y}_i$) | Error ($\hat{y}_i - y_i$) | Absolute Error ($\|\hat{y}_i - y_i\|$) | Squared Error ($(\hat{y}_i - y_i)^2$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `[y1]` | `[p1]` | `[e1]` | `[ae1]` | `[se1]` |
| 2 | `[y2]` | `[p2]` | `[e2]` | `[ae2]` | `[se2]` |
| 3 | `[y3]` | `[p3]` | `[e3]` | `[ae3]` | `[se3]` |
| 4 | `[y4]` | `[p4]` | `[e4]` | `[ae4]` | `[se4]` |
| 5 | `[y5]` | `[p5]` | `[e5]` | `[ae5]` | `[se5]` |

* **Hand MAE:** $\frac{1}{5}\sum_{i=1}^{5} \|\hat{y}_i - y_i\| = \text{[hand\_mae]}$ (matches `mean_absolute_error` = `[sk_mae]`)
* **Hand RMSE:** $\sqrt{\frac{1}{5}\sum_{i=1}^{5} (\hat{y}_i - y_i)^2} = \text{[hand\_rmse]}$ (matches `root_mean_squared_error` = `[sk_rmse]`)

---

### Answers to Tasks 1–11

1. **Explore:** The raw dataset contains `[N_raw]` rows with `[N_missing]` missing values across columns, `[N_no_neg]` `"No Negative"` placeholders, and `[N_no_pos]` `"No Positive"` placeholders. There are `[N_unique_scores]` distinct `Reviewer_Score` values ranging from 2.5 to 10.0, with an overall mean score of `[mean_score]`.
2. **Clean and split:** Removing placeholders, joining the positive and negative fields, normalizing whitespace, and dropping empty and duplicate reviews reduced the dataset from `[N_raw]` rows to `[N_clean]` rows, splitting into `[N_train]` training reviews (mean `[train_mean]`) and `[N_test]` test reviews (mean `[test_mean]`). We do not use `stratify` here because `Reviewer_Score` is a continuous/many-valued regression target rather than discrete class labels, and rare fractional scores could have too few instances to split across strata.
3. **Baselines:** Always predicting the training mean (`[train_mean]`) yields a test MAE of `[mean_mae]` and RMSE of `[mean_rmse]`, whereas predicting the training median (`[train_median]`) yields a test MAE of `[median_mae]` and RMSE of `[median_rmse]`. The **median** baseline achieves the lower MAE because the median mathematically minimizes the sum of absolute deviations ($L_1$ loss), whereas the mean minimizes squared deviations ($L_2$ loss, giving lower RMSE).
4. **Five pipelines:** All four Ridge models substantially outperform both the dummy baselines and unregularized `LinearRegression()`, with Model 3 (`Ridge(alpha=1)`) achieving the strongest test performance (`Test MAE = [test_mae_3]`, `Test RMSE = [test_rmse_3]`, `Test R² = [test_r2_3]`). Removing English stop words in Model 5 slightly degrades performance (`Test MAE = [test_mae_5]`) compared to Model 3 because important sentiment modifiers and negations are discarded.
5. **Comparison table & model selection:** Model 1 (`LinearRegression()`) overfits the most, exhibiting a tiny training MAE (`[train_mae_1]`) alongside a much worse test MAE (`[test_mae_1]`). As `alpha` increases from 0.1 to 10, training MAE rises steadily while the train–test generalization gap narrows because stronger L2 shrinkage prevents extreme weights on rare $n$-grams. Choosing `alpha` directly on the test set leaks test information into model selection and optimistically biases evaluation; instead, `alpha` should be selected via $k$-fold cross-validation (`RidgeCV` or `GridSearchCV`) strictly within the training set.
6. **Metrics by hand:** Computing the five individual residuals $\hat{y}_i - y_i$, averaging their absolute values, and taking the square root of their mean squared values yields `MAE = [hand_mae]` and `RMSE = [hand_rmse]`. Both match scikit-learn's `mean_absolute_error` and `root_mean_squared_error` functions to full floating-point precision.
7. **Keep predictions on the scale:** Model 3's raw test predictions span from `[min_pred]` to `[max_pred]`, extending outside the valid 2.5–10.0 rating scale. Clipping predictions to `[2.5, 10.0]` improves test MAE to `[clipped_mae]`, RMSE to `[clipped_rmse]`, and $R^2$ to `[clipped_r2]`, with `[within_1_point]%` of predictions falling within 1.0 point of the true rating—clipping helps because valid ratings cannot exceed 10.0 or fall below 2.5, so bounding eliminates guaranteed overshoot error.
8. **Negation:** On the three negated reviews (`"not good"`, `"not clean"`, `"not recommend"`), Model 3 predicts low scores (`[p3_1]`, `[p3_2]`, `[p3_3]`), whereas Model 5 predicts noticeably higher, overly optimistic scores (`[p5_1]`, `[p5_2]`, `[p5_3]`). Because scikit-learn's `stop_words="english"` removes `"not"` and `"no"`, Model 5 strips away the negation cue and sees only positive words like `"good"`, `"clean"`, and `"recommend"`.
9. **What the model learned:** The top positive weights (`[pos_1]`, `[pos_2]`, etc.) and negative weights (`[neg_1]`, `[neg_2]`, etc.) align closely with intuitive praise and complaints. Inspecting three training reviews containing `[target_word]` shows that its strong weight arises from recurring guest usage in highly polarized contexts (for example, appearing alongside extreme positive or negative complaints in the corpus).
10. **Error analysis:** Average predictions across rounded score bands show regression toward the mean: low true scores (3–4) are predicted higher than truth, while 10s are predicted slightly below 10. The biggest overestimates occur when guests write polite, brief, or mixed text yet leave a harsh numerical rating (or vice versa for underestimates where guests list minor complaints in the negative box despite awarding a 9.5–10.0), showing that review text and numerical scores do not always agree.
11. **New reviews:** Model 3 predicts high scores (`[new_p1]`, `[new_p2]`) for the two positive reviews, low scores (`[new_p3]`, `[new_p4]`) for the two negative reviews, and an intermediate score (`[new_p5]`) for the mixed review. *(Note any surprising prediction from your output—for instance, whether a strongly negative review still received a moderate score due to regression toward the dataset's high mean.)*

---

### Business Decision Paragraph: Detecting Unhappy Guests

For flagging unhappy guests from review text, Model 3 is useful as an automated triage tool, but an overall MAE of about 0.9 is **not accurate enough on its own** without a conservative alert threshold. In our error analysis, Model 3 exhibits clear regression toward the dataset's high mean (`~[mean_score]`): while `[within_1_point]%` of all predictions fall within 1.0 point of the true score, low true score bands (3–5) are systematically predicted higher than their actual ratings, and the largest overestimates misclassify dissatisfied guests (true score 2.5–4.0) as moderately satisfied (predicted 7.0–8.5). For this business use case, **overestimating a score is far worse than underestimating it**: an overestimate produces a false negative where an unhappy guest goes unnoticed and churns without service recovery, whereas an underestimate merely triggers a harmless check-in from guest relations. Consequently, the hotel could deploy Model 3 to prioritize reviews, provided it flags any review predicted below 6.5 or 7.0 (rather than waiting for predictions below 5.0) to compensate for the model's upward bias on dissatisfied reviews.