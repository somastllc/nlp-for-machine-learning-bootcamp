# Assignment 6 – Sentiment Analysis

## Part A – Research

### 1. Sentiment Analysis

Sentiment analysis is a Natural Language Processing (NLP) technique used to identify opinions, attitudes, and emotions expressed in written text. It helps organizations understand people's experiences and evaluations through reviews, feedback, and online discussions (Liu, 2012).

Sentiment analysis can be performed at three main levels:

**Document-level sentiment analysis** examines the overall opinion expressed in an entire document. For example, a customer writes a complete review of a laptop, and the system determines whether the review is generally positive, negative, or neutral.

**Sentence-level sentiment analysis** examines individual sentences rather than an entire document. For example, in a restaurant review, the sentence "The waiter was polite" expresses positive sentiment, while "Our order arrived very late" expresses negative sentiment.

**Aspect-based sentiment analysis** identifies opinions about specific features of a product or service. For example, a customer reviewing a smartphone may express positive sentiment about its camera but negative sentiment about its battery.

Aspect-based analysis provides more detailed information because a single review may contain different opinions about different features (Liu, 2012).

### 2. Classification vs Regression

Classification and regression are two supervised machine learning approaches, but they produce different types of predictions.

**Classification** predicts categories or labels. In sentiment analysis, a classification model can determine whether a customer comment is positive, negative, or neutral. It is appropriate when the goal is to organize opinions into predefined groups.

**Regression** predicts numerical values. For example, a model might estimate a customer satisfaction score of 4.3 out of 5 based on the review's wording. Regression is appropriate when the degree of satisfaction matters, not just its category.

| Feature | Classification | Regression |
|---|---|---|
| Output | Category | Numerical value |
| Example | Positive / Negative | Satisfaction score: 4.3 |
| Common evaluation | Accuracy, Precision, F1 | MAE, RMSE, R² |
| Main purpose | Identify a class | Estimate a quantity |

Star ratings are **ordinal targets** because their categories have a meaningful order: five stars represents higher satisfaction than two stars.

They can be treated as classification when predicting exact rating categories, or as regression when estimating satisfaction numerically. Regression takes numerical differences into account, while ordinary classification treats ratings as separate categories. However, regression assumes that numerical distances between ratings are meaningful, which may not perfectly reflect customer opinions (Pang & Lee, 2008).

### 3. Linear Regression with TF-IDF

Term Frequency–Inverse Document Frequency (TF-IDF) converts text into numerical features. It gives greater importance to words that appear frequently in a particular document but are less common across the document collection.

For example, in customer service reviews, words such as "refund" or "delay" may provide useful information about the customer's experience.

Linear Regression uses these numerical features to predict a continuous value. Each feature receives a learned coefficient, and the model combines them with an intercept to estimate the review score.

The prediction is calculated as:

**Predicted score = Intercept + (Weight₁ × Feature₁) + ... + (Weightₙ × Featureₙ)**

Positive coefficients increase the predicted score, while negative coefficients decrease it, assuming other features remain unchanged.

A major challenge is **overfitting**, especially when the number of word features exceeds the number of training examples. TF-IDF can create thousands of features from a relatively small dataset. Linear Regression may fit unusual patterns or noise in the training data instead of learning relationships that generalize.

Having more features than examples does not automatically guarantee poor predictions, but it increases the risk of unstable coefficients and overfitting. Consequently, training error may be very low while prediction error on unseen reviews remains high. Regularization can reduce this problem (scikit-learn developers, n.d.).

### 4. Regularization

Regularization is a technique used to reduce overfitting by discouraging unnecessarily large model coefficients. It helps a model learn more stable relationships rather than relying heavily on individual training examples.

**Ridge Regression (L2 regularization)** extends ordinary Linear Regression by adding a penalty based on the sum of squared coefficients.

Its objective can be written as:

**Ridge loss = Sum of squared prediction errors + α × Sum of squared coefficients**

The parameter `alpha` (α) controls the strength of regularization.

- A small alpha applies a weak penalty, allowing more flexible coefficients.
- A large alpha applies a stronger penalty, shrinking coefficients toward zero.
- Excessively strong regularization can cause underfitting.

**Lasso Regression (L1 regularization)** instead penalizes the sum of the absolute values of coefficients. Unlike Ridge, Lasso can reduce some coefficients exactly to zero, effectively removing certain features.

| Feature | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | Squared coefficients | Absolute coefficients |
| Main effect | Shrinks coefficients | Can eliminate coefficients |
| Feature selection | Usually retains features | Can select fewer features |
| Useful when | Many features contribute information | A smaller feature set is desirable |

Both techniques attempt to improve generalization. The regularization strength should be selected using validation data or cross-validation rather than the final test set (scikit-learn developers, n.d.).

### 5. Evaluation Metrics

Regression models are evaluated by measuring the differences between predicted values and actual values. Three widely used metrics are Mean Absolute Error, Root Mean Squared Error, and R-squared.

Let `yᵢ` represent the actual value, `ŷᵢ` the predicted value, `ȳ` the mean actual value, and `n` the number of observations.

**Mean Absolute Error (MAE)** measures the average absolute difference between actual and predicted values.

MAE = (1/n) Σ |yᵢ − ŷᵢ|

For example, an MAE of 0.6 on a five-point rating scale means predictions differ from actual scores by an average of 0.6 rating points. Lower MAE indicates better predictions.

**Root Mean Squared Error (RMSE)** calculates the square root of the average squared prediction errors.

RMSE = √[(1/n) Σ (yᵢ − ŷᵢ)²]

RMSE gives greater weight to large errors because differences are squared before averaging. It is especially useful when large prediction mistakes have serious consequences, such as failing to identify highly dissatisfied customers.

**R-squared (R²)** measures model performance relative to predicting the mean of the observed target values.

R² = 1 − [Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²]

An R² value of 1 represents perfect predictions, while 0 means performance equivalent to always predicting the actual target mean. A **negative R²** indicates that the model performs worse than this mean-based reference.

Every regression model should be compared with a simple baseline, such as predicting the training mean or median. This shows whether the model provides a meaningful improvement over a simple prediction strategy (scikit-learn developers, n.d.).

### 6. Challenges in Sentiment Analysis

Sentiment analysis is difficult because human language often communicates opinions indirectly or depends on context. Important challenges include negation, mixed opinions, sarcasm, and domain differences.

**Negation:** Words such as "not," "never," and "hardly" can reverse or weaken sentiment. For example, "The service was hardly acceptable" expresses dissatisfaction even though "acceptable" may appear positive when examined alone.

**Mixed opinions:** A single review can contain conflicting evaluations. For example, "The delivery was quick, but the product quality was disappointing" combines positive and negative opinions, making one overall sentiment label less informative.

**Sarcasm:** People sometimes use positive words to express negative opinions. For example, "Wonderful, another three hours without electricity!" is likely a complaint despite containing the positive word "wonderful." Sarcasm detection frequently requires additional contextual information (Joshi et al., 2017).

**Domain differences:** The sentiment associated with a word can change across industries. For example, "unpredictable" may describe an entertaining novel positively but an unreliable banking application negatively. Models trained in one domain may therefore perform poorly in another (Blitzer et al., 2007).

One method for handling negation is **negation scope detection**. This identifies the words affected by a negation expression and marks them separately. For example, "The interface is not intuitive" could represent the affected phrase as `NOT_intuitive`, allowing the model to distinguish it from "intuitive."

However, simple approaches based on fixed word windows can incorrectly identify the scope of negation, particularly in long or complex sentences. More advanced linguistic methods can improve scope identification but still struggle with implied negation and ambiguous expressions (Councill et al., 2010).

### 7. Research Case Study

**Study:** Li et al. (2011), *Incorporating Reviewer and Product Information for Review Rating Prediction.*

This research investigated whether numerical review ratings could be predicted more accurately by combining review text with information about reviewers and products.

**Dataset:** The researchers evaluated their approach using two datasets: approximately 15,500 movie reviews with ratings on a four-point scale and 220,654 Epinions product reviews rated from one to five.

**Features:** The study represented review text using bag-of-words features and incorporated reviewer and product identities. Its proposed method used tensor factorization to model how the same opinion word could influence ratings differently across reviewers and products.

**Models compared:** The researchers compared their method against several baselines, including random and majority-rating predictions, linear regression, Support Vector Machine (SVM) classification, and matrix factorization.

**Results:** The proposed model achieved the following results reported in the original paper:

| Dataset | Linear Regression MAE | Proposed Model MAE |
|---|---:|---:|
| Movie reviews | 0.646 | 0.571 |
| Epinions reviews | 0.660 | 0.632 |

The proposed method achieved lower prediction error than the text-only Linear Regression baseline on both datasets. The researchers concluded that reviewer and product information can improve rating prediction because people express opinions differently.

**Limitation:** The proposed model requires information beyond review text, particularly reviewer and product identities. Therefore, its improvement cannot be attributed to text features alone, and the approach may be less useful when reliable information about new reviewers or products is unavailable.

This study demonstrates that review rating prediction benefits from considering both written sentiment and the context in which opinions are expressed (Li et al., 2011).

## References

Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. *Proceedings of the 45th Annual Meeting of the Association of Computational Linguistics*, 440–447. https://aclanthology.org/P07-1056/

Councill, I. G., McDonald, R., & Velikovich, L. (2010). What's great and what's not: Learning to classify the scope of negation for improved sentiment analysis. *Proceedings of the Workshop on Negation and Speculation in Natural Language Processing*, 51–59. https://aclanthology.org/W10-3110/

Joshi, A., Bhattacharyya, P., & Carman, M. J. (2017). Automatic sarcasm detection: A survey. *ACM Computing Surveys, 50*(5), Article 73. https://doi.org/10.1145/3124420

Li, F., Liu, N. N., Jin, H., Zhao, K., Yang, Q., & Zhu, X. (2011). Incorporating reviewer and product information for review rating prediction. *Proceedings of the Twenty-Second International Joint Conference on Artificial Intelligence*, 1820–1824. https://doi.org/10.5591/978-1-57735-516-8/IJCAI11-305

Liu, B. (2012). *Sentiment analysis and opinion mining*. Morgan & Claypool Publishers. https://books.google.com/books?id=Gt8g72e6MuEC

Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. *Foundations and Trends in Information Retrieval, 2*(1–2), 1–135. https://doi.org/10.1561/1500000011

scikit-learn developers. (n.d.). *Feature extraction*. scikit-learn documentation. https://scikit-learn.org/stable/modules/feature_extraction.html

scikit-learn developers. (n.d.). *Ridge*. scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html

scikit-learn developers. (n.d.). *Lasso*. scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html

scikit-learn developers. (n.d.). *Metrics and scoring: Quantifying the quality of predictions*. scikit-learn documentation. https://scikit-learn.org/stable/modules/model_evaluation.html

---

## Part B – Practical

### Task 1 – Explore the Hotel Reviews

The raw dataset contained **30,000 reviews**, three columns, and no missing values. It included **2,262** `No Positive` placeholders and **7,914** `No Negative` placeholders; there were **36** distinct rating values, with a mean score of **8.38**. These placeholders indicate that a review box was not filled in and are not the guest's actual comments.

### Task 2 – Clean the Data and Split

After replacing placeholders and combining the two review fields, **17** empty reviews and **604** duplicate texts were removed. The resulting file contained **29,379** reviews with `text` and `score` columns. Using `test_size=0.2` and `random_state=7` produced **23,503** training reviews (mean **8.368**) and **5,876** test reviews (mean **8.382**); ordinary classification-style `stratify` was not used because the target is a numerical score with many possible values.

### Task 3 – Mean and Median Baselines

| Baseline | Predicted score | MAE | RMSE |
|---|---:|---:|---:|
| Training mean | 8.368 | 1.315 | 1.645 |
| Training median | 8.800 | **1.257** | 1.697 |

The **median baseline** had the lower test MAE. The median minimizes the sum of absolute deviations in the training data, while the mean minimizes squared deviations; this also explains why the mean baseline had the lower RMSE in this experiment.

### Task 4 – Train Five Regression Pipelines

All five models were trained on the same 23,503 reviews using TF-IDF unigrams and bigrams with `min_df=2`. Model 1 used ordinary Linear Regression; Models 2–4 used Ridge with different `alpha` values; Model 5 used Ridge `alpha=1` after English stopword removal. Their individual training and test metrics are printed in `output.txt` and compared in the following table.

### Task 5 – Compare the Five Models

| Model | Training MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| 1. TF-IDF + Linear Regression | 0.0298 | 2.0025 | 2.5999 | -1.4996 |
| 2. TF-IDF + Ridge (α=0.1) | 0.2643 | 1.0075 | 1.3048 | 0.3704 |
| 3. TF-IDF + Ridge (α=1) | 0.6004 | **0.8971** | **1.1765** | **0.4881** |
| 4. TF-IDF + Ridge (α=10) | 0.8902 | 0.9430 | 1.2319 | 0.4388 |
| 5. TF-IDF + Ridge (α=1), stopwords removed | 0.6334 | 0.9304 | 1.2195 | 0.4501 |

**Model 1 overfitted most:** its training MAE was only **0.0298**, but its test MAE was **2.0025**. Among the Ridge models without stopword removal, the test-minus-training MAE gap decreased from **0.7431** at α=0.1 to **0.2966** at α=1 and **0.0528** at α=10. Model 3 obtained the lowest test error among the models evaluated, but choosing `alpha` from test-set results would bias the final evaluation; instead, I would tune it using a validation split or cross-validation on the training data and evaluate once on an untouched test set.

### Task 6 – Calculate MAE and RMSE by Hand

The first five test reviews produced these actual and Model 3 predicted scores. The error is **predicted − actual**.

| Review | Actual | Predicted | Error | Absolute error | Squared error |
|---|---:|---:|---:|---:|---:|
| 1 | 8.800000 | 8.459237 | -0.340763 | 0.340763 | 0.116119 |
| 2 | 9.600000 | 8.806379 | -0.793621 | 0.793621 | 0.629835 |
| 3 | 2.900000 | 5.719042 | 2.819042 | 2.819042 | 7.947000 |
| 4 | 9.600000 | 9.243447 | -0.356553 | 0.356553 | 0.127130 |
| 5 | 7.100000 | 9.549661 | 2.449661 | 2.449661 | 6.000841 |

**Manual MAE:** (0.340763 + 0.793621 + 2.819042 + 0.356553 + 2.449661) / 5 ≈ **1.35192827**.

**Manual RMSE:** √[(0.116119 + 0.629835 + 7.947000 + 0.127130 + 6.000841) / 5] ≈ **1.72168093**.

Using full-precision predictions, the sums were **6.75964137** for absolute errors and **14.82092619** for squared errors. Both manual calculations matched scikit-learn's MAE and RMSE on the same five reviews (`np.isclose()` returned `True`).

### Task 7 – Clip Predictions to the Valid Scale

Model 3 originally predicted values between **1.7472** and **11.6000**, so **303** predictions fell outside the permitted score range of 2.5–10. After clipping, test MAE improved from **0.8971** to **0.8835**, RMSE from **1.1765** to **1.1703**, and R² from **0.4881** to **0.4936**; **65.11%** of predictions were within one point of the true rating. Clipping helped because the actual labels cannot fall outside that range, so moving an out-of-range prediction toward the allowed interval cannot increase its absolute error.

### Task 8 – Negation and Stopwords

| Negated review (short description) | Model 3: stopwords kept | Model 5: stopwords removed |
|---|---:|---:|
| Breakfast not fresh; coffee cold | 8.2449 | 7.6140 |
| Hotel not quiet; nobody helped | 7.3898 | 8.4248 |
| Room never properly cleaned; towels not replaced | 7.0967 | 7.3814 |

The predictions changed when English stopwords were removed, which can delete negation terms such as `not` and alter n-grams. Keeping stopwords performed better overall: Model 3's test MAE was **0.8971**, compared with **0.9304** for Model 5. However, the first example moved in the opposite direction to the other two, showing that removing stopwords does not affect every prediction in the same way.

### Task 9 – Interpret Model 3 Feature Weights

The most negative coefficients were associated with **rude (-5.9005)**, **dirty (-5.5821)**, **not (-5.1484)**, **terrible (-5.0319)**, **worst (-4.7753)**, **poor (-4.2323)**, **bad (-3.8375)**, **nothing everything (-3.7144)**, **broken (-3.6010)**, and **horrible (-3.5725)**. The largest positive coefficients belonged to **excellent (3.1668)**, **amazing (3.1338)**, **perfect (2.7232)**, **beautiful (2.6907)**, **not to (2.6771)**, **great (2.6724)**, **fantastic (2.6510)**, **best (2.5199)**, **not far (2.4735)**, and **fault (2.4250)**.

The positive weight for **fault** is surprising because the word often suggests something negative. Three actual training reviews printed in `output.txt` contain phrases such as *"Could not fault our stay"*, *"Can t fault the hotel"*, and *"Couldn t fault it for the price"*. In those contexts, `fault` expresses satisfaction rather than a complaint, which plausibly explains its positive association in this dataset.

### Task 10 – Analyze the Largest Prediction Errors

The average predicted scores by rounded actual score band ranged from **6.533** for band 2 to **9.092** for band 10. Among the five largest overestimates, true ratings as low as **2.5–3.8** received predicted scores of approximately **7.9–9.8**; some reviews were very short, ambiguously worded, or described specific problems the model did not interpret adequately. Among the five largest underestimates, reviewers gave **9.2–10.0** despite text containing complaints or unclear phrases, so the model predicted only **4.7–6.3**. This shows that review wording and numerical ratings do not always agree, and that missing an unhappy guest can be especially serious.

### Task 11 – Predict Five New Reviews

| Review type | Original review | Model 3 clipped score |
|---|---|---:|
| Positive | The room was spotless, the staff welcomed us warmly, and the ocean view was amazing. | 10.0000 |
| Positive | Excellent breakfast and comfortable beds made this a wonderful family holiday. | 10.0000 |
| Negative | The bathroom smelled terrible, the heating was broken, and no one fixed it. | 4.3785 |
| Negative | We could not sleep because of loud noise, and the room was dirty. | 5.2563 |
| Mixed | The location was convenient and the staff friendly, but the wifi kept disconnecting. | 8.1811 |

The predictions generally reflect the sentiment of the written reviews. The mixed review's **8.1811** prediction was somewhat surprising because the repeated Wi-Fi failure could matter substantially to a guest, but the model also responded to the positive references to location and staff.

### Final Recommendation – Finding Unhappy Guests

**Model 3 is the strongest candidate among the five tested models**, but I would not rely on it alone to identify unhappy guests. Its original test MAE was approximately **0.90** rating points (or **0.88** after clipping), which is a useful improvement over the median baseline MAE of **1.257**, but the average hides serious errors. For example, one review rated **2.5** was predicted at **8.127**, potentially causing a genuinely unhappy customer to be missed. For this hotel use case, **overestimating** an unhappy guest's score is generally worse than underestimating a happy guest's score: a missed complaint may go unanswered, whereas an unnecessary follow-up is less harmful. I would use Model 3 to prioritize reviews for human attention, validate a threshold for identifying dissatisfied guests, and measure recall for genuinely low-rated reviews before using it operationally.
