# Assignment 6 – Sentiment Analysis

## Part A – Research

### 1. Definition and Levels of Sentiment Analysis

Sentiment analysis is a Natural Language Processing (NLP) task that identifies and interprets opinions, attitudes, and emotions expressed in text. It can determine whether a review is positive, negative, or neutral, or predict a numerical sentiment score.

There are three common levels of sentiment analysis:

**Document-level sentiment analysis:** This identifies the overall sentiment of an entire document or review. For example, a hotel review may be classified as positive if the guest mainly praises the hotel.

**Sentence-level sentiment analysis:** This identifies sentiment in individual sentences. For example, in "The room was clean. The breakfast was cold," the first sentence is positive while the second is negative.

**Aspect-based sentiment analysis (ABSA):** This identifies the specific aspect being discussed and the sentiment toward it. For example, "The location was excellent, but the Wi-Fi was unreliable" expresses positive sentiment about location and negative sentiment about Wi-Fi.

These approaches differ in their level of detail. Document-level analyzes the whole review, sentence-level analyzes individual sentences, and aspect-based analysis identifies opinions about specific features.

### 2. Classification, Regression, and Ordinal Ratings

**Classification** predicts categories or labels. For example, a model can classify a hotel review as positive, negative, or neutral.

**Regression** predicts numerical values. For example, a model can predict a hotel review score of 8.5 out of 10.

**Ordinal ratings** represent ordered categories. For example, a rating of 5 is higher than a rating of 4, but the difference between ratings may not always represent an equal difference in customer satisfaction.

In this assignment, regression is used because the target variable, `score`, is numerical and ranges from 2.5 to 10. Regression allows the model to predict a numerical hotel review score.

### 3. Linear Regression with TF-IDF and Overfitting

TF-IDF (Term Frequency–Inverse Document Frequency) converts text into numerical features that machine learning models can understand.

It measures how important a word is in a document compared with the entire collection of documents.

Linear Regression learns coefficients for the TF-IDF features and uses them to predict a numerical score.

Its prediction can be represented as:

\[
\hat{y} = \beta_0 + \beta_1x_1 + \beta_2x_2 + \cdots + \beta_px_p
\]

A positive coefficient increases the predicted score, while a negative coefficient decreases it.

**Overfitting** happens when a model learns the training data too closely and performs poorly on unseen data.

In this assignment, Linear Regression achieved a training MAE of 0.0298 but a test MAE of 2.0025. This large difference indicates overfitting.

### 4. Regularization: Ridge and Lasso

Regularization reduces overfitting by adding a penalty to large model coefficients.

**Ridge Regression (L2):** Ridge adds a penalty based on squared coefficient values. It reduces the influence of features but usually keeps all features in the model.

**Lasso Regression (L1):** Lasso adds a penalty based on absolute coefficient values. It can reduce some coefficients to exactly zero, which helps with feature selection.

The `alpha` parameter controls the strength of regularization. A higher alpha applies a stronger penalty.

Ridge is useful when many text features contribute information, while Lasso can be useful when only a smaller number of features are expected to be important.

### 5. MAE, RMSE, R², and Baselines

**Mean Absolute Error (MAE)** measures the average absolute difference between actual and predicted values.

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

A lower MAE means better predictions.

**Root Mean Squared Error (RMSE)** measures prediction error while giving larger errors more influence.

\[
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

**R² (Coefficient of Determination)** measures how much variation in the target variable is explained by the model.

- R² = 1 means a perfect prediction.
- R² = 0 means performance equivalent to predicting the mean under the R² definition.
- R² below 0 means the model performs worse than that reference.

A **baseline model** is a simple model used as a reference. It helps determine whether a more advanced machine learning model provides useful improvement.

### 6. Main Challenges in Sentiment Analysis

**Negation:** Words such as "not", "never", and "no" can reverse sentiment. For example, "good" is positive, while "not good" is negative.

**Mixed opinions:** A review may contain both positive and negative opinions. For example, a guest may like the hotel location but dislike the breakfast.

**Sarcasm:** Sarcasm occurs when the intended meaning differs from the literal words. For example, "Wonderful, another long wait" may express a negative opinion.

**Domain differences:** Words can have different meanings depending on the subject. A model trained on movie reviews may not perform equally well on hotel reviews.

These challenges make sentiment analysis difficult, especially for simple models that rely on individual words and phrases.

### 7. Case Study: Hotel Rating Prediction from Online Guest Feedback

A relevant research study is Nikolić, Stojanović, and Marjanović (2026), which investigated hotel rating prediction using online guest feedback.

The researchers used Booking.com reviews and compared traditional machine learning approaches, including TF-IDF with Ridge Regression, with neural network and transformer-based models.

The study demonstrated that review text can be used to predict numerical hotel ratings. It also showed that more advanced language models can achieve better prediction performance than traditional text models.

This research is relevant to the current assignment because both projects use hotel reviews to predict numerical scores from customer feedback.

The results should not be compared directly because the datasets, preprocessing methods, and evaluation procedures are different.

---

## Part B – Practical

The practical assignment uses the supplied `hotel_reviews.csv` dataset. The objective is to predict a hotel review score from the text written by customers.

The target variable is `score`, and the prediction task is regression.

### Task 1 – Explore the Dataset

The original dataset contains 30,000 rows and three columns:

- `Positive_Review`
- `Negative_Review`
- `Reviewer_Score`

There are no missing values in the original dataset.

The dataset contains:
- 2,262 `No Positive` placeholder values.
- 7,914 `No Negative` placeholder values.
- 36 different reviewer score values.
- Mean reviewer score: 8.382.
- Median reviewer score: 8.8.
- Minimum score: 2.5.
- Maximum score: 10.

The results show that most customers gave relatively high hotel ratings.

### Task 2 – Data Cleaning

The positive and negative review columns were cleaned by replacing placeholder values with empty strings.

The two review columns were combined into a single column called `text`.

The target column `Reviewer_Score` was renamed to `score`.

Whitespace was normalized, empty reviews were removed, and duplicate review texts were deleted.

The cleaning results were:

| Description | Result |
|---|---:|
| Original rows | 30,000 |
| Rows after removing empty reviews | 29,983 |
| Rows after removing duplicates | 29,379 |
| Missing text values | 0 |
| Duplicate reviews | 0 |
| Median words per review | 21 |
| Final mean score | 8.371 |

The final cleaned dataset contains 29,379 reviews.

### Task 3 – Train/Test Split

The cleaned dataset was divided into training and testing data using:

- `test_size = 0.2`
- `random_state = 7`

The split produced:

| Dataset | Number of reviews | Mean score |
|---|---:|---:|
| Training | 23,503 | 8.368 |
| Testing | 5,876 | 8.382 |

The `stratify` parameter was not used because the target variable is numerical and this is a regression task rather than a classification task.

### Task 4 – Baseline Models

Two baseline models were evaluated: the mean baseline and the median baseline.

The mean baseline predicts the average training score for every test review.

The median baseline predicts the median training score for every test review.

| Baseline | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean | 1.3149 | 1.6445 | -0.0001 |
| Median | 1.2569 | 1.6968 | -0.0646 |

The median baseline achieved a lower MAE, while the mean baseline achieved a lower RMSE.

These baseline results provide a reference for evaluating the machine learning models.

### Task 5 – TF-IDF with Linear Regression

TF-IDF was used to convert hotel review text into numerical features.

The vectorizer used:
- Lowercase text.
- Unigrams and bigrams (`ngram_range=(1, 2)`).
- `min_df=2`.

The model learned a vocabulary of 61,286 features.

The results were:

| Metric | Result |
|---|---:|
| Training MAE | 0.0298 |
| Test MAE | 2.0025 |
| Test RMSE | 2.5999 |
| Test R² | -1.4996 |

The lowest prediction was approximately -7.29, while the highest was approximately 25.00.

These results indicate severe overfitting. The model performed extremely well on training data but poorly on unseen test data.

### Task 6 – TF-IDF with Ridge Regression

Ridge Regression was used to reduce overfitting.

The model used TF-IDF with unigrams and bigrams and `Ridge(alpha=1.0)`.

The results were:

| Metric | Result |
|---|---:|
| Training MAE | 0.6004 |
| Test MAE | 0.8971 |
| Test RMSE | 1.1765 |
| Test R² | 0.4881 |

Ridge Regression performed much better than ordinary Linear Regression.

Regularization reduced the influence of large coefficients and improved the model's ability to generalize to unseen reviews.

### Task 7 – Keep Predictions Within the Score Range

The actual hotel scores range from 2.5 to 10.

However, regression models can predict values outside this range.

The Ridge model produced raw predictions ranging from approximately 1.7472 to 11.6000.

The `np.clip()` function was used to restrict predictions to the valid score range.

After clipping:

| Metric | Before clipping | After clipping |
|---|---:|---:|
| MAE | 0.8971 | 0.8835 |
| RMSE | 1.1765 | 1.1703 |
| R² | 0.4881 | 0.4936 |

Approximately 65.11% of predictions were within one point of the actual score.

Clipping slightly improved the evaluation results by correcting predictions outside the valid score range.

### Task 8 – Negation and Stopwords

Negation is important in sentiment analysis because words such as "not" can change the meaning of a sentence.

For example:

- "The room was clean."
- "The room was not clean."

Removing the word "not" can make a negative review appear positive.

Two Ridge models were compared:
1. A model that keeps English stopwords.
2. A model that removes English stopwords.

The results were:

| Model | MAE |
|---|---:|
| Stopwords kept | 0.8835 |
| Stopwords removed | 0.9153 |

Example predictions:

| Review | Stopwords kept | Stopwords removed |
|---|---:|---:|
| The room was not clean | 4.85 | 8.58 |
| The staff were not helpful | 5.27 | 9.09 |

The results demonstrate that removing negation words can negatively affect sentiment prediction.

Therefore, keeping important negation words is useful for this hotel review sentiment analysis task.

### Task 9 – What the Model Learned

Ridge Regression assigns coefficients to words and phrases.

Negative coefficients reduce the predicted score, while positive coefficients increase it.

The top negative features were:

- rude
- dirty
- not
- terrible
- worst
- poor
- bad
- nothing everything
- broken
- horrible

The top positive features were:

- excellent
- amazing
- perfect
- beautiful
- not to
- great
- fantastic
- best
- not far
- fault

These results show that the model learned associations between words and hotel review scores.

However, a word's coefficient does not represent its meaning in every context. For example, "fault" can appear in a positive expression such as "couldn't fault anything."

### Task 10 – Error Analysis

Error analysis was performed to understand where the Ridge model makes incorrect predictions.

The average predicted scores by rounded actual score band were:

| Actual score band | Average predicted score |
|---:|---:|
| 2 | 6.53 |
| 3 | 5.99 |
| 4 | 6.40 |
| 5 | 6.69 |
| 6 | 7.06 |
| 7 | 7.50 |
| 8 | 8.17 |
| 9 | 8.65 |
| 10 | 9.09 |

The model generally predicts higher scores for reviews with higher actual scores. However, predictions are often pulled toward the middle.

Examples of the largest overestimates:

1. Actual score: 3.8; predicted score: 9.76. Review: "Wifi very good All staff in the slow everything"
2. Actual score: 3.3; predicted score: 9.13. Review: "Nothing Every thing"
3. Actual score: 2.5; predicted score: 8.13. Review: "Cruel uncompromising booking staff"

Examples of the largest underestimates:

1. Actual score: 9.6; predicted score: 4.96. Review: "No regrigerator"
2. Actual score: 9.2; predicted score: 4.68. Review: "bed sheaths were not clean"
3. Actual score: 10.0; predicted score: 6.11. Review: "Room dising"

These errors show that short, unclear, or mixed reviews can be difficult for a simple text model to interpret.

### Task 11 – Predict New Reviews

The trained Ridge model was tested on five new reviews.

| New review | Predicted score |
|---|---:|
| Great location and very friendly staff, the room was spotless | 9.99 |
| Breakfast was good but the room was small | 7.51 |
| The bed was comfortable but the wifi did not work | 7.56 |
| The room was dirty and the staff were rude | 3.27 |
| Excellent hotel, amazing service and beautiful rooms | 10.00 |

The model predicts high scores for strongly positive reviews and lower scores for strongly negative reviews.

The results demonstrate how a trained regression model can estimate hotel ratings from new customer feedback.

### Business Recommendation

The Ridge Regression model is a useful starting point for hotel review analysis.

After clipping, it achieved a test MAE of 0.8835 and an R² of 0.4936. This indicates that it can learn useful patterns from customer reviews, although some prediction errors remain.

A hotel could use the model to identify reviews that may indicate customer dissatisfaction and prioritize them for staff review.

However, the model should not be used as the only decision-making system. Human staff should review important cases because text may contain sarcasm, mixed opinions, unclear expressions, or contradictions between the review and the numerical rating.

---

## References

1. Pang, B., & Lee, L. (2008). *Opinion Mining and Sentiment Analysis*. Foundations and Trends in Information Retrieval, 2(1–2), 1–135. https://www.cs.cornell.edu/home/llee/omsa/omsa.pdf

2. Liu, B. (2020). *Sentiment Analysis: Mining Opinions, Sentiments, and Emotions*. Cambridge University Press.

3. Scikit-learn. *Ridge Regression Documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html

4. Scikit-learn. *Lasso Regression Documentation*. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html

5. Scikit-learn. *Model Evaluation: Regression Metrics*. https://scikit-learn.org/stable/modules/model_evaluation.html

6. *Evolving Techniques in Sentiment Analysis: A Comprehensive Review*. (2025). https://pmc.ncbi.nlm.nih.gov/articles/PMC11828215/

7. *Sentiment Analysis Methods, Applications, and Challenges: A Systematic Literature Review*. (2024). https://doi.org/10.1016/j.jksuci.2024.102048

8. Nikolić, M., Stojanović, M., & Marjanović, M. (2026). *Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis*. Computers, 15(6), 374. https://doi.org/10.3390/computers15060374