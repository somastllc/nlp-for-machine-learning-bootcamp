# Assignment 6: Sentiment Analysis
## Part A – Research and Conceptual Understanding

### 1. What Is Sentiment Analysis?

Sentiment Analysis is a Natural Language Processing (NLP) technique used to identify and classify opinions, emotions, or attitudes expressed in text. It helps determine whether a piece of text expresses a positive, negative, or neutral sentiment.

For example:
- **Positive:** "The hotel was excellent, and the staff were friendly."
- **Negative:** "The room was dirty, and the service was terrible."
- **Neutral:** "The hotel is located near the airport."

Sentiment Analysis is widely used in customer reviews, social media monitoring, product feedback, and business decision-making.

### 2. Levels of Sentiment Analysis

Sentiment Analysis can be performed at different levels:

#### 2.1 Document-Level Sentiment Analysis
This level analyzes an entire document, review, or paragraph and assigns one overall sentiment label.

**Example:**

"The hotel was comfortable, clean, and affordable."

Overall sentiment: Positive.

#### 2.2 Sentence-Level Sentiment Analysis
This level analyzes each sentence individually to determine its sentiment.

**Example:**

- "The room was clean." — Positive
- "The food was expensive." — Negative

#### 2.3 Aspect-Based Sentiment Analysis
This level identifies sentiment toward specific aspects or features of a product or service.

**Example:**

"The hotel staff were friendly, but the room was small."

| Aspect | Sentiment |
|---|---|
| Hotel staff | Positive |
| Room | Negative |

Aspect-Based Sentiment Analysis provides more detailed information than document-level analysis.

### 3. Sentiment Analysis as a Regression Problem

Sentiment Analysis can be treated as either a classification or regression problem.

In classification, sentiment is assigned to a category, such as positive, negative, or neutral.

In regression, sentiment is represented by a numerical score. For example, a hotel review rating may range from 1 to 5 stars.

| Rating | Sentiment |
|---|---|
| 1 | Very Negative |
| 2 | Negative |
| 3 | Neutral |
| 4 | Positive |
| 5 | Very Positive |

Regression models can predict a numerical sentiment rating based on the text of a review.

However, star ratings are ordinal values, meaning that their order is meaningful, but the distance between consecutive ratings may not be perfectly equal.

### 4. Linear Regression for Sentiment Analysis

Linear Regression is a supervised machine learning algorithm that predicts a continuous numerical value based on input features.

In text-based sentiment analysis, text must first be converted into numerical features using techniques such as:

- Bag of Words
- CountVectorizer
- TF-IDF (Term Frequency–Inverse Document Frequency)

A Linear Regression model can then learn relationships between the text features and sentiment ratings.

The general equation is:

\[
y = \beta_0 + \beta_1x_1 + \beta_2x_2 + \cdots + \beta_nx_n
\]

Where:

- \(y\) = predicted sentiment score
- \(\beta_0\) = intercept
- \(\beta_i\) = coefficient for a feature
- \(x_i\) = numerical text feature

#### Limitations of Linear Regression

Linear Regression has several limitations when applied to text sentiment analysis:

- It may produce predictions outside the valid rating range.
- It cannot easily understand context or word relationships.
- It may be affected by high-dimensional text features.
- It may overfit when there are many features and insufficient training data.
- It may struggle with sarcasm, negation, and mixed sentiments.

For example, the sentence "The food was not good" contains the positive word "good," but the word "not" changes the meaning.

### 5. Ridge Regression vs. Lasso Regression

Ridge and Lasso Regression are regularization techniques used to reduce overfitting in machine learning models.

#### 5.1 Ridge Regression

Ridge Regression uses L2 regularization. It penalizes large coefficients and reduces their magnitude.

Its objective function is:

\[
\text{Loss} = \text{RSS} + \lambda \sum_{j=1}^{n}\beta_j^2
\]

Where:

- RSS = Residual Sum of Squares
- \(\lambda\) = regularization strength
- \(\beta_j\) = model coefficients

Ridge Regression usually keeps all features but reduces their coefficients.

#### 5.2 Lasso Regression

Lasso Regression uses L1 regularization. It can reduce some coefficients exactly to zero.

Its objective function is:

\[
\text{Loss} = \text{RSS} + \lambda \sum_{j=1}^{n}|\beta_j|
\]

Lasso can perform feature selection by removing less important features.

#### 5.3 Comparison

| Feature | Ridge Regression | Lasso Regression |
|---|---|---|
| Regularization | L2 | L1 |
| Shrinks coefficients | Yes | Yes |
| Can set coefficients to zero | Usually no | Yes |
| Feature selection | Limited | Automatic |
| Useful for correlated features | Often useful | May select one among correlated features |

For text sentiment analysis, Ridge Regression can be useful when many text features contribute to sentiment. Lasso Regression can be useful when selecting a smaller number of important words.

### 6. Evaluation Metrics for Regression

Regression models can be evaluated using different metrics.

#### 6.1 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values.

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

A lower MAE indicates better predictions.

For example, an MAE of 0.8 means that the model's predictions are off by approximately 0.8 rating points on average.

#### 6.2 Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction errors.

\[
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

RMSE penalizes large errors more strongly than MAE.

A lower RMSE indicates better model performance.

#### 6.3 R-squared (R²)

R² measures how much of the variation in the target variable is explained by the model.

\[
R^2 = 1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}{\sum_{i=1}^{n}(y_i-\bar{y})^2}
\]

Interpretation:

- \(R^2 = 1\): Perfect prediction.
- \(R^2 = 0\): The model performs like predicting the mean.
- \(R^2 < 0\): The model performs worse than predicting the mean.

### 7. Challenges in Sentiment Analysis

Sentiment Analysis has several important challenges:

#### 7.1 Negation
Negation can change the meaning of a sentence.

Example: "The service was not excellent."

A model may incorrectly interpret the word "excellent" as positive.

#### 7.2 Sarcasm
Sarcasm expresses sentiment indirectly.

Example: "Wonderful! I waited three hours for my food."

The word "Wonderful" is positive, but the overall meaning is negative.

#### 7.3 Mixed Sentiment
A review may contain both positive and negative opinions.

Example: "The room was clean, but the staff were rude."

#### 7.4 Domain Dependency
Words may have different meanings in different domains.

For example, the word "unpredictable" may be positive when describing a movie but negative when describing a product's performance.

#### 7.5 Data Quality
Duplicate reviews, missing values, inconsistent ratings, and incorrect labels can reduce model performance.

### 8. Real-World Case Study

**Title:** Predicting Hotel Review Ratings Using Sentiment Analysis

A study by Nikolić et al. (2026) investigated hotel review rating prediction using machine learning and deep learning techniques.

The study used a dataset containing Booking.com hotel reviews. The research explored the relationship between review text and numerical ratings.

The study reported that the DistilBERT model achieved the following results:

| Metric | Result |
|---|---:|
| MAE | 0.437 |
| RMSE | 0.6979 |
| R² | 0.8217 |

These results indicate that the model was able to predict hotel ratings with relatively low prediction error and explain a substantial portion of the variation in ratings.

**Business Application:**

Hotel businesses can use sentiment analysis to:

- Understand customer satisfaction.
- Identify problems in hotel services.
- Analyze customer feedback automatically.
- Support management decision-making.
- Improve customer experience.

**Reference:**

Nikolić et al. (2026). *Computers, 15(6), 374.*

https://doi.org/10.3390/computers15060374

### 9. Conclusion

Sentiment Analysis is an important NLP application that helps organizations understand opinions expressed in textual data. It can be implemented as a classification or regression problem depending on the target variable.

Linear Regression provides a simple approach to predicting numerical sentiment ratings, while Ridge and Lasso Regression help reduce overfitting. MAE, RMSE, and R² are useful metrics for evaluating regression performance.

Although sentiment analysis is useful in many real-world applications, challenges such as negation, sarcasm, mixed sentiment, and domain dependency must be considered when building reliable models.

### References

1. Pang, B., & Lee, L. (2008). *Opinion Mining and Sentiment Analysis*. Foundations and Trends in Information Retrieval.
2. Nikolić et al. (2026). *Computers, 15(6), 374*. https://doi.org/10.3390/computers15060374
3. Research on sentiment analysis in hotel reviews and customer feedback.

## Practical Part B: Answers and Results

### Task 1: Dataset Exploration and Cleaning

The initial dataset contained 30,000 rows and three columns: `Positive_Review`, `Negative_Review`, and `Reviewer_Score`. There were no missing values in the original columns. The average reviewer score was 8.38, the median was 8.80, and the scores ranged from 2.5 to 10.0, with 36 unique score values.

During data cleaning, 2,262 reviews contained the placeholder “No Positive” and 7,914 contained “No Negative.” After combining the positive and negative reviews, normalizing whitespace, removing empty reviews, and removing duplicates, the final dataset contained 29,379 rows and two columns: `text` and `score`. The final mean score was 8.37, and the median review length was 21 words.

### Task 2: Train/Test Split

The cleaned dataset was divided into 80% training data and 20% testing data using `test_size=0.2` and `random_state=7`.

- Total reviews: 29,379
- Training reviews: 23,503
- Test reviews: 5,876
- Training mean score: 8.37
- Test mean score: 8.38

Stratification was not used because the target variable is a continuous numerical score rather than a classification label. The training and testing mean scores are very close, indicating that the split has similar average score distributions.

### Task 3: Baseline Models

The mean baseline predicted 8.37 for every test review, while the median baseline predicted 8.80.

| Baseline | MAE | RMSE |
|---|---:|---:|
| Mean | 1.315 | 1.645 |
| Median | 1.257 | 1.697 |

The median baseline achieved the lower MAE because it minimizes the sum of absolute errors more effectively for this test set. However, the mean baseline achieved a lower RMSE because RMSE penalizes larger errors more strongly.

### Task 4: Regression Models

Five TF-IDF regression models were trained and evaluated.

| Model | Train MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.030 | 2.003 | 2.600 | -1.500 |
| Ridge alpha=0.1 | 0.264 | 1.007 | 1.305 | 0.370 |
| Ridge alpha=1 | 0.600 | 0.897 | 1.177 | 0.488 |
| Ridge alpha=10 | 0.890 | 0.943 | 1.232 | 0.439 |
| Ridge alpha=1 + Stopwords | 0.633 | 0.930 | 1.220 | 0.450 |

Ridge Regression with alpha=1 achieved the best Test MAE, Test RMSE, and Test R² among the five models. Its Test MAE was 0.897, meaning that its predictions were approximately 0.90 score points away from the actual scores on average.

### Task 5: Model Comparison and Overfitting

Linear Regression showed the strongest overfitting because its Training MAE was only 0.030, while its Test MAE was 2.003. This large difference indicates that the model learned the training reviews very closely but performed poorly on unseen reviews.

Increasing Ridge alpha from 0.1 to 1 improved the Test MAE from 1.007 to 0.897. Increasing alpha further to 10 slightly worsened the Test MAE to 0.943, suggesting that excessive regularization can reduce model performance. The alpha value should ideally be selected using validation data or cross-validation instead of the test set, because repeatedly choosing a model based on test results can cause data leakage during model selection.

### Task 6: Manual MAE and RMSE Calculation

The first five test reviews were used to calculate MAE and RMSE manually for Ridge alpha=1.

| Review | Actual Score | Predicted Score | Absolute Error | Squared Error |
|---|---:|---:|---:|---:|
| 1 | 8.8 | 8.46 | 0.341 | 0.116 |
| 2 | 9.6 | 8.81 | 0.794 | 0.630 |
| 3 | 2.9 | 5.72 | 2.819 | 7.947 |
| 4 | 9.6 | 9.24 | 0.357 | 0.127 |
| 5 | 7.1 | 9.55 | 2.450 | 6.001 |

The manual calculations produced:

- Manual MAE: 1.352
- Manual RMSE: 1.722

The results were identical to the calculations performed using Scikit-learn. This confirms that the manual formulas were applied correctly.

### Task 7: Clipping Predictions

The raw predictions from Ridge alpha=1 ranged from 1.75 to 11.60, which exceeded the valid score range of 2.5–10.0. Clipping was applied using `np.clip()` to keep the predictions within the allowed range.

| Metric | Raw Model | Clipped Model |
|---|---:|---:|
| MAE | 0.897 | 0.884 |
| RMSE | 1.177 | 1.170 |
| R² | 0.488 | 0.494 |

After clipping, the MAE decreased to 0.884 and the R² increased to 0.494. Approximately 65.1% of the clipped predictions were within one score point of the actual score. Clipping helped slightly because predictions outside the valid score range were adjusted to realistic values.

### Task 8: Negation and Stopword Removal

The model that kept stopwords performed better than the model that removed them.

| Model | MAE | RMSE |
|---|---:|---:|
| Stopwords kept | 0.884 | 1.170 |
| Stopwords removed | 0.915 | 1.213 |

The English stopword list can remove important negation words such as “not.” For example, the prediction for “The room was not clean” was 4.85 when stopwords were kept, but 8.58 when stopwords were removed. This demonstrates that removing negation words can change a negative review into something that appears positive to the model.

### Task 9: Model Coefficients

The top negative words and phrases were:

`rude`, `dirty`, `not`, `terrible`, `worst`, `poor`, `bad`, `nothing everything`, `broken`, and `horrible`.

The top positive words and phrases were:

`excellent`, `amazing`, `perfect`, `beautiful`, `not to`, `great`, `fantastic`, `best`, `not far`, and `fault`.

The word “small” was selected as a surprising feature. The training reviews showed that it could appear in both positive and negative contexts. For example, one review described a small room but a comfortable bed, while another described a small room and an unsatisfactory bathroom layout. This shows that a word’s meaning depends on the surrounding context, and a single word may not accurately represent the overall sentiment.

### Task 10: Error Analysis

The average predicted scores for each rounded true score band were:

| True Score Band | Average Predicted Score |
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

The model tended to overestimate low scores and underestimate high scores. For example, a review with a true score of 3.8 received a predicted score of 9.76, while a review with a true score of 9.6 received a predicted score of 4.96. This behavior is related to the dataset’s high average score and the limited information available in some short reviews.

The five largest overestimates included reviews such as “Wifi very good All staff in the slow everything” and “Nothing Every thing.” The five largest underestimates included “No regrigerator,” “bed sheaths were not clean,” and “Room dising.” These examples demonstrate that short, unclear, mixed, or unusual reviews can lead to large prediction errors.

### Task 11: Predicting New Reviews

Ridge alpha=1 was used to predict scores for five new reviews.

| Review Type | Predicted Score |
|---|---:|
| Positive: Wonderful hotel, clean room, friendly staff | 9.28 |
| Positive: Excellent location, comfortable bed, delicious breakfast | 9.51 |
| Negative: Dirty room, rude staff, terrible service | 2.67 |
| Negative: Noisy hotel, uncomfortable bed, bad breakfast | 5.80 |
| Mixed: Excellent location but small room and poor wifi | 6.61 |

The predictions generally matched the sentiment of the reviews. Positive reviews received high scores, while the strongly negative review received a low score. The mixed review received a moderate score because it contained both positive and negative aspects. The second negative review received a score of 5.80, which may be higher than expected, showing that the model does not always capture the intensity of negative sentiment accurately.

## Overall Conclusion

The experiment demonstrated that TF-IDF combined with Ridge Regression can predict hotel review scores from text. Linear Regression overfitted the training data, while Ridge Regression reduced overfitting through regularization. Ridge alpha=1 achieved the best performance, with a Test MAE of 0.897 and a Test R² of 0.488 before clipping.

Clipping slightly improved the results, producing an MAE of 0.884 and an R² of 0.494. Keeping stopwords also improved performance because negation words are important for sentiment analysis. Overall, the model is useful for estimating customer sentiment, but it can still struggle with short reviews, mixed opinions, and reviews whose text does not clearly match the assigned score.
