

### 1. Sentiment Analysis

Sentiment analysis is a Natural Language Processing (NLP) technique used to identify opinions and emotions in text. It classifies text as positive, negative, or neutral.

There are three main levels of sentiment analysis:

- **Document-level:** Analyzes the overall sentiment of a complete document or review. Example: A customer writes a hotel review, and the system classifies the entire review as positive.
- **Sentence-level:** Analyzes the sentiment of each individual sentence. Example: "The food was excellent, but the service was slow." The first sentence is positive, while the second is negative.
- **Aspect-based:** Identifies sentiment about specific features of a product or service. Example: "The camera is excellent, but the battery is weak." Camera = Positive; Battery = Negative.

### 2. Classification and Regression

Classification predicts categories or classes, while regression predicts numerical values.

- **Classification:** Predicts categories such as positive, negative, or neutral.
- **Regression:** Predicts numerical values such as a customer rating of 4.5 out of 5.

In sentiment analysis, classification is used when predicting sentiment categories, while regression is used when predicting numerical sentiment scores or ratings.

**Ordinal targets:**

Star ratings from 1 to 5 are ordinal because they have a natural order.

They can be treated in two ways:

1. Classification: Predict one of the five rating classes.
2. Regression: Predict a numerical rating, such as 3.7 or 4.5.

Regression considers the distance between ratings, while classification treats each rating as a separate category.

### 3. Linear Regression with TF-IDF Features

Linear Regression is a machine learning algorithm used to predict numerical values.

TF-IDF converts text into numerical features that a machine learning model can understand. Linear Regression uses these features to predict review ratings.

Example:

- Input: "The movie was excellent and interesting."
- TF-IDF: Converts words into numerical values.
- Model: Learns relationships between words and ratings.
- Output: Predicted rating = 4.5.

**Why does Linear Regression overfit?**

Overfitting happens when a model learns the training data too closely, including noise and unnecessary details.

When there are more word features than training examples, Linear Regression may have too many parameters compared to the available data.

As a result:

- The model may memorize the training data.
- It may perform very well on training data.
- It may perform poorly on new, unseen data.

This is called overfitting.

### 4. Regularization: Ridge and Lasso

Regularization is a technique used to reduce overfitting by adding a penalty to large model coefficients.

**Ridge Regression (L2):**

Ridge adds a penalty based on the squared values of the coefficients.

- It reduces large coefficients.
- It usually keeps all features in the model.
- It helps prevent overfitting.

**Alpha parameter:**

The `alpha` parameter controls the strength of regularization.

- Small alpha: Weak regularization.
- Large alpha: Strong regularization.
- Alpha = 0: No regularization.

**Ridge vs Lasso:**

| Ridge (L2) | Lasso (L1) |
|---|---|
| Uses squared coefficients | Uses absolute coefficients |
| Reduces coefficient values | Can make coefficients exactly zero |
| Usually keeps all features | Can remove unnecessary features |
| Helps reduce overfitting | Helps reduce overfitting and select features |

Both methods help improve model generalization.

### 5. Regression Evaluation Metrics

Regression models use different metrics to measure prediction errors and performance.

**Mean Absolute Error (MAE):**

MAE measures the average absolute difference between actual and predicted values.

Formula:

MAE = (1/n) × Σ|yᵢ - ŷᵢ|

A lower MAE indicates better predictions.

**Root Mean Squared Error (RMSE):**

RMSE measures the square root of the average squared prediction errors.

Formula:

RMSE = √[(1/n) × Σ(yᵢ - ŷᵢ)²]

RMSE gives more importance to large errors because the errors are squared.

**R-squared (R²):**

R² measures how well the model explains the variation in the target values.

Formula:

R² = 1 - [Σ(yᵢ - ŷᵢ)² / Σ(yᵢ - ȳ)²]

- R² = 1: Perfect prediction.
- R² = 0: Same performance as predicting the mean.
- R² less than 0: Worse than predicting the mean.

**When is RMSE more useful than MAE?**

RMSE is more useful when large prediction errors are especially important because it penalizes them more heavily.

**What does negative R² mean?**

Negative R² means the model performs worse than a simple model that always predicts the average target value.

**Why compare with a baseline?**

A baseline provides a simple reference for evaluating a machine learning model. A complex model should perform better than a simple baseline to demonstrate its usefulness.

### 6. Main Challenges of Sentiment Analysis

Sentiment analysis has several challenges:

**1. Negation**

Negation changes the meaning of words or sentences.

Example:
- "The movie is good." = Positive.
- "The movie is not good." = Negative.

One solution is negation handling. The system can identify words such as "not" and change the sentiment scope of nearby words.

For example, it can transform "not good" into "NOT_good".

**Limitation:** This method may fail with complex sentences such as "I do not think the movie is bad."

**2. Mixed Opinions**

A review may contain both positive and negative opinions.

Example: "The food was delicious, but the service was poor."

The system must identify both sentiments correctly.

**3. Sarcasm**

Sarcasm happens when someone says something but means the opposite.

Example: "Great! My computer crashed again."

A simple sentiment model may classify this as positive because of the word "Great".

**4. Domain Differences**

Words can have different meanings depending on the subject or industry.

Example:
- In a movie review, "unpredictable" may describe a good story.
- In a product review, "unpredictable" may describe a bad product.

A model trained on one domain may not perform well in another domain.

**Conclusion:** Sentiment analysis requires understanding context, language, opinions, and the domain of the text.

### 7. Case Study: Predicting Review Ratings from Text

A relevant research topic is predicting customer ratings using text features and machine learning.

**Research Topic:** Predicting Customer Review Ratings Using Machine Learning.

**1. Dataset:**

Amazon product reviews can be used as a dataset. The data includes:

- Review text.
- Star ratings (1–5).
- Product ID.
- User ID.

**2. Features:**

TF-IDF converts review text into numerical features. These features help machine learning models learn relationships between words and customer ratings.

**3. Models Compared:**

- **Linear Regression:** Predicts numerical ratings using text features.
- **Ridge Regression:** Uses regularization to reduce overfitting.
- **Baseline Model:** Predicts the average rating for every review.

**4. Evaluation:**

MAE and RMSE can be used to measure prediction errors. Lower values indicate better predictions.

**5. Conclusion:**

This case study demonstrates how Natural Language Processing and Machine Learning can be used to predict customer ratings from review text. TF-IDF and Ridge Regression provide an approach for converting customer opinions into numerical predictions.

**Reference:**

Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification. *Proceedings of EMNLP 2014.*

https://aclanthology.org/D14-1181/


# Lesson 6 – Part B: Hotel Review Sentiment Analysis and Regression

## 1. Dataset Exploration

The cleaned hotel review dataset contains **29,379 reviews** with two columns: `text` and `score`.

There are no missing text values, missing scores, or duplicate reviews. The dataset contains 36 different score values.

The average review score is **8.37**, with a minimum of 2.5 and a maximum of 10. The median score is 8.8.

This shows that most reviews have relatively high scores. Therefore, the dataset contains more positive reviews than very negative reviews.

## 2. Data Cleaning and Train/Test Split

The data processing script cleaned the original hotel reviews by handling placeholder values, combining positive and negative review text, normalizing whitespace, removing empty reviews, and removing duplicate reviews.

The cleaned dataset was saved as `clean_hotel_reviews_practice.csv`.

The regression script divided the data into:

- Training set: 23,503 reviews (80%).
- Test set: 5,876 reviews (20%).

The split used `random_state=7` to make the results reproducible.

The training mean score was 8.368, while the test mean score was 8.382.

Stratification was not used because this is a regression problem. The target variable is a numerical score rather than a class label.

## 3. Baseline Models

Two baseline models were tested using the training data.

| Baseline | MAE | RMSE |
|---|---:|---:|
| Mean baseline | 1.315 | 1.645 |
| Median baseline | 1.257 | 1.697 |

The median baseline achieved the lower MAE of **1.257**.

The median is useful for minimizing absolute prediction errors because it is less affected by extreme values. However, the mean baseline achieved a lower RMSE.

This comparison gives us a simple performance level that the machine learning models should improve upon.

## 4. Five Regression Models

Five TF-IDF regression pipelines were trained using the same training and test split.

| Model | Training MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.030 | 2.003 | 2.600 | -1.500 |
| Ridge (alpha=0.1) | 0.264 | 1.007 | 1.305 | 0.370 |
| Ridge (alpha=1) | 0.600 | 0.897 | 1.177 | 0.488 |
| Ridge (alpha=10) | 0.890 | 0.943 | 1.232 | 0.439 |
| Ridge (alpha=1, stopwords removed) | 0.633 | 0.930 | 1.220 | 0.450 |

**Model 3, Ridge with alpha=1, achieved the best overall test performance.** It had the lowest test MAE of 0.897, the lowest RMSE of 1.177, and the highest R² of 0.488.

Its performance was also better than both baseline models in terms of MAE.

## 5. Model Comparison and Overfitting

Linear Regression showed the strongest signs of overfitting. Its training MAE was only 0.030, but its test MAE increased to 2.003. The train-test MAE gap was 1.973.

The Ridge models reduced this problem by applying regularization.

| Ridge Model | Training MAE | Test MAE | MAE Gap |
|---|---:|---:|---:|
| Alpha = 0.1 | 0.264 | 1.007 | 0.743 |
| Alpha = 1 | 0.600 | 0.897 | 0.297 |
| Alpha = 10 | 0.890 | 0.943 | 0.053 |

As alpha increased, the difference between training and test MAE became smaller. However, a smaller gap did not always mean better test performance.

Alpha=1 gave the best test MAE, while alpha=10 had the smallest gap.

Choosing alpha by repeatedly checking the final test set would cause data leakage. A better approach is to use validation data or cross-validation on the training set, select the best alpha, and evaluate the final model once on the untouched test set.

## 6. Manual MAE and RMSE Calculations

The first five test reviews were used to calculate MAE and RMSE manually using Model 3.

| Review | Actual Score | Predicted Score | Absolute Error |
|---|---:|---:|---:|
| 1 | 8.8 | 8.459 | 0.341 |
| 2 | 9.6 | 8.806 | 0.794 |
| 3 | 2.9 | 5.719 | 2.819 |
| 4 | 9.6 | 9.243 | 0.357 |
| 5 | 7.1 | 9.550 | 2.450 |

The manual calculations produced:

- Manual MAE: 1.3519
- Manual RMSE: 1.7217

The scikit-learn calculations produced exactly the same results:

- Scikit-learn MAE: 1.3519
- Scikit-learn RMSE: 1.7217

This confirms that the manual calculations were correct.

These metrics are based only on the first five test reviews, not the complete test dataset.

## 7. Clipping Predictions

Model 3 produced some predictions outside the valid hotel score range of 2.5 to 10.

The minimum raw prediction was 1.747, while the maximum was 11.6.

The predictions were clipped using `np.clip()` to keep them within the valid score range.

| Metric | Raw Predictions | Clipped Predictions |
|---|---:|---:|
| MAE | 0.897 | 0.884 |
| RMSE | 1.177 | 1.170 |
| R² | 0.488 | 0.494 |

Clipping slightly improved all three metrics.

Approximately **65.11%** of the clipped predictions were within one point of the actual review score.

This means the model gives reasonably close predictions for many reviews, but it still makes significant errors for some individual reviews.

## 8. Negation Comparison

Model 3 kept English stopwords, while Model 5 removed English stopwords.

Three negative reviews were tested:

| Review | Model 3 | Model 5 |
|---|---:|---:|
| Breakfast was not good and coffee was not fresh. | 7.78 | 9.21 |
| Room was not clean and bathroom was not comfortable. | 5.30 | 8.35 |
| Staff were not friendly and service was not helpful. | 5.01 | 9.32 |

Model 5 gave much higher predictions for all three negative reviews.

This happens because English stopword removal can remove important words such as "not" and "no". These words change the meaning of a sentence.

For example, "not good" has a negative meaning, but removing "not" can leave the word "good", which may mislead the model.

Therefore, keeping stopwords is important when analyzing hotel reviews that contain negation.

## 9. Feature Weights

Model 3 learned positive and negative feature weights from the training reviews.

The ten most negative features included:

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

The ten most positive features included:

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

Negative weights indicate that a feature is associated with lower predicted scores, while positive weights indicate an association with higher predicted scores.

The feature "fault" was selected as a surprising example because it had a positive weight of 2.425.

Three training reviews containing this word showed phrases such as "couldn't fault our stay at all" and "can't fault the hotel".

Although the word "fault" can have a negative meaning, it can also appear in positive expressions. The model learns from how words appear in the training data rather than understanding their meaning like a human.

## 10. Error Analysis

The clipped Model 3 predictions were analyzed by grouping actual scores into rounded score bands.

| Actual Score Band | Average Predicted Score |
|---|---:|
| 2 | 6.53 |
| 3 | 5.99 |
| 4 | 6.40 |
| 5 | 6.69 |
| 6 | 7.06 |
| 7 | 7.50 |
| 8 | 8.17 |
| 9 | 8.65 |
| 10 | 9.09 |

The model tends to predict higher scores for reviews with very low actual scores. For example, reviews in the score band of 2 received an average predicted score of 6.53.

The five largest overestimates included reviews about poor staff service, booking problems, and paid Wi-Fi. One review with an actual score of 3.8 received a prediction of 9.76.

The five largest underestimates included short reviews such as "No refrigerator" with an actual score of 9.6 and "Room design" with an actual score of 10.

These examples show that short reviews may not provide enough information for the model to predict the overall experience correctly.

The model can also struggle when the written review and numerical score appear inconsistent. A guest may give a high score despite mentioning a problem, or give a low score while writing very little negative text.

## 11. Predictions for Five New Reviews

Model 3 was tested on five new hotel reviews.

| Review | Predicted Score |
|---|---:|
| Excellent hotel, spotless room and friendly staff. | 9.87 |
| Wonderful breakfast, comfortable bed and perfect location. | 9.78 |
| Dirty room, bad bathroom smell and rude staff. | 3.75 |
| Uncomfortable bed, heating problems and disappointing breakfast. | 6.48 |
| Excellent location and kind staff, but noisy room and unreliable Wi-Fi. | 7.90 |

The first two positive reviews received high predictions, while the third negative review received a low prediction.

The fourth review received a moderate score because it contains several negative details. The fifth received a relatively high score because it combines positive and negative information.

These results show that the model can identify some general sentiment patterns in new hotel reviews.

## Final Conclusion: Detecting Unhappy Hotel Guests

Model 3, Ridge with alpha=1, is the best model among the five tested models because it achieved a test MAE of 0.897 and an R² of 0.488. Its clipped predictions achieved an MAE of 0.884, and 65.11% of predictions were within one point of the actual score.

I would use this model as an initial tool to help identify potentially unhappy hotel guests, but I would not rely on it as the only method for customer support decisions.

Overestimation is particularly concerning because the model may predict a high score for a genuinely unhappy guest. For example, one review with an actual score of 3.8 received a predicted score of 9.76. This could cause hotel management to overlook a serious complaint.

Underestimation can also create unnecessary concerns about guests who are actually satisfied. Therefore, the model should be combined with human review, especially for reviews with short text, unclear meaning, or unusual predictions.

Overall, Model 3 provides a useful starting point for hotel review analysis, but further improvements are needed before using it as a reliable customer satisfaction monitoring system.

