# Assignment Six – Sentiment Analysis and Regression

## 1. Define Sentiment Analysis. 

### Definition of Sentiment Analysis

Sentiment analysis is a Natural Language Processing (NLP) technique used to identify and understand people's opinions, emotions, attitudes, and feelings expressed in written text. It helps computers determine whether a piece of text communicates a positive, negative, or neutral opinion.

Sentiment analysis is widely used by businesses, organizations, and researchers to understand customer feedback, monitor public opinions, and improve products and services.

There are three common levels of sentiment analysis:

### A. Document-Level Sentiment Analysis

Document-level sentiment analysis determines the overall sentiment of an entire document, such as a product review, article, or customer comment. The system considers the complete text and assigns one sentiment label to represent the general opinion.

**Example:**

A customer writes a review about a smartphone:

"The phone has an excellent camera, a beautiful design, and a long-lasting battery. I really enjoy using it."

The system analyzes the complete review and classifies it as **Positive**.

### B. Sentence-Level Sentiment Analysis

Sentence-level sentiment analysis identifies the sentiment expressed in each individual sentence. Unlike document-level analysis, it can recognize different opinions within the same document.

**Example:**

Consider a customer review containing these sentences:

- "The hotel rooms were clean and comfortable." – Positive.
- "The restaurant food was expensive." – Negative.
- "The staff were friendly and helpful." – Positive.

The system analyzes each sentence separately and assigns its corresponding sentiment.

### C. Aspect-Based Sentiment Analysis (ABSA)

Aspect-based sentiment analysis identifies opinions about specific features or aspects of a product, service, or experience. It does not only determine whether the overall review is positive or negative; it also identifies exactly what the customer likes or dislikes.

**Example:**

A customer writes:

"The restaurant has delicious food, but the service is very slow and the prices are expensive."

The system identifies the following aspects:

| Aspect | Sentiment |
|---|---|
| Food | Positive |
| Service | Negative |
| Prices | Negative |

**Importance:** Aspect-based sentiment analysis helps businesses understand which specific areas need improvement instead of relying only on an overall customer rating.

---

## 2. Explain the Difference Between Classification and Regression. When Should a Sentiment Task Predict a Class, and When a Number? Discuss Ordinal Targets Such as Star Ratings, Which Can Be Treated Either Way.

Classification and regression are two major types of supervised machine learning. Both learn patterns from labeled training data, but they produce different types of predictions.

### Classification

Classification is a machine learning task that predicts a category or class based on input features. The output belongs to a predefined group rather than being an unrestricted numerical value.

For sentiment analysis, classification is appropriate when the objective is to identify categories of emotions or opinions.

**Example:** A system analyzes a customer message and predicts one of the following classes:

- Positive
- Negative
- Neutral

For example, the sentence "I love this product" would be classified as Positive.

### Regression

Regression is a supervised machine learning task that predicts a continuous numerical value based on input features. It identifies relationships between input variables and a numerical target.

In sentiment analysis, regression is useful when the objective is to estimate a numerical rating or sentiment score.

**Example:** A system analyzes a product review and predicts a rating of 4.5 out of 5.

### Differences Between Classification and Regression

| Classification | Regression |
|---|---|
| Predicts categories or classes. | Predicts numerical values. |
| Output is categorical. | Output is numerical. |
| Uses metrics such as accuracy, precision, recall and F1-score. | Uses metrics such as MAE, RMSE and R². |
| Example: Positive or Negative. | Example: 4.5 out of 5 stars. |
| Common models include Naive Bayes and Logistic Regression. | Common models include Linear Regression and Ridge Regression. |

### When Should Sentiment Analysis Predict a Class or a Number?

The choice depends on the purpose of the application.

- **Predict a class:** When a company wants to identify whether customer feedback is positive, negative, or neutral.
- **Predict a number:** When a business wants to estimate the rating a customer might give to a product or service.

### Understanding Ordinal Targets: Star Ratings

Star ratings are examples of ordinal targets because their values have a natural order.

For example:

- 1 star = Very poor
- 2 stars = Poor
- 3 stars = Average
- 4 stars = Good
- 5 stars = Excellent

Star ratings can be treated as either classification or regression.

**As classification:** The model predicts one of five separate categories (1, 2, 3, 4, or 5 stars). This is useful when the objective is to identify the exact rating category.

**As regression:** The model predicts a numerical value, such as 3.7 or 4.2. This approach recognizes the distance between ratings and allows the calculation of numerical prediction errors.

However, star ratings are ordinal rather than truly continuous. Therefore, regression assumes that the difference between consecutive ratings is approximately equal. Ordinal classification is another suitable approach because it preserves the ordering of the categories.

---

## 3. Explain How Linear Regression Predicts a Number from TF-IDF Features. Why Does It Overfit When There Are More Word Features Than Training Examples?

### Linear Regression and TF-IDF

Linear Regression is a supervised machine learning algorithm used to predict numerical values by learning relationships between input features and a target variable.

In Natural Language Processing, Linear Regression can use TF-IDF (Term Frequency–Inverse Document Frequency) to transform written reviews into numerical feature vectors.

TF-IDF measures how important a word is in a document compared with its frequency across a collection of documents.

The process works as follows:

1. **Collect text:** Gather customer reviews and their corresponding numerical ratings.
2. **Preprocess the text:** Remove unnecessary symbols, normalize words, and tokenize the sentences.
3. **Apply TF-IDF:** Convert the reviews into numerical vectors representing the importance of words.
4. **Train Linear Regression:** The model learns a weight for each word feature based on the relationship between the TF-IDF values and the known ratings.
5. **Make predictions:** The trained model uses the learned weights to estimate ratings for new reviews.

For example, consider these words:

- Excellent
- Beautiful
- Terrible
- Disappointing

Positive words may receive positive coefficients, while negative words may receive negative coefficients. These relationships are learned from the training data, not manually assigned.

The Linear Regression prediction can be represented by:

\[
\hat{y}=b_0+b_1x_1+b_2x_2+\cdots+b_nx_n
\]

Where:

- \(\hat{y}\) = Predicted rating.
- \(b_0\) = Intercept.
- \(b_1,b_2,\ldots,b_n\) = Learned feature weights.
- \(x_1,x_2,\ldots,x_n\) = TF-IDF values of words.

### Why Does Linear Regression Overfit?

Overfitting occurs when a machine learning model learns the training data too closely, including unnecessary details and noise. As a result, it performs well on training examples but poorly on new, unseen data.

In text-based machine learning, TF-IDF can produce thousands of word features because every unique word or phrase may become a separate feature.

For example:

- Training examples: 100 reviews.
- TF-IDF features: 5,000 words.

In this situation, the model has more features than training examples.

This creates several problems:

1. **Too many parameters:** The model must estimate many coefficients using limited training information.
2. **Memorization:** It may learn specific words and patterns that appear only in the training reviews.
3. **Poor generalization:** It may fail to predict ratings accurately for new reviews.
4. **Unstable coefficients:** Small changes in the training data can produce large changes in the learned weights.

One solution is regularization, which reduces the complexity of the model and helps prevent overfitting.

---

## 4. Explain Regularization. How Does Ridge (L2) Change Linear Regression, and What Does Its Alpha Parameter Control? Compare Ridge with Lasso (L1).

### Definition of Regularization

Regularization is a technique used in machine learning to reduce overfitting by controlling the complexity of a model. It works by adding a penalty to the model's objective function when its coefficients become too large.

In text-based machine learning, regularization is particularly important because TF-IDF can generate thousands of features, making it difficult for a model to learn reliable relationships from limited training data.

### Ridge Regression (L2 Regularization)

Ridge Regression is a modified version of Linear Regression that adds a penalty based on the squared values of the model coefficients.

Its objective function is:

\[
\text{Loss}=
\sum_{i=1}^{n}(y_i-\hat y_i)^2+
\alpha\sum_{j=1}^{p}\beta_j^2
\]

Where:

- \(y_i\) = Actual value.
- \(\hat y_i\) = Predicted value.
- \(\beta_j\) = Model coefficient.
- \(\alpha\) = Regularization strength.
- \(p\) = Number of features.

Ridge Regression reduces the size of coefficients to prevent the model from depending too heavily on individual words.

**What does alpha control?**

The `alpha` parameter controls the strength of regularization.

- Small alpha: Applies a weaker penalty, allowing coefficients to remain relatively large.
- Large alpha: Applies a stronger penalty, reducing coefficient values more significantly.
- Alpha equal to zero: Removes the regularization penalty and produces ordinary Linear Regression.

A very large alpha can cause underfitting because the model may become too simple to capture important patterns.

### Lasso Regression (L1 Regularization)

Lasso Regression is another regularization technique that adds a penalty based on the absolute values of the model coefficients.

Its objective function is:

\[
\text{Loss}=
\sum_{i=1}^{n}(y_i-\hat y_i)^2+
\alpha\sum_{j=1}^{p}|\beta_j|
\]

Lasso can reduce some coefficients exactly to zero. This means it can automatically remove less useful features and perform feature selection.

### Comparison Between Ridge and Lasso

| Ridge (L2) | Lasso (L1) |
|---|---|
| Uses squared coefficients. | Uses absolute coefficients. |
| Reduces coefficient sizes. | Can reduce coefficients to zero. |
| Usually keeps all features. | Can eliminate unnecessary features. |
| Useful when many features contribute to the prediction. | Useful when only a smaller number of features are expected to be important. |
| Helps control overfitting. | Helps control overfitting and select features. |

**Example:** Suppose a sentiment analysis model uses 5,000 TF-IDF features.

- Ridge reduces the weights of less useful words while generally keeping them in the model.
- Lasso can completely remove some words by assigning their coefficients a value of zero.

Both methods help improve the model's ability to generalize to unseen reviews.

---

## 5. Define MAE, RMSE and R² with Their Formulas. When Is RMSE More Useful Than MAE? What Does a Negative R² Mean, and Why Should Every Regression Model Be Compared with a Simple Baseline?

Regression models require evaluation metrics to measure how accurately they predict numerical values.

Three important regression evaluation metrics are MAE, RMSE, and R².

### A. Mean Absolute Error (MAE)

Mean Absolute Error measures the average absolute difference between actual values and predicted values.

It shows how far the model's predictions are from the actual values, without considering whether the prediction is higher or lower.

Formula:

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
\]

Where:

- \(n\) = Number of observations.
- \(y_i\) = Actual value.
- \(\hat y_i\) = Predicted value.

**Example:** If a model predicts a customer rating of 4 stars when the actual rating is 5 stars, the absolute error is 1.

A lower MAE indicates better prediction performance.

### B. Root Mean Squared Error (RMSE)

Root Mean Squared Error measures the square root of the average squared differences between actual and predicted values.

Formula:

\[
RMSE=\sqrt{\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat y_i)^2}
\]

RMSE gives larger errors more importance because the errors are squared before being averaged.

**Example:** Suppose a model makes prediction errors of 1, 1, and 3.

\[
MAE=\frac{1+1+3}{3}=1.67
\]

\[
RMSE=\sqrt{\frac{1+1+9}{3}}
\]

\[
RMSE\approx1.91
\]

The RMSE is higher because it penalizes the larger error more strongly.

### C. Coefficient of Determination (R²)

R² measures how much of the variation in the target variable is explained by the regression model.

Formula:

\[
R^2=1-
\frac{\sum_{i=1}^{n}(y_i-\hat y_i)^2}
{\sum_{i=1}^{n}(y_i-\bar y)^2}
\]

Where:

- \(y_i\) = Actual value.
- \(\hat y_i\) = Predicted value.
- \(\bar y\) = Mean of actual values.

Interpretation:

| R² value | Meaning |
|---|---|
| 1.0 | Perfect predictions. |
| 0.8 | The model explains 80% of the variation. |
| 0.5 | The model explains 50% of the variation. |
| 0.0 | The model performs like predicting the mean of the target values. |
| Negative | The model performs worse than predicting the mean on the evaluated dataset. |

### When Is RMSE More Useful Than MAE?

RMSE is more useful when large prediction errors are particularly costly and should receive greater attention.

For example, in a customer rating prediction system, predicting 1 star when the actual rating is 5 stars is a much larger mistake than predicting 4 stars instead of 5 stars.

RMSE penalizes the first mistake more strongly because it squares the errors.

MAE is more useful when we want an easy-to-understand average prediction error that is less affected by extreme mistakes.

### What Does Negative R² Mean?

A negative R² means that the regression model performs worse than a simple model that always predicts the average target value on the same test dataset.

For example, if the average actual customer rating is 3.5 stars, a model that always predicts 3.5 may perform better than a poorly trained regression model.

A negative R² can indicate poor model performance, overfitting, inappropriate features, or a mismatch between the training and testing data.

### Why Should Every Regression Model Be Compared with a Simple Baseline?

A baseline is a simple prediction method used as a reference point for evaluating more advanced models.

For example, a mean baseline predicts the average rating from the training data for every test review.

Comparing a model with a baseline is important because:

1. It shows whether the machine learning model provides a real improvement.
2. It prevents researchers from accepting a model that performs worse than a simple prediction method.
3. It helps identify whether the selected features contain useful information.
4. It provides a clear reference for comparing different algorithms.

Therefore, a regression model should not be considered successful simply because it produces predictions. It should demonstrate better performance than an appropriate baseline on unseen data.

---

## 6. Research the Main Challenges of Sentiment Analysis: 

Sentiment analysis faces several challenges because human language is complex. People express opinions using different words, sentence structures, cultural expressions, and contexts. A machine learning model may misunderstand the intended meaning if it only focuses on individual words.

### A. Negation

Negation occurs when a word or expression changes or reverses the meaning of another word or statement.

For example:

- "The movie is good." – Positive.
- "The movie is not good." – Negative.

A basic sentiment analysis system may identify the word "good" as positive and incorrectly classify the second sentence.

The system must understand how negation words such as *not, never, neither,* and *no* affect the sentiment of nearby words.

### B. Mixed Opinions

Mixed opinions occur when a person expresses both positive and negative feelings in the same sentence or document.

For example:

"The phone has an excellent camera, but its battery life is disappointing."

The review contains:

- Camera: Positive.
- Battery: Negative.

A document-level model may classify the entire review as neutral or may select only the stronger sentiment. However, aspect-based sentiment analysis can identify both opinions separately.

### C. Sarcasm

Sarcasm occurs when someone uses words to communicate a meaning that is different from, or opposite to, their literal meaning.

For example:

"Wonderful! My computer crashed again just before my presentation."

The word "Wonderful" normally expresses a positive opinion, but the complete sentence communicates frustration and dissatisfaction.

Sarcasm is difficult for NLP systems because they often need additional context, background knowledge, and an understanding of the speaker's intention.

### D. Domain Differences

Domain differences occur when the meaning or sentiment of words changes depending on the subject area in which they are used.

For example, consider the word "unpredictable":

- In a movie review, "The movie had an unpredictable ending" may express a positive opinion.
- In a car review, "The car has unpredictable steering" may express a negative opinion.

A model trained on movie reviews may not perform well when analyzing car reviews because the language and meaning of words differ between domains.

### Method for Handling Negation: Negation Tagging

One method for handling negation is called negation tagging.

This method identifies a negation word and marks the words within its scope so that the model can understand that their sentiment has been modified.

**Example:**

Original sentence:

"The service is not good."

After negation tagging:

"The service is NOT_good."

The feature `NOT_good` becomes different from the positive feature `good`. The model can then learn that the expression communicates a negative opinion.

Another example:

"I do not recommend this restaurant."

The system can mark the relevant phrase as negated rather than treating the word "recommend" as automatically positive.

### Limitations of Negation Tagging

Although negation tagging is useful, it has some limitations:

1. **Scope detection:** It may not correctly identify how far the negation affects the sentence.
2. **Complex sentences:** It may fail when negation is separated from the sentiment word.
3. **Double negation:** Expressions containing multiple negative words can be difficult to interpret.
4. **Context:** It may misunderstand expressions such as "not bad," which usually communicate a mildly positive opinion.

For these reasons, more advanced NLP approaches use syntactic analysis and contextual language models to understand negation more accurately.

Research by Wiegand and colleagues (2010) discusses the importance of identifying negation words, determining their scope, and understanding their effects on sentiment.

Overall, handling these challenges is important for building reliable sentiment analysis systems that understand the intended meaning of human language rather than simply counting positive and negative words.

---

## 7. Case Study (Research Paper or Article) That Predicts a Review Rating or Score from Text. Summarize the Data, the Features, the Models Compared and the Results.

### Case Study: Capturing the Stars: Predicting Ratings for Service and Product Reviews

**Authors:** Narendra Gupta, Giuseppe Di Fabbrizio, and Patrick Haffner.

**Publication:** Proceedings of the NAACL HLT 2010 Workshop on Semantic Search.

### Research Objective

The researchers developed a machine learning system that predicts numerical ratings for different aspects of restaurant reviews by analyzing the written opinions of customers.

The study aimed to understand whether computers could automatically identify customer opinions about specific restaurant features, including food, service, atmosphere, value, and overall experience.

### A. Dataset

The researchers collected restaurant reviews from the We8there.com website.

The dataset contained:

- 6,823 customer reviews.
- 3,866 restaurants.
- 4,660 reviewers.
- 58,031 sentences.
- Approximately 8.51 sentences per review.

Each review included ratings on a scale of 1 to 5 stars for five different aspects:

1. Food.
2. Service.
3. Atmosphere.
4. Value.
5. Overall experience.

The researchers divided the data into 90% for training and 10% for testing and also evaluated performance using 10-fold cross-validation.

### B. Features Used

The researchers extracted different linguistic features from the review text to help the models understand customer opinions.

They compared the following features:

| Feature | Description |
|---|---|
| Unigrams | Individual words appearing in reviews. |
| Bigrams | Two consecutive words that provide limited context. |
| Word chunks | Meaningful groups of words, such as noun and verb phrases. |
| POS chunks | Word groups identified using parts-of-speech information. |

For example, the review sentence:

"Poor service made the lunch unpleasant."

Could provide features such as:

- Unigrams: poor, service, lunch, unpleasant.
- Bigrams: poor service, service made, lunch unpleasant.
- Word chunks: poor service, lunch unpleasant.

These features helped the researchers identify opinions about different restaurant aspects.

### C. Models Compared

The researchers compared three machine learning approaches:

**1. Neural Network Regression (Backpropagation)**

This model predicted numerical ratings by learning relationships between extracted text features and customer ratings.

**2. PRank (Ordinal Regression)**

PRank was used to predict ordered rating categories. It considered the fact that ratings from 1 to 5 have a natural ranking.

**3. Maximum Entropy (MaxEnt) Classification**

This model treated each possible rating as a separate class and predicted the probability of each rating.

The researchers compared the models using ranking loss, which measures the average absolute difference between actual and predicted ratings.

### D. Results

The following table presents the average ranking loss reported in the research.

*Lower ranking loss indicates better performance.*

| Model | Average ranking loss |
|---|---:|
| Baseline | 1.053 |
| Neural Network Regression | 0.694 |
| PRank | 0.833 |
| MaxEnt Classification | **0.637** |

The results showed that Maximum Entropy Classification achieved the lowest average ranking loss of 0.637, outperforming both neural network regression and PRank.

The baseline achieved a ranking loss of 1.053.

The researchers also found that unigram features performed better than more complex word and POS chunk features in their experiments. Additionally, using overall ratings as an input feature improved aspect-rating predictions, although they excluded this feature from their final text-only experiments.

### E. Conclusion of the Case Study

This research demonstrates that machine learning can predict customer ratings by analyzing written reviews. It also shows that classification can perform better than regression for certain ordinal rating prediction tasks.

An important finding is that simple text features, such as individual words, can provide useful information for predicting customer opinions.

However, the study also identified a limitation: some reviews did not contain enough textual information to support ratings for every restaurant aspect. Therefore, predicting ratings for aspects that customers did not discuss remained difficult.

The research is useful for businesses because automated rating prediction can help them understand customer satisfaction and identify areas that require improvement.

**Research paper:** Gupta, N., Di Fabbrizio, G., & Haffner, P. (2010). *Capturing the Stars: Predicting Ratings for Service and Product Reviews.*

Read the original paper: https://aclanthology.org/W10-2905/

---

## References

1. Gupta, N., Di Fabbrizio, G., & Haffner, P. (2010). *Capturing the Stars: Predicting Ratings for Service and Product Reviews.* NAACL HLT Workshop on Semantic Search. https://aclanthology.org/W10-2905/

2. Wiegand, M., Balahur, A., Roth, B., Klakow, D., & Montoyo, A. (2010). *A Survey on the Role of Negation in Sentiment Analysis.*

3. *Evolving Techniques in Sentiment Analysis: A Comprehensive Review.* (2025).

4. *Challenges and Future in Deep Learning for Sentiment Analysis: A Comprehensive Review and a Proposed Novel Hybrid Approach.* (2023).

5. *Combining Review Text Content and Reviewer-Item Rating Matrix to Predict Review Rating.* (2016).

6. *Leveraging Sentiment Analysis at the Aspects Level to Predict Ratings of Reviews.* (2018).

---

## Overall Conclusion

Sentiment analysis is not limited to identifying positive and negative opinions. It can also predict numerical ratings using regression, classify reviews into ordered rating categories, and identify opinions about individual product features. Regularization and proper evaluation metrics help make these prediction models more reliable.