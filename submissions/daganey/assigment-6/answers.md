# Assignment 6 – Sentiment Analysis

**Project:** Hotel Review Score Prediction

**Goal:** Understand sentiment analysis as a regression problem by predicting numerical review scores from text using TF-IDF, Linear Regression, and Ridge Regression.

# Part A – Research

## 1. Define Sentiment Analysis

Sentiment analysis is a Natural Language Processing (NLP) technique used to identify and understand opinions, emotions, and attitudes expressed in written text. It helps computers determine whether a piece of text communicates a positive, negative, or neutral opinion. It can also measure the strength of an opinion using a numerical score.

There are three main levels of sentiment analysis:

### Document-Level Sentiment Analysis

Document-level sentiment analysis examines an entire document or review and determines its overall sentiment.

**Example:** A customer writes a hotel review describing their stay as comfortable, enjoyable, and worth the money. The system analyzes the complete review and identifies its overall sentiment as positive.

### Sentence-Level Sentiment Analysis

Sentence-level sentiment analysis examines individual sentences to identify the sentiment expressed in each sentence. Different sentences in the same document may express different opinions.

**Example:** In a hotel review, the sentence "The room was clean and comfortable" expresses positive sentiment, while "The restaurant service was very slow" expresses negative sentiment.

### Aspect-Based Sentiment Analysis

Aspect-based sentiment analysis identifies opinions about specific features of a product, service, or experience. Instead of assigning one overall sentiment to the entire review, it identifies the sentiment associated with individual aspects.

**Example:** A hotel guest may express positive sentiment about the hotel's location and room cleanliness but negative sentiment about the food and customer service.

In conclusion, document-level analysis focuses on the entire review, sentence-level analysis examines individual sentences, and aspect-based analysis identifies opinions about particular features.

## 2. Classification vs Regression

Classification and regression are two important types of supervised machine learning.

**Classification** predicts a category or class from input data. The output belongs to a predefined group.

For example, a sentiment classification model can categorize a hotel review as positive, negative, or neutral.

**Regression** predicts a numerical value. Instead of choosing a category, the model estimates a number based on patterns learned from training data.

For example, a hotel review regression model may predict a score of 8.4 out of 10.

### When Should We Use Each Method?

Classification is appropriate when the goal is to identify a sentiment category, such as positive or negative.

Regression is appropriate when the goal is to estimate the strength of an opinion using a numerical value, such as predicting a customer's review score.

### Ordinal Targets: Star Ratings

Star ratings are ordinal values because they have a natural order. For example, five stars represent a higher rating than four stars.

They can be treated as classification targets when the goal is to predict an exact rating category. They can also be treated as regression targets when the goal is to predict a numerical score.

However, regression assumes that numerical differences are meaningful and approximately equally spaced. Classification does not automatically make this assumption. Ordinal classification is another option because it considers the natural order of the rating categories.

For this project, regression is appropriate because the goal is to predict a numerical hotel review score between 2.5 and 10.

## 3. Linear Regression and TF-IDF

Linear Regression is a supervised machine learning algorithm that predicts a numerical target using a linear combination of input features.

TF-IDF (Term Frequency-Inverse Document Frequency) converts review text into numerical features that a machine learning model can understand.

TF-IDF gives greater importance to words that are relatively informative in a document while reducing the importance of words that appear frequently across many documents.

After converting reviews into TF-IDF vectors, Linear Regression learns a coefficient for each feature. These coefficients represent how the corresponding words contribute to the predicted score.

The prediction can be represented mathematically as:

ŷ = b + w₁x₁ + w₂x₂ + ... + wₙxₙ

Where:

- ŷ = predicted review score.
- b = intercept.
- w = learned coefficient.
- x = TF-IDF feature value.
- n = number of features.

For example, words such as "excellent", "comfortable", and "friendly" may receive positive coefficients, while words such as "dirty", "noisy", and "terrible" may receive negative coefficients.

### Why Can Linear Regression Overfit?

Overfitting happens when a model learns the training data too closely, including noise and unimportant patterns, instead of learning general relationships.

Text datasets often contain thousands of different words and phrases. Therefore, the number of TF-IDF features can become greater than the number of training examples.

When there are more features than training examples, ordinary Linear Regression may have many possible coefficient solutions that fit the training data. This makes the model unstable and increases the risk of learning patterns that do not generalize to new reviews.

As a result, the model may perform very well on training data but poorly on unseen test data.

## 4. Regularization: Ridge and Lasso

Regularization is a machine learning technique used to reduce overfitting by adding a penalty to a model's loss function. It discourages unnecessarily large coefficients and helps the model generalize better to unseen data.

### Ridge Regression (L2)

Ridge Regression is a regularized version of Linear Regression. It adds the squared values of the model coefficients to the original loss function.

Its objective function is:

Loss = RSS + αΣwᵢ²

Where:

- RSS = residual sum of squares.
- α = regularization strength.
- wᵢ = model coefficients.

Ridge reduces the size of coefficients but generally does not make them exactly zero.

The alpha parameter controls the strength of regularization:

- Small alpha: weaker regularization and greater flexibility.
- Large alpha: stronger regularization and smaller coefficients.
- Alpha equal to zero: equivalent to ordinary Linear Regression.

If alpha becomes excessively large, the model may underfit because important patterns are also weakened.

### Lasso Regression (L1)

Lasso uses the absolute values of coefficients as its penalty instead of their squared values.

Its objective function is:

Loss = RSS + αΣ|wᵢ|

Lasso can reduce some coefficients exactly to zero, effectively removing less useful features from the model.

### Comparison Between Ridge and Lasso

| Feature | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | Squared coefficients | Absolute coefficients |
| Shrinks coefficients | Yes | Yes |
| Makes coefficients zero | Usually no | Yes |
| Feature selection | Limited | Automatic |
| Main purpose | Reduce overfitting | Reduce overfitting and select features |

Ridge is useful when many text features contribute information. Lasso is useful when we want a smaller model containing fewer selected features.

## 5. Regression Evaluation Metrics

Regression metrics measure how accurately a model predicts numerical values.

### Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual values and predicted values.

Formula:

MAE = (1/n) Σ |yᵢ - ŷᵢ|

Where:

- n = number of observations.
- yᵢ = actual score.
- ŷᵢ = predicted score.

A lower MAE indicates better predictions.

For example, an MAE of 0.9 means that predictions are wrong by approximately 0.9 score points on average.

### Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction errors.

Formula:

RMSE = √[(1/n) Σ(yᵢ - ŷᵢ)²]

RMSE gives greater importance to large prediction errors because errors are squared before averaging.

It is more useful than MAE when large mistakes are especially undesirable.

### R² (Coefficient of Determination)

R² measures how much of the variation in the actual target values is explained by the regression model.

Formula:

R² = 1 - [Σ(yᵢ - ŷᵢ)² / Σ(yᵢ - ȳ)²]

Where:

- yᵢ = actual value.
- ŷᵢ = predicted value.
- ȳ = mean of actual values.

Interpretation:

- R² = 1: perfect predictions.
- R² = 0: no improvement over predicting the actual target mean.
- R² below 0: the model performs worse than the mean-prediction baseline on the evaluated data.

### Why Compare Models With a Baseline?

A baseline is a simple model that provides a reference point for evaluating more advanced models.

For regression, we can predict the training mean or median for every test example.

Comparing against these baselines helps determine whether a machine learning model has learned useful information from review text or simply produces predictions that are no better than a basic estimate.

## 6. Main Challenges of Sentiment Analysis

Sentiment analysis has several challenges because human language can express opinions in complex and indirect ways.

### Negation

Negation changes the meaning or sentiment of a statement. Words such as "not", "never", and "no" can reverse the meaning of positive or negative expressions.

**Example:** "The breakfast was good" expresses positive sentiment, while "The breakfast was not good" expresses negative sentiment.

One method of handling negation is to identify a negation word and attach a special prefix such as NOT_ to the words within its scope.

For example:

- Original: "The room was not comfortable."
- Modified: "The room was NOT_comfortable."

This helps a model distinguish positive and negative expressions.

However, this method has limitations. It may not correctly identify the full scope of negation, and it can struggle with complicated sentences, double negatives, and expressions where meaning depends on context.

### Mixed Opinions

A review may contain both positive and negative opinions.

**Example:** "The hotel had excellent rooms, but the food was disappointing."

A model may struggle to determine the overall sentiment because different parts of the review communicate different opinions.

### Sarcasm

Sarcasm occurs when someone uses words that appear positive but intends to communicate a negative meaning.

**Example:** "Wonderful service! I waited two hours for my room."

A simple sentiment model may interpret "wonderful" as positive without understanding the sarcastic meaning.

### Domain Differences

Words can have different meanings depending on the subject or industry.

For example, the word "unpredictable" may be positive when describing an entertaining movie but negative when describing hotel service.

A model trained on one type of review may not perform equally well on another domain because vocabulary and expressions differ.

In conclusion, sentiment analysis requires more than identifying positive and negative words. It must also consider context, sentence structure, negation, and the subject being discussed.

## 7. Case Study: Predicting Hotel Review Ratings From Text

A relevant research study is:

**Hotel Rating Prediction from Online Guest Feedback Using Reliability Modeling and Neural Text Analysis (2026)** by Milena Nikolić, Miloš Stojanović, and Marina Marjanović.

The study investigates how machine learning models can predict numerical hotel review ratings using written guest feedback.

### Dataset

The researchers used 26,675 Booking.com reviews covering 819 hotels. After minimal cleaning, 26,384 reviews remained for the main prediction task.

The target variable was the individual hotel review rating on a scale from 1 to 10.

### Features

The researchers combined review titles, review text, and tags to create textual input.

For their traditional machine learning approach, they used TF-IDF features containing both individual words (unigrams) and two-word combinations (bigrams).

They also investigated additional reliability and metadata features, including review length, repeated text, and reviewer-related information.

### Models Compared

The study compared three main groups of models:

1. **Traditional machine learning:** TF-IDF with Ridge Regression.
2. **Recurrent neural networks:** LSTM, BiLSTM, and BiLSTM with Attention.
3. **Transformer models:** DistilBERT, BERT, RoBERTa, MobileBERT, and TinyBERT.

### Results

The strongest classical model was TF-IDF Ridge with additional reliability and metadata features.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| TF-IDF Ridge with reliability features | 0.5913 | 0.8778 | 0.7182 |
| BiLSTM | 0.5376 | 0.8728 | 0.7213 |
| BiLSTM + Attention | 0.5353 | 0.8845 | 0.7138 |
| DistilBERT | 0.4370 | 0.6979 | 0.8217 |

DistilBERT achieved the strongest overall performance among the reported models, with an MAE of 0.4370 and an R² of 0.8217.

The results demonstrate that written hotel reviews contain useful information for predicting numerical ratings. They also show that more advanced language models can improve prediction accuracy compared with traditional text regression methods.

### Conclusion

This case study demonstrates that hotel review rating prediction can be treated as a regression problem. TF-IDF combined with Ridge Regression provides a useful traditional baseline, while transformer models can capture more complex language patterns. It also highlights the importance of proper data cleaning, preventing data leakage, and evaluating models on unseen reviews.