# Assignment 6: Sentiment Analysis

## Goal

This assignment treats **sentiment analysis as a regression problem**. Instead of predicting a sentiment class, the models predict a numerical hotel review score from **2.5 to 10** based on the review text.

The assignment uses hotel reviews from Booking.com and applies **TF-IDF** with Linear Regression and Ridge Regression.

The practical work focuses on:

- Cleaning and preparing hotel reviews
- Comparing classification and regression
- Building simple regression baselines
- Training five TF-IDF regression pipelines
- Investigating overfitting
- Comparing Ridge regularization strengths
- Evaluating models with MAE, RMSE, and R²
- Checking predictions against the valid score range
- Studying the effect of stopword removal on negation
- Inspecting model weights
- Performing error analysis
- Predicting scores for new reviews

## Part A: Research

The research section covers the following topics:

1. **Sentiment Analysis**
   - Document-level sentiment analysis
   - Sentence-level sentiment analysis
   - Aspect-based sentiment analysis

2. **Classification vs Regression**
   - When sentiment should be represented as a class
   - When sentiment should be represented as a numerical value
   - How ordinal targets such as star ratings can be treated

3. **Linear Regression with TF-IDF**
   - How TF-IDF features are used to predict a numerical score
   - Why high-dimensional text features can cause overfitting

4. **Regularization**
   - What regularization does
   - Ridge regression and L2 regularization
   - The role of the `alpha` parameter
   - Ridge compared with Lasso and L1 regularization

5. **Regression Metrics**
   - Mean Absolute Error (MAE)
   - Root Mean Squared Error (RMSE)
   - R²
   - Negative R²
   - The importance of comparing models with a baseline

6. **Challenges in Sentiment Analysis**
   - Negation
   - Mixed opinions
   - Sarcasm
   - Domain differences
   - A method for handling negation and its limitation

7. **Case Study**
   - A research paper or article that predicts review ratings or scores from text
   - Dataset
   - Features
   - Models
   - Results

The research answers are written in a research-oriented style and include references at the end.

## Part B: Practical

### Dataset Preparation

The original dataset is:

```text
dataset/hotel_reviews.csv
```

The data processing script creates:

```text
dataset/clean_hotel_reviews_practice.csv
```

The cleaned dataset contains:

- `text`: combined positive and negative review text
- `score`: numerical review score

### Train/Test Split

The practical uses:

```python
test_size=0.2
random_state=7
```

The same split is used for all regression models.

Stratification is not used because the target is a continuous numerical score rather than a class label.

## Practical Tasks

### 1. Explore

The processing script reports:

- Number of rows
- Missing values
- Number of `No Negative` placeholders
- Number of `No Positive` placeholders
- Summary statistics for `Reviewer_Score`
- Number of different score values
- Mean score

### 2. Clean and Split

The data processing script:

- Removes `No Positive` and `No Negative` placeholders
- Combines positive and negative review text
- Normalizes whitespace
- Removes empty reviews
- Removes duplicate reviews
- Saves the cleaned dataset

The regression script then loads the cleaned data and reports:

- Training set size
- Test set size
- Training mean score
- Test mean score

### 3. Baselines

Two simple baselines are evaluated:

1. Always predict the training mean
2. Always predict the training median

Both are evaluated using:

- MAE
- RMSE

The results are used to determine which baseline performs better.

### 4. Five Regression Pipelines

Five models are trained on the same train/test split:

1. **TF-IDF + Linear Regression**

2. **TF-IDF + Ridge**
   ```python
   Ridge(alpha=0.1)
   ```

3. **TF-IDF + Ridge**
   ```python
   Ridge(alpha=1)
   ```

4. **TF-IDF + Ridge**
   ```python
   Ridge(alpha=10)
   ```

5. **TF-IDF + English Stopwords + Ridge**
   ```python
   TfidfVectorizer(
       ngram_range=(1, 2),
       min_df=2,
       stop_words="english"
   )
   ```
   with:
   ```python
   Ridge(alpha=1)
   ```

The standard TF-IDF configuration is:

```python
TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2
)
```

### 5. Model Comparison

Each model reports:

- Training MAE
- Test MAE
- Test RMSE
- Test R²

The comparison examines:

- Which model overfits the most
- How the training/test MAE gap changes as `alpha` increases
- The effect of stronger Ridge regularization
- Why selecting `alpha` directly from the test set is problematic
- How cross-validation should be used to choose `alpha properly`

### 6. Metrics by Hand

The first five test reviews and their predictions from **Model 3** are used to manually calculate:

- Individual prediction errors
- MAE
- RMSE

The manually calculated values are then compared with:

```python
mean_absolute_error()
```

and:

```python
root_mean_squared_error()
```

to verify that the calculations match.

### 7. Keep Predictions on the Score Scale

Model 3's predictions are examined before clipping.

Predictions are then restricted to the valid score range:

```python
np.clip(predictions, 2.5, 10)
```

The following are compared before and after clipping:

- MAE
- RMSE
- R²
- Percentage of predictions within 1 point of the true score

The effect of clipping is explained using the practical results.

### 8. Negation

Models 3 and 5 are compared to investigate the effect of English stopword removal.

Three original negated reviews are tested, such as:

```text
The breakfast was not good.
```

The predictions from both models are compared.

The analysis explains how removing words such as `not`, `no`, and `nothing` can affect the interpretation of negative statements.

### 9. What the Model Learned

Model 3 is inspected to identify:

- 10 words or phrases with the most negative weights
- 10 words or phrases with the largest positive weights

One surprising word or phrase is selected.

Three training reviews containing that feature are printed and examined to explain why the model may have assigned that weight.

### 10. Error Analysis

Using the clipped predictions from Model 3, the analysis includes:

- Average prediction for each rounded true-score band
- Five biggest overestimates
- Five biggest underestimates

The errors are examined for patterns such as:

- Mixed opinions
- Negation
- Mismatch between review text and numerical score
- Reviews that contain both positive and negative language

### 11. New Reviews

Five original hotel reviews are created:

- At least two positive
- At least two negative
- One mixed

Model 3 is used to predict their scores.

The predictions are clipped to the valid range of **2.5–10**, and any surprising prediction is discussed.

## Report

The `answers.md` file contains:

### Part A

- Research answers for Questions 1–7
- Research-oriented explanations
- Case study
- References

### Part B

- Model comparison table from Task 5
- Manual metric calculation from Task 6
- Short answers for Tasks 1–11
- Analysis based on the actual script output
- Explanation of the model results

It also answers the following practical question:

> A hotel wants to find unhappy guests from their review text. Would you use Model 3, and is an MAE of about 0.9 good enough?

The discussion uses the actual experimental results to explain:

- Whether Model 3 is appropriate
- Whether an MAE around 0.9 is sufficient
- Whether overestimating or underestimating a score is more harmful for identifying unhappy guests

## Output

The complete output of both scripts is saved to:

```text
output.txt
```

The output is generated using:

```bash
python data_processing_practice.py > output.txt
python regression_practice.py >> output.txt
```

The first command creates the cleaned dataset and writes the processing results to `output.txt`.

The second command appends the regression results to the same file.

## Project Structure

```text
assignment-06/
├── answers.md
├── data_processing_practice.py
├── regression_practice.py
└── output.txt
```

The cleaned dataset is generated separately at:

```text
dataset/clean_hotel_reviews_practice.csv
```

## Submission

Submit the following files under:

```text
submissions/<github-username>/assignment-06/
```

Required files:

```text
assignment-06/
├── answers.md
├── data_processing_practice.py
├── regression_practice.py
└── output.txt
```

### File Descriptions

| File | Description |
|---|---|
| `answers.md` | Part A research answers and Part B practical report |
| `data_processing_practice.py` | Hotel review exploration and cleaning |
| `regression_practice.py` | Regression models, evaluation, analysis, and predictions |
| `output.txt` | Full printed output from both scripts |

## Running the Assignment

Run the data processing script first:

```bash
python data_processing_practice.py > output.txt
```

Then run the regression script:

```bash
python regression_practice.py >> output.txt
```

The second script depends on the cleaned dataset generated by the first script.