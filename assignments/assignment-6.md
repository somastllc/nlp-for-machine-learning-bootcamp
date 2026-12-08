# Assignment 6 – Sentiment Analysis

**Goal:** Understand sentiment analysis as a regression problem: predicting a review score from text with TF-IDF, Linear Regression and Ridge, comparing against a baseline, measuring error with MAE, RMSE and R², controlling overfitting with regularization, and analyzing negation and mistakes.

## Part A – Research

### Instructions
- **Do not use** the explanations or examples we provided earlier (e.g., classroom notes).
- You must conduct **deep research** using books, scholarly articles, and reliable sources.
- **You may use AI tools**, but **do not rely blindly**: do not submit answers you don’t fully understand or verify.
- The purpose is for you to **learn through research** — therefore, explain ideas clearly, restate key concepts in your own words, and reference the sources you used.
- Write in **English**, in a research-oriented style (with headings, paragraphs, and tables/figures where appropriate), and include **references** at the end.

1. Define **sentiment analysis**. Explain document-level, sentence-level and aspect-based sentiment analysis with one real-life example of each.

2. Explain the difference between **classification** and **regression**. When should a sentiment task predict a class, and when a number? Discuss **ordinal** targets such as star ratings, which can be treated either way.

3. Explain how **Linear Regression** predicts a number from TF-IDF features. Why does it **overfit** when there are more word features than training examples?

4. Explain **regularization**. How does **Ridge** (L2) change Linear Regression, and what does its `alpha` parameter control? Compare Ridge with **Lasso** (L1).

5. Define **MAE**, **RMSE** and **R²** with their formulas. When is RMSE more useful than MAE? What does a **negative R²** mean, and why should every regression model be compared with a simple **baseline**?

6. Research the main challenges of sentiment analysis: **negation**, mixed opinions, sarcasm and domain differences. Explain one method for handling negation and its limitation.

7. Find one **case study** (research paper or article) that predicts a review rating or score from text. Summarize the data, the features, the models compared and the results.

## Part B – Practical

Write two Python scripts. Use `data_processing_practice.py` to explore and clean the hotel reviews, then use `regression_practice.py` to load the cleaned data and build and evaluate the regression models. Both scripts should print a heading and the results for each step.

### Setup

- Install the course requirements.
- Use `dataset/hotel_reviews.csv` as the input to the processing script. Save the processed reviews to `dataset/clean_hotel_reviews_practice.csv` and load that file in the regression script.
- Use **your own split**: `test_size=0.2`, `random_state=7`. Your numbers will therefore differ from the class results.
- Use `TfidfVectorizer(ngram_range=(1, 2), min_df=2)` in every model unless a task says otherwise.
- Save the full printed output of both scripts in `output.txt`. Generate every result in your report from your own scripts.

```bash
python data_processing_practice.py > output.txt
python regression_practice.py >> output.txt
```

### Tasks

1. **Explore.** In the processing script, print the number of rows, missing values, the number of `No Negative` and `No Positive` placeholders, and a summary of `Reviewer_Score`. How many different score values are there, and what is the mean score?

2. **Clean and split.** In the processing script, remove the placeholders, join the positive and negative text into one review, normalize whitespace, remove empty reviews and duplicates, then save the cleaned CSV. Print the number of rows after each step. In the regression script, load the cleaned CSV and split it with the settings above. Print the size and mean score of the training and test sets. Explain why we do not use `stratify` here.

3. **Baselines.** Make two baselines: always predict the training **mean**, and always predict the training **median**. Print MAE and RMSE for both. Which baseline has the lower MAE, and why?

4. **Five pipelines:** train these five models on the same split and print the training MAE, test MAE, test RMSE and test R² for each:
   1. TF-IDF + `LinearRegression()`
   2. TF-IDF + `Ridge(alpha=0.1)`
   3. TF-IDF + `Ridge(alpha=1)`
   4. TF-IDF + `Ridge(alpha=10)`
   5. `TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")` + `Ridge(alpha=1)`

5. **Comparison table:** make a table with each model's training MAE, test MAE, RMSE and R². Which model overfits most? How does the gap between training and test MAE change as `alpha` grows? You chose the best `alpha` by looking at the test set: why is that a problem, and how would you choose it properly?

6. **Metrics by hand:** take the first five test reviews and model 3's predictions for them. Calculate the error of each, then MAE and RMSE for those five yourself, and print the calculation. Check that it matches `mean_absolute_error` and `root_mean_squared_error` on the same five reviews.

7. **Keep predictions on the scale:** print model 3's lowest and highest test prediction. Clip the predictions to 2.5–10 with `np.clip`, then print the MAE, RMSE and R² again, and the share of predictions within 1 point of the true score. Did clipping help, and why?

8. **Negation:** compare models 3 and 5. Write three negated reviews of your own (for example "the breakfast was not good") and print both models' predictions. Explain the difference using what `stop_words="english"` removes.

9. **What the model learned:** print the 10 words with the most negative weights and the 10 with the largest positive weights in model 3. Do they make sense? Pick one surprising word, print three training reviews that contain it, and explain why it got its weight.

10. **Error analysis:** using clipped model 3 predictions, print the average prediction for each true score band (round the true score). Then print the 5 biggest overestimates and the 5 biggest underestimates. For each group, explain one pattern you notice. Do the text and the score always agree?

11. **New reviews:** write **five** new hotel reviews of your own (at least two positive, two negative and one mixed). Print model 3's clipped prediction for each. Was any prediction surprising?

### Report

Add a **Practical** section to `answers.md` with:
- the comparison table from task 5 and your hand calculation from task 6,
- a short answer (2–4 sentences) for each question in tasks 1–11,
- one paragraph: **a hotel wants to find unhappy guests from their review text. Would you use model 3, and is an MAE of about 0.9 good enough?** Use your own outputs as evidence, and say whether overestimating or underestimating a score is worse for this use.

## Submission

Submit everything in `submissions/<github-username>/assignment-06/` when submissions open:

- `answers.md` – Part A research answers and the Part B practical report
- `data_processing_practice.py` – your data exploration and cleaning script
- `regression_practice.py` – your model training and evaluation script
- `output.txt` – the full printed output of both scripts