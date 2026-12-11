# Bonus 07 - Building an NLP Portfolio

## Goal

Turn your course projects and final project into a portfolio that shows another person, such as an employer or a researcher, that you can go from raw text to a useful, honestly evaluated model.

## 1. What a portfolio project proves

A good NLP project shows five skills:

| Skill | Shown by |
|---|---|
| Understanding the data | exploring it: size, missing text, duplicates, class balance or score range |
| Cleaning text | a cleaning step with a reason for every rule |
| Turning text into numbers | TF-IDF, Word2Vec or a pretrained model, fitted on training data only |
| Evaluating honestly | a baseline, a held-out test set and a metric that fits the problem |
| Explaining results | example predictions, the model's mistakes and its limitations |

## 2. Project ideas

| Idea | Task type |
|---|---|
| SMS or email spam filter with a model comparison | classification |
| Product or hotel review score prediction | regression |
| News article topic classifier | classification |
| Somali text classification baseline | classification |
| News or review classifier with a fine-tuned transformer compared to TF-IDF | classification ([Bonus 05](05-modern-nlp-pretrained-models-and-llms.md)) |

## 3. The README

The README is the first thing people read. It should answer:

1. **Problem:** what question does the project answer, and for whom?
2. **Data:** source link, size, license and how it was prepared.
3. **How to run it:** install and run commands that work on a fresh computer.
4. **Methods:** which approaches were compared, and how.
5. **Results:** a comparison table, the chosen model and why.
6. **Examples:** a few predictions on new text.
7. **Limitations:** where the model fails and what data it has not seen.

**Example:** a results table in a README

| Model | Test MAE | Notes |
|---|---:|---|
| Always predict the average | baseline | the score to beat |
| TF-IDF + Linear Regression | worse than baseline | overfits |
| TF-IDF + Ridge | best | chosen model |

Fill such a table with your own numbers, never with numbers copied from somewhere else.

## 4. Honest limitations

Saying what your model cannot do makes a project more trustworthy, not less. Good limitations are specific:

- "The reviews are mostly from UK hotels in 2015–2017, so the model may do worse on other countries or newer reviews."
- "Negation is only partly handled: 'not clean' works, but longer phrases may not."
- "The labels come from star ratings, which do not always match the text."

## 5. Reproducibility

Another person should get the same results by following your README:

- fix the random seed (`random_state`) for splits and models
- list the package requirements
- include the data, or a script and instructions to download and prepare it
- never fit anything on the test set

## Recap

- A portfolio project proves you can explore, clean, vectorize, evaluate and explain.
- The README tells the whole story: problem, data, run commands, results, examples, limitations.
- Specific, honest limitations make a project stronger.
- Anyone should be able to reproduce your numbers.
