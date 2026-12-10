# Bonus 05 - Modern NLP: Pretrained Models and LLMs

## Goal

Understand how modern NLP uses transformers in practice: models are **pretrained** on huge amounts of text, then **fine-tuned** or **prompted** for a task. Learn what large language models (LLMs) can and cannot do, how to choose a model on Hugging Face, and how to compare it fairly with the classical baselines from this course.

## 1. Pretraining and fine-tuning

Training a transformer from zero needs billions of words and a lot of computing power. Instead, models are trained in two stages:

| Stage | Data | What the model learns |
|---|---|---|
| **Pretraining** | huge amounts of unlabeled text (books, websites, Wikipedia) | general language, by predicting hidden or next words |
| **Fine-tuning** | a small labeled dataset, like our SMS messages | one task, such as spam or ham |

**Example:** during pretraining, a model sees "The room was ___ and the staff were rude" millions of times in different forms and learns to fill the gap with words like `dirty`. It learns grammar, word meanings and facts **before** it sees any labels. Fine-tuning on a few thousand spam examples can then beat a model trained from zero on the same data.

This is called **transfer learning**: knowledge from one huge task transfers to your small task.

## 2. BERT and GPT

| | BERT-style (encoder) | GPT-style (decoder) |
|---|---|---|
| Pretraining task | fill in hidden words: "The room was [MASK]" | predict the next word: "The room was ..." |
| Reads text | both directions at once | left to right |
| Best at | understanding: classification, named entities, search | generating text |
| Typical use | fine-tune with a small output layer for your labels | prompt it, or fine-tune it, to write answers |

## 3. Large language models

A **large language model (LLM)** is a very large GPT-style transformer, with billions of weights, pretrained on a huge amount of text and then trained to **follow instructions**. You give it a **prompt** in plain language, and it writes an answer.

**Example:** prompting instead of training

| Prompt style | Prompt |
|---|---|
| Zero-shot (no examples) | "Is this hotel review positive or negative? Review: The room was not clean." |
| Few-shot (a few examples) | "Review: Great staff → positive. Review: Dirty bathroom → negative. Review: The room was not clean →" |

No training data and no code for a model: the examples live in the prompt. That is why LLMs are useful when you have few labeled examples.

One LLM can do many tasks this course did not cover:

| Task | Example |
|---|---|
| Translation | English → Somali |
| Summarization | 500 hotel reviews → the three most common complaints |
| Question answering | "Which reviews mention noise at night?" |
| Named entity recognition | find the people, places and organizations in a news article |
| Text generation | draft a polite reply to an unhappy guest |

## 4. Tokens and the context window

LLMs read and write **tokens**, the subword pieces from Lesson 2, not whole words. In English, one token is often about three quarters of a word; Somali words are usually split into more tokens, because the model saw less Somali text.

| Idea | What it means |
|---|---|
| **Context window** | the most tokens the model can read at once: the prompt plus its answer. Text beyond the limit is cut off or must be split |
| **Cost** | paid LLM services usually charge per token, for both the prompt and the answer |
| **Speed** | longer prompts and answers take longer |

**Example:** asking an LLM to summarize 500 hotel reviews may not fit into one prompt. You would split the reviews into groups, summarize each group, then summarize the summaries.

## 5. Evaluating generated text

For classification and regression, we compare a prediction with one correct answer. Generated text is harder: a good translation or summary can be written in many ways.

| Method | How it works | Used for |
|---|---|---|
| **BLEU** | counts how many word sequences (n-grams) of the output also appear in a reference translation | translation |
| **ROUGE** | counts how much of a reference summary's wording appears in the output | summarization |
| **Human review** | people rate the output for correctness, fluency and usefulness | everything, especially when the result matters |

**Example:** the reference translation is "the room is clean". The output "the room is not clean" shares four of its five words with the reference and gets a fairly high BLEU score, yet it means the opposite. Automatic scores are useful for comparing systems quickly, but a fluent speaker should check samples, especially for Somali.

## 6. Limits of LLMs

| Limit | What it means |
|---|---|
| Hallucination | the model can state wrong facts confidently |
| Weaker in low-resource languages | Somali has far less training text than English, so answers are usually worse; test before trusting |
| Cost and speed | large models need GPUs or a paid service |
| Hard to explain | no word weights to read, unlike Logistic Regression or Ridge |
| Privacy | sending private text to an online service may not be allowed |
| Bias | models learn from human text, so they can repeat stereotypes about genders, groups or countries found in that text |

An LLM's answers still need **evaluation** on a labeled test set, exactly like our models.

## 7. Choosing a model on Hugging Face

[Hugging Face](https://huggingface.co) is a website for sharing pretrained models and datasets. Model names often describe the model:

```text
distilbert/distilbert-base-uncased-finetuned-sst-2-english
```

| Part | Meaning |
|---|---|
| `distilbert` | a smaller, faster version of BERT |
| `uncased` | text is lowercased first |
| `finetuned-sst-2` | fine-tuned on SST-2, movie-review sentences labeled positive or negative |
| `english` | trained on English |

This is a ready-made English sentiment classifier. It is not a good choice for Somali text, or for predicting a hotel score from 2.5 to 10.

Before using any model, read its **model card** and check:

- the task, the training data and the language
- the outputs or labels
- how and on what it was evaluated
- known limitations and biases
- the **license**: Apache 2.0 and MIT allow commercial use; CC BY-NC allows non-commercial use only

For Somali, the Hub has documented resources such as [`masakhane/masakhanews`](https://huggingface.co/datasets/masakhane/masakhanews) (news articles with topic labels) and [`somast/somali-tokenizer`](https://huggingface.co/somast/somali-tokenizer) (the tokenizer from Lesson 2).

## 8. Classical or modern?

| | Classical (TF-IDF + Logistic Regression or Ridge) | Modern (fine-tuned transformer or LLM) |
|---|---|---|
| Context and negation | weak | strong |
| Labeled data needed | a few thousand examples | fewer when fine-tuning; sometimes none with prompting |
| Speed and cost | fast, runs on any laptop | slower; often needs a GPU or a paid service |
| Explaining predictions | easy: read the weights | hard |
| Good first choice? | yes, always build it first | when the baseline is not good enough |

A modern model is worth it only if it clearly beats the classical baseline on the **same test set** with the **same metric**, at a speed and cost you can accept.

## Recap

- Models are pretrained on huge unlabeled text, then fine-tuned or prompted for a task.
- BERT-style models understand text; GPT-style models generate it.
- LLMs follow prompts and cover many tasks, but can be wrong, biased and weaker in Somali.
- LLMs read a limited number of tokens (the context window), and cost is counted in tokens.
- Generated text is scored with BLEU or ROUGE, but human review is still needed.
- Read the model card and license before using a model from Hugging Face.
- Build the classical baseline first; use a modern model only when it clearly does better.
