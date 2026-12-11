# Bonus 02 - CNNs for Text

## Goal

Understand how a **convolutional neural network (CNN)** reads text: small filters slide over the words to find important short phrases, wherever they appear. CNNs are best known for images, but the same idea works for sentences.

## 1. The problem CNNs solve

Bag of words and averaged embeddings (Bonus 01) lose word order. But meaning often sits in **short phrases**:

- "not good" is negative, even though "good" is positive
- "free entry" signals spam more than "free" or "entry" alone

Bigrams in TF-IDF (Lesson 3) catch some of these, but only phrases that appeared often enough in training, and each bigram is a separate column with no link to similar phrases. A CNN **learns** which phrases matter, and similar phrases such as "not good" and "not great" can trigger the same filter because their word vectors are similar.

## 2. Filters

A **filter** (also called a kernel) looks at a small window of words at a time, for example 2 words. It multiplies the window's word vectors by its weights and gives one score: high when the window looks like the pattern the filter has learned.

The filter **slides** along the sentence, one word at a time. This sliding operation is called a **convolution**.

**Example:** a 2-word filter that has learned to detect negative phrases, sliding over "the room was not good" (made-up scores for illustration)

| Window | Filter score |
|---|---:|
| the room | 0.1 |
| room was | 0.0 |
| was not | 0.4 |
| not good | 0.9 |

The filter fires strongly on "not good". It would fire on "not good" at the start of a sentence too: a CNN finds a pattern **wherever** it appears.

## 3. Many filters, several sizes

A real model has many filters, often around 100 for each window size, and each learns a different pattern:

| Filter | Window | Might learn to detect |
|---|---|---|
| A | 2 words | negation: "not good", "not clean" |
| B | 2 words | praise: "very friendly", "highly recommend" |
| C | 3 words | spam calls to action: "call now to", "claim your free" |
| D | 4 words | complaints about rooms: "the room was dirty" |

Nobody chooses these patterns. The filter weights are learned with backpropagation, like any other weights in a network.

## 4. Pooling

After sliding, each filter has one score per window, and the number of windows depends on the sentence length. **Max pooling** keeps only the highest score of each filter.

**Example:** max pooling for the negation filter above: max(0.1, 0.0, 0.4, 0.9) = **0.9**, meaning "a negative phrase appears somewhere in this review".

After pooling, every review, long or short, becomes a fixed-size vector with one number per filter.

## 5. The full model

```text
words → embedding layer → filters (convolution) → max pooling → hidden layer → output
```

- For **classification** (spam or ham), the output is a sigmoid or softmax.
- For **regression** (a hotel score), the output is a single number.

A simple, well-known version of this design (Kim, 2014) showed that one layer of filters on top of pretrained word vectors works well for sentence classification.

## 6. Strengths and limits

| Strengths | Limits |
|---|---|
| finds useful phrases automatically | sees only short windows, so it misses links between distant words |
| fast: all windows can be computed at the same time | max pooling throws away *where* a phrase appeared |
| similar phrases share filters through similar word vectors | needs more data and tuning than TF-IDF + Logistic Regression |

**Example of the main limit:** in "The room, which the website described as quiet and spotless, was not" the important link is between "room" and "not", many words apart. A 2- to 4-word filter cannot see both. The next bonus introduces networks that read the whole sentence in order: **RNNs**.

## Recap

- CNN filters slide over word vectors and score short phrases.
- Many filters with several window sizes learn many patterns automatically.
- Max pooling keeps each filter's strongest score and gives a fixed-size vector.
- CNNs are fast and good at local phrases, but miss long-distance meaning.
