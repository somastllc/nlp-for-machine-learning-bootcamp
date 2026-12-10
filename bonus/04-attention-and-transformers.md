# Bonus 04 - Attention and Transformers

## Goal

Understand **attention**, the idea that fixed the RNN bottleneck, and the **transformer**, the network built entirely on attention that now powers almost all modern NLP, from Google Translate to ChatGPT.

## 1. The bottleneck

In an encoder–decoder RNN (Bonus 03), the decoder sees the input sentence only through **one** vector: the encoder's final hidden state. A long sentence does not fit well into one vector, so translation quality drops as sentences get longer.

## 2. Attention

**Attention** lets the decoder look back at **all** the encoder's words at every step, and decide how much each one matters right now. These amounts are the **attention weights**; they add up to 1.

**Example:** translating "the room is clean" into Somali, "qolku waa nadiif" (made-up weights for illustration)

| Somali word being written | the | room | is | clean |
|---|---:|---:|---:|---:|
| qolku | 0.2 | **0.7** | 0.05 | 0.05 |
| waa | 0.05 | 0.1 | **0.8** | 0.05 |
| nadiif | 0.05 | 0.1 | 0.05 | **0.8** |

When writing `nadiif`, the decoder pays most attention to `clean`. Nothing has to be squeezed into one vector anymore.

## 3. Self-attention

**Self-attention** applies the same idea inside one sentence: every word looks at every other word in the **same** sentence to build its own meaning.

**Example:** "The hotel was great because **it** was clean." To understand `it`, self-attention gives a high weight to `hotel`, so the vector for `it` now carries the meaning "the hotel".

**Example:** "The room was **not** clean." When building the vector for `clean`, self-attention gives weight to `not`, so `clean` here ends up meaning something close to "dirty". This is exactly what TF-IDF and Word2Vec could not do (Lessons 3 and 5).

Because every word's vector is rebuilt from its sentence, the same word gets **different vectors in different sentences**. These are called **contextual embeddings**.

**Example:** the word `bank`

| Sentence | Word2Vec (Lesson 5) | Transformer |
|---|---|---|
| "We sat on the **bank** of the river." | one fixed vector for `bank` | a vector close to "shore", "land" |
| "I opened an account at the **bank**." | the same vector | a vector close to "money", "finance" |

How it works, in short: each word makes three vectors from its embedding:

| Vector | Role |
|---|---|
| **Query** | what this word is looking for |
| **Key** | what this word offers to others |
| **Value** | the information this word passes on |

A word compares its query with every word's key; a good match gives a high attention weight. Its new vector is the weighted mix of all the values.

## 4. Multi-head attention

One attention pattern cannot capture everything. **Multi-head attention** runs several attention "heads" side by side, and each can learn a different kind of link: one head might link pronouns to nouns, another negation words to adjectives, another verbs to their subjects.

## 5. Word order: positional information

Self-attention looks at all words at once, so on its own it does not know which word comes first: "dog bites man" and "man bites dog" would look the same. Transformers fix this by adding **positional information** to each word's embedding, a vector that encodes the word's position in the sentence.

## 6. The transformer

The **transformer** (Vaswani et al., 2017, "Attention Is All You Need") is a network built from attention, with no RNN at all. Each **block** contains:

1. multi-head self-attention
2. a small feed-forward network (Bonus 01) applied to each word

Models stack many blocks: 12 blocks in the base version of BERT, and many more in large language models.

There are three main shapes:

| Shape | Reads | Best at | Example models |
|---|---|---|---|
| Encoder only | the whole input in both directions | understanding: classification, named entities, search | BERT |
| Decoder only | left to right, predicting the next word | generating text | GPT and most chat models |
| Encoder–decoder | an input, then writes an output | translation, summarization | T5, the original transformer |

## 7. Subword tokens

Transformers read **subword tokens**, not whole words (Lesson 2). A rare or new word is split into known pieces, so the model never has to drop an unknown word.

**Example:** a word the model has never seen, such as a new hotel name, can be split into smaller pieces it does know. The Somali tokenizer from Lesson 2 was trained so that common Somali words stay whole and rare ones split into frequent pieces.

## 8. Why transformers replaced RNNs

| | RNN / LSTM | Transformer |
|---|---|---|
| Processing | one word after another | all words at the same time |
| Training speed on GPUs | slow | fast, so it can learn from huge amounts of text |
| Links between distant words | weak, fade over many steps | direct: any word can attend to any other |
| Cost | lower for short texts | attention grows quickly with text length, so very long texts are expensive |

Being able to train fast on huge text collections is what made **pretrained models** and **LLMs** possible, the topic of the next bonus.

## Recap

- Attention lets a model look at every input word and weight how much each matters.
- Self-attention builds each word's meaning from the other words in the same sentence, giving contextual embeddings: `bank` gets a different vector by a river and in a city.
- Query, key and value vectors decide the attention weights; multi-head attention learns several kinds of links.
- Transformers add positional information because attention alone ignores order.
- Encoder-only models understand, decoder-only models generate, encoder–decoder models translate.
- Transformers train in parallel, which made huge pretrained models possible.
