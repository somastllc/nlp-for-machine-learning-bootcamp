# Bonus 03 - RNNs, LSTM and GRU

## Goal

Understand how a **recurrent neural network (RNN)** reads text in order, one word at a time, while keeping a memory of what came before; why plain RNNs forget; and how **LSTM** and **GRU** networks fix this. These models powered translation and speech systems before transformers.

## 1. Reading word by word

People read a sentence in order and remember what they have read. An RNN does the same. At every step it takes:

- the **current word** (its vector), and
- its **memory** of the words so far, called the **hidden state**

and produces a new hidden state. The same weights are used at every step.

```text
hidden state (new) = f(current word, hidden state (old))
```

**Example:** an RNN reading "the room was not clean" (a description of what the memory holds, for illustration)

| Step | Word | What the hidden state holds |
|---:|---|---|
| 1 | the | start of a sentence |
| 2 | room | we are talking about a room |
| 3 | was | a description of the room is coming |
| 4 | not | the description will be negated |
| 5 | clean | the room was **not** clean → negative |

After the last word, the hidden state summarizes the whole sentence, **including the order**: "not clean" and "clean, not" end in different states.

## 2. What RNNs can do

| Use | How | Example |
|---|---|---|
| Classification or regression | use the last hidden state as the sentence vector | spam or ham; a hotel score |
| Sequence labeling | make a prediction at **every** step | tag each word as a person, place or other (named entity recognition) |
| Text generation | predict the next word, add it, repeat | autocomplete on a phone keyboard |

## 3. Why plain RNNs forget

During training, backpropagation must send the error back through every step. In a plain RNN, the signal gets multiplied at each step and usually shrinks, so after many steps almost nothing reaches the early words. This is the **vanishing gradient** problem: the network cannot learn links between distant words.

**Example:** "The hotel that my friend recommended after her trip to Mogadishu last year **was** ..." To agree with "hotel", the network must remember a word from many steps back. A plain RNN often loses it.

## 4. LSTM and GRU: memory with gates

**LSTM** (Long Short-Term Memory) adds a separate memory line, the **cell state**, and three **gates**. A gate is a small set of weights with a sigmoid output between 0 (block) and 1 (let through), learned like any other weights.

| Gate | Question it answers |
|---|---|
| Forget gate | What old information should be erased? |
| Input gate | What new information should be stored? |
| Output gate | What part of the memory should be used now? |

**Example:** reading "the room was not clean, but the staff were great": at "but", the forget gate can lower the weight of the room complaint, and the input gate can store the new topic, the staff.

**GRU** (Gated Recurrent Unit) is a simpler version with two gates (update and reset) and no separate cell state. It trains faster and often works about as well.

**Bidirectional** RNNs read the sentence twice, left to right and right to left, so every word sees both its past and its future context.

## 5. Encoder–decoder models for translation

To translate, two RNNs work together:

1. The **encoder** reads the English sentence and compresses it into its final hidden state.
2. The **decoder** starts from that state and writes the Somali sentence one word at a time.

```text
"the room is clean" → encoder → one vector → decoder → "qolku waa nadiif"
```

This design is called **sequence-to-sequence (seq2seq)**.

**The bottleneck:** the whole sentence must fit into **one** vector. For a long sentence, that vector cannot hold everything, and translations of long sentences get worse. The next bonus shows the fix: **attention**.

## 6. Limits of RNNs

| Limit | Why it matters |
|---|---|
| Slow | words must be processed one after another, so training cannot run in parallel |
| Still forget over long texts | LSTM and GRU help, but a paragraph is still hard |
| One-vector bottleneck in seq2seq | long inputs are squeezed into a single state |

## Recap

- An RNN reads words in order and updates a hidden state that remembers what came before.
- RNNs can classify, label every word, or generate text.
- Plain RNNs forget distant words (vanishing gradients).
- LSTM and GRU use gates to decide what to keep, add and use.
- Encoder–decoder RNNs translate, but squeeze the whole sentence into one vector.
