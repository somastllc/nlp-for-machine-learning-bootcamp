# Bonus 01 - Neural Networks (ANN)

## Goal

Understand how an **artificial neural network (ANN)** works: what a neuron computes, how neurons are stacked into layers, how a network learns from its mistakes, and how text enters a network. Every model in the next bonuses (CNNs, RNNs and transformers) is built from these pieces.

## 1. From Logistic Regression to a neuron

You already know one neuron: **Logistic Regression**. It multiplies each input feature by a weight, adds them up with a bias, and turns the result into a probability.

```text
z = (w1 × x1) + (w2 × x2) + ... + b
output = activation(z)
```

- **inputs** (`x`): the features, for example word counts
- **weights** (`w`): how much each input matters, learned in training
- **bias** (`b`): a starting value, also learned
- **activation**: a function applied to `z`

**Example:** a spam neuron with two inputs: does the message contain `free` (x1) and `meeting` (x2)? Weights w1 = 2.0, w2 = -1.5, bias b = -1.0.

| Message | x1 (`free`) | x2 (`meeting`) | z | sigmoid(z) |
|---|---:|---:|---:|---:|
| "claim your free prize" | 1 | 0 | 2.0 − 1.0 = 1.0 | 0.73 → spam |
| "meeting at 5" | 0 | 1 | −1.5 − 1.0 = −2.5 | 0.08 → ham |

## 2. Activation functions

The activation decides what the neuron passes on. Without it, stacking layers would still give a straight-line model.

| Activation | Rule | z = −2 | z = 0 | z = 2 | Common use |
|---|---|---:|---:|---:|---|
| Sigmoid | squeezes z into 0–1 | 0.12 | 0.5 | 0.88 | output for yes/no (spam or ham) |
| ReLU | keeps z if positive, else 0 | 0 | 0 | 2 | hidden layers |
| Softmax | turns several scores into probabilities that sum to 1 | | | | output for many classes (news topics) |

For **regression**, like the hotel score in Lesson 6, the output neuron uses no activation: it returns z as the number.

## 3. Layers

A neural network connects many neurons in **layers**:

- **input layer:** the features
- **hidden layers:** neurons that combine the inputs into new features
- **output layer:** the prediction

A network with many hidden layers is called **deep**, which is where the name **deep learning** comes from.

Hidden layers let the network learn **combinations** that single words cannot express.

**Example:** a hidden neuron with ReLU, inputs `not` and `good`, weights 1.0 and 1.0, bias −1.5

| Text contains | z | ReLU(z) |
|---|---:|---:|
| `good` only | 1.0 − 1.5 = −0.5 | 0 |
| `not` only | 1.0 − 1.5 = −0.5 | 0 |
| `not` and `good` | 2.0 − 1.5 = 0.5 | 0.5 |

This neuron fires only when both words appear, so it works as a "not good" detector. The next layer can use it as a strong negative feature. Nobody writes these weights by hand: the network learns them.

## 4. How a network learns

Training repeats four steps many times:

1. **Forward pass:** run the inputs through the network and get a prediction.
2. **Loss:** measure how wrong the prediction is.
3. **Backpropagation:** work backwards through the layers to find how much each weight caused the error.
4. **Gradient descent:** change every weight a little in the direction that reduces the loss. The size of the step is the **learning rate**.

One pass over the whole training set is an **epoch**. The data is usually fed in small groups called **batches**.

**Example:** log loss for one spam message (true answer: spam = 1)

| Predicted spam probability | Loss = −ln(probability) |
|---:|---:|
| 0.9 | 0.11 (small: almost right) |
| 0.73 | 0.31 |
| 0.2 | 1.61 (large: confidently wrong) |

Gradient descent pushes the weights so that, next time, the probability for this message moves up and the loss goes down. For regression, the loss is usually the squared error, the same idea behind RMSE.

## 5. Overfitting

Neural networks have many weights, so they can memorize the training data, just like Linear Regression did in Lesson 6. Common fixes:

| Fix | Idea |
|---|---|
| Validation set | keep some training data aside and watch its loss during training |
| Early stopping | stop training when the validation loss starts to rise |
| Dropout | randomly switch off some neurons during training, so the network cannot rely on any single one |
| Weight penalty | punish large weights, like Ridge does |

## 6. Text as input: the embedding layer

A network needs numbers. For text, the first layer is usually an **embedding layer**: every word in the vocabulary gets an ID, and the layer looks up a vector for each ID.

**Example:** "room not clean" → IDs [12, 7, 45] → three vectors, each with, say, 50 numbers

These vectors are like Word2Vec vectors (Lesson 5), but they are learned **during training for the task**, so words that matter for spam or for hotel scores get useful vectors.

The simplest text network averages the word vectors and feeds the average into hidden layers. But averaging loses word order: "not clean, good" and "clean, not good" get the same average. The next two bonuses show networks that keep the order: **CNNs** and **RNNs**.

## 7. Tools and hardware

People rarely write neural networks from scratch. They use **deep learning libraries** that handle backpropagation and gradient descent automatically:

| Library | Notes |
|---|---|
| **PyTorch** | the most common choice in research and in Hugging Face models |
| **TensorFlow** with **Keras** | Keras gives a simple way to stack layers |

Training means multiplying large tables of numbers millions of times. A **GPU** (graphics card) does thousands of these multiplications at the same time, so training that takes days on a normal processor (CPU) can take hours on a GPU. Small networks still train fine on a laptop; large language models need many GPUs.

## Recap

- A neuron computes a weighted sum plus a bias, then applies an activation; Logistic Regression is one neuron.
- Layers of neurons learn combinations of features, such as "not" + "good".
- Training repeats forward pass, loss, backpropagation and gradient descent.
- Networks overfit easily; validation, early stopping and dropout help.
- Text enters through an embedding layer that learns a vector for each word.
- Libraries such as PyTorch and Keras do the training math; GPUs make it fast.
