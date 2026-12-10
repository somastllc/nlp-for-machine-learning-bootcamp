# Bonus 06 - Somali NLP and Responsible Data Use

## Goal

See what changes when the preprocessing and vectorization concepts from Lessons 2 and 3 meet Somali text: why English tools give wrong results, how Somali stopwords, word endings, apostrophes, mixed-language writing and spelling affect preprocessing and vectorization, and how to collect and use Somali data responsibly.

## 1. Preprocessing Somali text

This section is particularly important for Somali NLP research. An English NLTK pipeline uses assumptions about English spelling, English stopwords, and English dictionary forms. Somali has its own vocabulary, grammatical patterns, and writing conventions, so the same pipeline may produce incorrect results.

### Somali stopwords

Somali has common words such as `iyo`, `waa`, `oo`, `ee`, `ku`, `ka`, `u`, and `la`. A researcher could start by counting frequent words in Somali training text and reviewing which ones might be removable **for a specific task**. But frequency alone does not make a word unimportant.

Consider:

```text
Dharku ma fiicna.
```

This means roughly **“The clothes are not good.”** Here, `ma` expresses negation. If a stopword list removes `ma`, it removes a key part of the message's meaning. Interestingly, NLTK's English stopword list contains `ma` as an English contraction fragment, so an English preprocessing pipeline can accidentally remove this Somali negation word.

### Somali word endings

Somali often adds endings to nouns to express meanings that English may express with separate words. For example:

| Base word | Form with “the” | English meaning |
|---|---|---|
| `nin` | `ninka` | man → the man |
| `naag` | `naagta` | woman → the woman |
| `buug` | `buugga` | book → the book |
| `magaalo` | `magaalada` | city → the city |

We might be tempted to make a stemmer that simply removes `-ka` from words. That might appear to work for `ninka`, but not for all Somali noun forms. Worse, it could damage words such as `Afrika` that happen to end in similar letters. **A Somali stemmer needs language-aware rules and testing; blindly cutting endings is not enough.**

### Apostrophes are important in Somali

Consider the Somali word:

```text
la'aan
```

The apostrophe is part of standard Somali spelling and represents a glottal stop. The word means **“without.”** An English-only cleaning rule that keeps only letters removes the apostrophe, producing pieces like `la` and `aan`. That changes the tokenization and can lose useful information.

A preprocessing rule that seems fine for English punctuation may therefore be incorrect for Somali. We should inspect the output and decide how Somali apostrophes should be handled rather than deleting them automatically.

### Mixed Somali and English

Somali speakers often write messages such as:

```text
Meeting-ka waa berri.
```

This means **“The meeting is tomorrow.”** Here, `meeting` is English, while `-ka` is a Somali ending. An English-only cleaning rule may remove the hyphen and produce `meeting` and `ka` as separate tokens. That split might be useful in some tasks, but not in others. We need an explicit policy for mixed-language text rather than assuming the English rule is always right.

### Spelling variation

A Somali dataset may contain both `Soomaaliya` and `Somalia`. The spelling difference may come from different writing habits or language usage. A word-based vocabulary can treat them as different entries. We could normalize common variations, but only if doing so makes sense for our task and does not remove information we need.

### A Somali toolkit

This gap is why we are building **[SomLTK — Somali Language Toolkit](https://github.com/somastllc/SomLTK)**, an NLTK-style toolkit for Somali; it is still in development. The motivation is that Somali text needs language-aware preprocessing resources rather than relying entirely on English stopword lists and English lemmatizers. Until appropriate tools are available and evaluated, small task-specific Somali rules may be safer than applying English rules without checking their output.

## 2. Somali words in a vocabulary

A vectorizer (Lesson 3) treats every distinct string as a separate column. In Somali, one idea often appears in several forms, so related words end up in unrelated columns.

**Example:** three Somali documents through the default `CountVectorizer`

| Document | Meaning | `buug` | `buugga` | `cusba` | `cusub` | `ma` | `waa` |
|---|---|---:|---:|---:|---:|---:|---:|
| `buug cusub` | new book | 1 | 0 | 0 | 1 | 0 | 0 |
| `buugga waa cusub` | the book is new | 0 | 1 | 0 | 1 | 0 | 1 |
| `buugga ma cusba` | the book is not new | 0 | 1 | 1 | 0 | 1 | 0 |

A Somali reader sees one word in `buug` and `buugga`, but the vectorizer gives them two separate columns. Negation changes the adjective's ending too: `cusub` (“new”) becomes `cusba` after `ma`. With a large corpus, a model can still learn that each form matters; with a small Somali dataset, each form may appear only a few times. Bigrams such as `ma cusba` can keep the negation together, and rules that normalize endings can help, but both must be tested.

### One-letter words are dropped by default

The default `CountVectorizer` ignores one-letter words, so the common Somali word `u` (“to” or “for”) never becomes a column. Setting `token_pattern=r"(?u)\b\w+\b"` keeps it.

**Example:** `u sheeg` and `ii sheeg`

| Setting | Vocabulary |
|---|---|
| Default | `ii`, `sheeg` |
| `token_pattern=r"(?u)\b\w+\b"` | `ii`, `sheeg`, `u` |

### Word embedding coverage

Lesson 5's Word2Vec model learns its vocabulary from English SMS. A Somali or mixed-language message such as `Meeting-ka waa berri` can contain words the model never saw often enough to learn a vector. Check how many tokens have vectors on a sample of the text you plan to use before relying on embeddings trained in another language or domain.

## 3. Putting it together: English tools on one Somali sentence

Take this sentence:

```text
Dharku ma fiicna. Meeting-ka waa berri, kaalay dib u dhac la'aan.
```

If we send it through the English preprocessing pipeline from Lesson 2 (lowercase, remove punctuation, tokenize, remove English stopwords, lemmatize), three things go wrong:

- `ma` is deleted, because it is in NLTK's English stopword list, so "not good" becomes "good".
- `Meeting-ka` is split into `meeting` and `ka`, and `la'aan` into `la` and `aan`, because the hyphen and apostrophe are removed.
- The English lemmatizer does not know Somali words, so it cannot reduce Somali forms such as `buugga` to `buug`.

NLTK has no Somali stopword list at all. Every step must be checked on Somali text before it is trusted.

## 4. Project ideas

| Idea | Capstone path |
|---|---|
| Somali news topic classification | Classification |
| Somali sentiment dataset collection and classification | Classification |
| Named entity recognition for Somali text | Not a capstone path (sequence labeling); good for later study |

## 5. Somali text checklist

- Build your own stopword list; NLTK has none for Somali. Keep negation words such as `ma`.
- Do not apply NLTK's English stopword list or English lemmatizer to Somali text.
- Decide how to treat word endings (`ninka`, `buugga`), apostrophes (`la'aan`) and mixed words (`meeting-ka`), and test each rule.
- Note spelling variation, dialect and how much English the text contains.

## 6. Responsible data rules

- Get permission when collecting private or community data.
- Do not publish sensitive personal text.
- Record where data came from and its license.
- Write labeling rules before labeling, and report who labeled the data.
- Document known bias and limitations.
- Avoid claiming high model quality without proper evaluation.

## Practical takeaway

A useful Somali NLP project can start small: collect clean labeled examples, build a transparent baseline, and publish the process clearly.
