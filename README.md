# Natural Language Processing: From Basics to Advanced

A comprehensive Python repository that teaches Natural Language Processing (NLP) from fundamental concepts to advanced techniques. This repository demonstrates various approaches, compares methodologies, and provides practical examples using real-world datasets.

[![A Danny Blaker project badge](https://github.com/dannyblaker/dannyblaker.github.io/blob/main/danny_blaker_project_badge.svg)](https://github.com/dannyblaker/)

## 📚 Learning Path

This repository is organized into progressive modules:

1. **Basics** - Text fundamentals and tokenization
2. **Preprocessing** - Text cleaning and normalization
3. **Traditional Methods** - Statistical and rule-based approaches
4. **Word Embeddings** - Distributed representations
5. **Neural Methods** - Deep learning for NLP
6. **Transformers** - Modern attention-based architectures
7. **Advanced Topics** - Real-world applications

## 🗂️ Repository Structure

```
nlp/
├── README.md
├── requirements.txt
├── NLP_CHALLENGES.md                 # Comprehensive challenges guide
├── 01_basics/
│   ├── __init__.py
│   ├── text_fundamentals.py          # String operations, Unicode
│   ├── tokenization.py                # Word, sentence tokenization
│   └── examples.py                    # Hands-on examples
├── 02_preprocessing/
│   ├── __init__.py
│   ├── cleaning.py                    # Text cleaning techniques
│   ├── normalization.py               # Lowercasing, stemming, lemmatization
│   └── examples.py
├── 03_traditional_methods/
│   ├── __init__.py
│   ├── bag_of_words.py               # BoW, CountVectorizer
│   ├── tfidf.py                      # TF-IDF weighting
│   ├── ngrams.py                     # N-gram models
│   ├── sentiment_analysis.py         # Classical sentiment analysis
│   └── examples.py
├── 04_word_embeddings/
│   ├── __init__.py
│   ├── word2vec.py                   # Word2Vec implementation
│   ├── glove.py                      # GloVe usage
│   ├── fasttext.py                   # FastText for subword
│   └── examples.py
├── 05_neural_methods/
│   ├── __init__.py
│   ├── rnn_basics.py                 # Vanilla RNN
│   ├── lstm_gru.py                   # LSTM and GRU
│   ├── seq2seq.py                    # Sequence-to-sequence
│   └── examples.py
├── 06_transformers/
│   ├── __init__.py
│   ├── attention.py                  # Attention mechanism
│   ├── bert.py                       # BERT fine-tuning
│   ├── gpt.py                        # GPT models
│   └── examples.py
└── 07_advanced_topics/
    ├── __init__.py
    ├── ner.py                        # Named Entity Recognition
    ├── question_answering.py         # QA systems
    ├── summarization.py              # Text summarization
    └── examples.py
```

## 🚀 Quick Start

### Prerequisites

- Python 3.13+
- 4GB+ RAM recommended for neural models
- GPU optional but recommended for deep learning

### Installation

```bash
# Activate the virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download required NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger'); nltk.download('averaged_perceptron_tagger_eng'); nltk.download('movie_reviews')"

# Download spaCy model
python -m spacy download en_core_web_sm
```

### Running Examples

Each module contains an `examples.py` file demonstrating the concepts:

```bash
# Basic tokenization examples
python 01_basics/examples.py

# Text preprocessing
python 02_preprocessing/examples.py

# Traditional NLP methods
python 03_traditional_methods/examples.py

# Word embeddings
python 04_word_embeddings/examples.py

# Neural methods
python 05_neural_methods/examples.py

# Transformer models
python 06_transformers/examples.py

# Advanced topics
python 07_advanced_topics/examples.py
```

## 📖 Module Overview

### 1. Basics

Learn the fundamentals of text processing:
- Unicode and character encoding
- Regular expressions
- Tokenization (word, sentence, subword)
- Part-of-speech tagging

**Key Takeaways:**
- ✅ Foundation for all NLP tasks
- ✅ Language-agnostic principles
- ⚠️ Tokenization varies by language

### 2. Preprocessing

Master text cleaning and normalization:
- Lowercasing and case folding
- Stop word removal
- Stemming vs. Lemmatization
- Handling special characters and noise

**Key Takeaways:**
- ✅ Reduces vocabulary size
- ✅ Improves model performance
- ⚠️ Can lose important information
- ⚠️ Language-dependent strategies

### 3. Traditional Methods

Understand statistical and rule-based approaches:
- Bag of Words (BoW)
- TF-IDF (Term Frequency-Inverse Document Frequency)
- N-grams
- Naive Bayes classification
- Sentiment analysis

**Key Takeaways:**
- ✅ Fast and interpretable
- ✅ Work well with limited data
- ✅ Baseline for comparison
- ⚠️ Lose word order and context
- ⚠️ High dimensionality issues

### 4. Word Embeddings

Explore distributed representations:
- Word2Vec (CBOW and Skip-gram)
- GloVe (Global Vectors)
- FastText (subword embeddings)
- Visualization techniques

**Key Takeaways:**
- ✅ Capture semantic relationships
- ✅ Dense, low-dimensional vectors
- ✅ Pre-trained models available
- ⚠️ Static embeddings (no context)
- ⚠️ Out-of-vocabulary issues (except FastText)

### 5. Neural Methods

Dive into deep learning for NLP:
- Recurrent Neural Networks (RNN)
- Long Short-Term Memory (LSTM)
- Gated Recurrent Units (GRU)
- Sequence-to-Sequence models
- Attention mechanisms

**Key Takeaways:**
- ✅ Handle sequential data naturally
- ✅ Learn complex patterns
- ✅ State-of-the-art performance
- ⚠️ Computationally expensive
- ⚠️ Require large datasets
- ⚠️ Vanishing gradient problems

### 6. Transformers

Master modern NLP architectures:
- Self-attention mechanism
- Transformer architecture
- BERT (Bidirectional Encoder Representations)
- GPT (Generative Pre-trained Transformer)
- Fine-tuning strategies

**Key Takeaways:**
- ✅ Parallel processing (vs sequential RNN)
- ✅ Contextual embeddings
- ✅ Transfer learning capabilities
- ✅ State-of-the-art on most tasks
- ⚠️ Very large model sizes
- ⚠️ High computational requirements
- ⚠️ Less interpretable

### 7. Advanced Topics

Apply NLP to real-world problems:
- Named Entity Recognition (NER)
- Question Answering systems
- Text summarization (extractive & abstractive)
- Machine translation
- Multilingual models

**Key Takeaways:**
- ✅ Production-ready solutions
- ✅ Combines multiple techniques
- ⚠️ Domain-specific challenges
- ⚠️ Evaluation complexity

## 🎯 Common NLP Challenges

See [NLP_CHALLENGES.md](NLP_CHALLENGES.md) for a detailed discussion of:

1. **Ambiguity** - Words with multiple meanings
2. **Context Dependency** - Understanding based on context
3. **Data Scarcity** - Limited labeled data for some languages/domains
4. **Computational Cost** - Resource requirements for large models
5. **Evaluation Metrics** - Measuring performance appropriately
6. **Bias and Fairness** - Addressing societal biases in models
7. **Multilingual Challenges** - Different languages, different problems

## 📊 Datasets Used

This repository uses well-known corpora:

- **NLTK Corpora**: Brown, Reuters, Movie Reviews
- **20 Newsgroups**: Multi-class text classification
- **IMDB Reviews**: Sentiment analysis
- **CoNLL 2003**: Named Entity Recognition
- **SQuAD**: Question Answering
- **Common Crawl**: Pre-trained embeddings

## 🔍 Comparison of Approaches

| Approach | Speed | Data Needs | Performance | Interpretability |
|----------|-------|------------|-------------|------------------|
| Rule-based | ⚡⚡⚡ | Low | Medium | ⭐⭐⭐ |
| TF-IDF | ⚡⚡⚡ | Low | Medium | ⭐⭐⭐ |
| Word2Vec | ⚡⚡ | Medium | Good | ⭐⭐ |
| LSTM | ⚡ | High | Good | ⭐ |
| Transformers | 🐌 | Very High | Excellent | ⭐ |

## 📚 Resources & References

- **Books**: 
  - "Speech and Language Processing" by Jurafsky & Martin
  - "Natural Language Processing with Python" by Bird, Klein & Loper
  - "Deep Learning for NLP" by Palash Goyal et al.

- **Papers**:
  - "Attention is All You Need" (Vaswani et al., 2017)
  - "BERT: Pre-training of Deep Bidirectional Transformers" (Devlin et al., 2018)
  - "Efficient Estimation of Word Representations" (Mikolov et al., 2013)

- **Online Resources**:
  - Hugging Face Documentation
  - Stanford CS224N
  - Fast.ai NLP Course