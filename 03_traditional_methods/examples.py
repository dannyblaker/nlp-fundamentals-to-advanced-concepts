"""
Examples for 03_traditional_methods module

Run this file to see traditional NLP methods in action.
"""

from bag_of_words import demonstrate_bow, demonstrate_limitations as demonstrate_bow_limitations
from tfidf import demonstrate_tfidf, demonstrate_applications
from ngrams import demonstrate_ngrams, demonstrate_sklearn_ngrams
from sentiment_analysis import demonstrate_sentiment_analysis, demonstrate_with_nltk_data


def main():
    """
    Run all traditional methods examples.
    """
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + " " * 15 + "NLP TRADITIONAL METHODS EXAMPLES" + " " * 31 + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)

    print("\n\nPart 1: BAG OF WORDS")
    print("=" * 80)
    demonstrate_bow()
    demonstrate_bow_limitations()

    print("\n\n\nPart 2: TF-IDF")
    print("=" * 80)
    demonstrate_tfidf()
    demonstrate_applications()

    print("\n\n\nPart 3: N-GRAMS")
    print("=" * 80)
    demonstrate_ngrams()
    demonstrate_sklearn_ngrams()

    print("\n\n\nPart 4: SENTIMENT ANALYSIS")
    print("=" * 80)
    demonstrate_sentiment_analysis()
    demonstrate_with_nltk_data()

    # Summary
    print("\n\n" + "=" * 80)
    print("SUMMARY: KEY TAKEAWAYS")
    print("=" * 80)

    print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│ TRADITIONAL NLP METHODS: COMPARISON                                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ Bag of Words (BoW):                                                         │
│   ✓ Simple and fast                                                         │
│   ✓ Good baseline                                                           │
│   ✓ Interpretable                                                           │
│   ⚠ Loses word order                                                        │
│   ⚠ No semantic understanding                                               │
│   ⚠ High dimensionality                                                     │
│                                                                             │
│ TF-IDF:                                                                     │
│   ✓ Weights important words                                                 │
│   ✓ Downweights common words                                                │
│   ✓ Better than BoW for most tasks                                          │
│   ✓ Industry standard for document retrieval                                │
│   ⚠ Still no word order or semantics                                        │
│                                                                             │
│ N-grams:                                                                    │
│   ✓ Captures some word order                                                │
│   ✓ Good for language modeling                                              │
│   ✓ Captures phrases                                                        │
│   ⚠ Exponential vocabulary growth                                           │
│   ⚠ Data sparsity for n > 3                                                 │
│   ⚠ Fixed context window                                                    │
│                                                                             │
│ Classical ML (Naive Bayes, SVM, Logistic Regression):                      │
│   ✓ Fast training and inference                                             │
│   ✓ Work well with limited data                                             │
│   ✓ Interpretable (especially Naive Bayes)                                  │
│   ✓ Good baselines                                                          │
│   ⚠ Manual feature engineering required                                     │
│   ⚠ Limited by feature representation                                       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ WHEN TO USE TRADITIONAL METHODS                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ Use Traditional Methods When:                                               │
│   • Limited training data (< 10K examples)                                  │
│   • Need fast training/inference                                            │
│   • Interpretability is crucial                                             │
│   • Resource constraints (no GPU)                                           │
│   • Good baseline needed before deep learning                               │
│   • Document retrieval/search                                               │
│                                                                             │
│ Consider Deep Learning When:                                                │
│   • Large datasets available (> 100K examples)                              │
│   • Complex patterns to learn                                               │
│   • State-of-the-art performance needed                                     │
│   • Computational resources available                                       │
│   • Context and semantics are important                                     │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ REAL-WORLD APPLICATIONS                                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ Document Search/Retrieval:                                                  │
│   → TF-IDF + cosine similarity                                              │
│   → Fast and effective                                                      │
│   → Still widely used in production                                         │
│                                                                             │
│ Spam Detection:                                                             │
│   → Bag of Words + Naive Bayes                                              │
│   → Very fast, good accuracy                                                │
│   → Classic example of traditional NLP success                              │
│                                                                             │
│ Sentiment Analysis (small data):                                            │
│   → TF-IDF + Logistic Regression/SVM                                        │
│   → Good baseline, fast training                                            │
│   → Competitive with DL on small datasets                                   │
│                                                                             │
│ Topic Modeling:                                                             │
│   → TF-IDF + clustering or LDA                                              │
│   → Interpretable topics                                                    │
│   → No labels needed (unsupervised)                                         │
│                                                                             │
│ Keyword Extraction:                                                         │
│   → TF-IDF scores                                                           │
│   → Simple and effective                                                    │
│   → No training required                                                    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ PERFORMANCE EXPECTATIONS                                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ Sentiment Analysis (Movie Reviews):                                         │
│   • Naive Bayes: ~80-83% accuracy                                           │
│   • SVM: ~82-85% accuracy                                                   │
│   • Logistic Regression: ~83-86% accuracy                                   │
│   • Deep Learning (LSTM): ~86-89% accuracy                                  │
│   • Transformers (BERT): ~93-95% accuracy                                   │
│                                                                             │
│ Training Speed (1000 documents):                                            │
│   • Naive Bayes: < 1 second                                                 │
│   • SVM/LogReg: < 5 seconds                                                 │
│   • LSTM: ~1-2 minutes (with GPU)                                           │
│   • BERT fine-tuning: ~5-10 minutes (with GPU)                              │
│                                                                             │
│ Inference Speed (1 document):                                               │
│   • Traditional ML: < 1ms                                                   │
│   • LSTM: ~10-50ms                                                          │
│   • BERT: ~50-200ms                                                         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ BEST PRACTICES                                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│ 1. Always start with traditional methods as baselines                      │
│ 2. Use TF-IDF over BoW for most tasks                                       │
│ 3. Try bigrams (n=2) but be cautious with higher n                          │
│ 4. Cross-validate to avoid overfitting                                      │
│ 5. Consider ensemble methods (combine multiple classifiers)                │
│ 6. Proper preprocessing is crucial (see module 02)                          │
│ 7. Feature selection can improve performance and speed                      │
│ 8. Document the simplest method that works for your use case                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ NEXT STEPS                                                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│ → Proceed to 04_word_embeddings to learn about:                            │
│   • Word2Vec (CBOW and Skip-gram)                                           │
│   • GloVe (Global Vectors)                                                  │
│   • FastText (subword embeddings)                                           │
│   • Dense, semantic representations                                         │
│   • Pre-trained embeddings                                                  │
└─────────────────────────────────────────────────────────────────────────────┘
    """)


if __name__ == "__main__":
    main()
