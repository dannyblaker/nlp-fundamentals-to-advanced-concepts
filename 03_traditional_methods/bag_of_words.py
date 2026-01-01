"""
Bag of Words (BoW)

The simplest text representation: count word occurrences.

Key Concepts:
- Document-term matrix
- CountVectorizer
- Binary vs frequency counts
- Vocabulary limitations
"""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from typing import List, Dict
from collections import Counter


class BagOfWords:
    """
    Bag of Words implementation and demonstrations.
    """

    @staticmethod
    def simple_bow(documents: List[str]) -> tuple:
        """
        Simple Bag of Words implementation from scratch.

        Benefits:
        - Simple to understand and implement
        - Fast
        - Interpretable

        Shortcomings:
        - Loses word order ("dog bites man" vs "man bites dog")
        - No semantic understanding
        - High dimensionality (one dimension per unique word)
        - Sparse matrices (most values are 0)

        Returns:
            (vocabulary, document_vectors)
        """
        # Build vocabulary
        vocabulary = set()
        for doc in documents:
            vocabulary.update(doc.lower().split())

        vocabulary = sorted(list(vocabulary))
        word_to_idx = {word: idx for idx, word in enumerate(vocabulary)}

        # Create document vectors
        vectors = []
        for doc in documents:
            vector = np.zeros(len(vocabulary))
            for word in doc.lower().split():
                if word in word_to_idx:
                    vector[word_to_idx[word]] += 1
            vectors.append(vector)

        return vocabulary, np.array(vectors)

    @staticmethod
    def sklearn_bow(
        documents: List[str],
        max_features: int = None,
        binary: bool = False,
        ngram_range: tuple = (1, 1)
    ) -> tuple:
        """
        Bag of Words using scikit-learn's CountVectorizer.

        Args:
            documents: List of text documents
            max_features: Limit vocabulary size
            binary: Binary counts (presence/absence) vs frequency
            ngram_range: Range of n-grams (1,1) = unigrams only

        Benefits of CountVectorizer:
        - Handles preprocessing (lowercase, tokenization)
        - Limits vocabulary (max_features, min_df, max_df)
        - Supports n-grams
        - Efficient sparse matrix representation

        Returns:
            (vectorizer, document_term_matrix, feature_names)
        """
        vectorizer = CountVectorizer(
            max_features=max_features,
            binary=binary,
            ngram_range=ngram_range
        )

        dtm = vectorizer.fit_transform(documents)
        feature_names = vectorizer.get_feature_names_out()

        return vectorizer, dtm, feature_names

    @staticmethod
    def get_most_common_words(
        documents: List[str],
        n: int = 10
    ) -> List[tuple]:
        """
        Get the most common words across all documents.

        Useful for:
        - Understanding corpus
        - Identifying stop words
        - Feature selection
        """
        all_words = []
        for doc in documents:
            all_words.extend(doc.lower().split())

        return Counter(all_words).most_common(n)

    @staticmethod
    def document_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Compute cosine similarity between two document vectors.

        Cosine similarity = dot(v1, v2) / (||v1|| * ||v2||)

        Range: [-1, 1], but for BoW (non-negative): [0, 1]
        - 0: Completely different
        - 1: Identical

        Benefits:
        - Normalized (handles different document lengths)
        - Widely used in IR and text mining
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)


def demonstrate_bow():
    """
    Demonstrate Bag of Words concepts.
    """
    print("=" * 80)
    print("BAG OF WORDS (BoW) DEMONSTRATION")
    print("=" * 80)

    bow = BagOfWords()

    # Sample documents
    documents = [
        "The cat sat on the mat",
        "The dog sat on the log",
        "Cats and dogs are great pets",
        "The quick brown fox jumps over the lazy dog"
    ]

    print("\nDocuments:")
    for i, doc in enumerate(documents, 1):
        print(f"  {i}. {doc}")

    # Simple BoW
    print("\n" + "=" * 80)
    print("1. SIMPLE BAG OF WORDS")
    print("=" * 80)

    vocab, vectors = bow.simple_bow(documents)
    print(f"\nVocabulary size: {len(vocab)}")
    print(f"Vocabulary (first 10): {vocab[:10]}")

    print("\nDocument-Term Matrix:")
    print(f"Shape: {vectors.shape} (documents × vocabulary)")
    print("\nFirst document vector (truncated):")
    print(f"Words: {vocab[:10]}")
    print(f"Counts: {vectors[0][:10]}")

    # scikit-learn BoW
    print("\n" + "=" * 80)
    print("2. SKLEARN BAG OF WORDS")
    print("=" * 80)

    vectorizer, dtm, features = bow.sklearn_bow(documents)
    print(f"\nVocabulary size: {len(features)}")
    print(f"Document-Term Matrix shape: {dtm.shape}")
    print(
        f"Matrix sparsity: {100 * (1 - dtm.nnz / (dtm.shape[0] * dtm.shape[1])):.2f}%")

    print("\nDocument-Term Matrix (dense):")
    print(f"{'Word':<10}", end='')
    for i in range(len(documents)):
        print(f"Doc{i+1:>2}", end=' ')
    print()
    print("-" * 40)

    dtm_dense = dtm.toarray()
    for i, word in enumerate(features[:15]):  # Show first 15 words
        print(f"{word:<10}", end='')
        for j in range(len(documents)):
            print(f"{dtm_dense[j, i]:>4}", end=' ')
        print()

    # Most common words
    print("\n" + "=" * 80)
    print("3. MOST COMMON WORDS")
    print("=" * 80)

    common_words = bow.get_most_common_words(documents, n=10)
    print("\nMost common words:")
    for word, count in common_words:
        print(f"  {word:<15} {count:>3} occurrences")

    # Document similarity
    print("\n" + "=" * 80)
    print("4. DOCUMENT SIMILARITY")
    print("=" * 80)

    print("\nCosine similarity between documents:")
    for i in range(len(documents)):
        for j in range(i+1, len(documents)):
            sim = bow.document_similarity(dtm_dense[i], dtm_dense[j])
            print(f"Doc {i+1} vs Doc {j+1}: {sim:.4f}")

    # Show similar vs different
    print("\nInterpretation:")
    print("  Doc 1 and Doc 2 have high similarity (both about 'sat on')")
    print("  Doc 4 is quite different (unique words like 'quick', 'brown', 'fox')")

    # Binary vs Frequency
    print("\n" + "=" * 80)
    print("5. BINARY VS FREQUENCY COUNTS")
    print("=" * 80)

    test_doc = ["the the the cat sat"]

    vec_freq, dtm_freq, _ = bow.sklearn_bow(test_doc, binary=False)
    vec_bin, dtm_bin, _ = bow.sklearn_bow(test_doc, binary=True)

    print(f"\nDocument: {test_doc[0]}")
    print("\nFrequency counts:")
    for word, count in zip(vec_freq.get_feature_names_out(), dtm_freq.toarray()[0]):
        print(f"  {word}: {count}")

    print("\nBinary counts:")
    for word, count in zip(vec_bin.get_feature_names_out(), dtm_bin.toarray()[0]):
        print(f"  {word}: {count}")

    print("\nNote: Binary is useful when presence matters more than frequency")


def demonstrate_limitations():
    """
    Demonstrate limitations of Bag of Words.
    """
    print("\n\n" + "=" * 80)
    print("BAG OF WORDS LIMITATIONS")
    print("=" * 80)

    bow = BagOfWords()

    # Word order
    print("\n1. LOSS OF WORD ORDER")
    print("-" * 80)

    docs = [
        "dog bites man",
        "man bites dog"
    ]

    print("Documents with very different meanings:")
    for i, doc in enumerate(docs, 1):
        print(f"  {i}. {doc}")

    _, vectors = bow.simple_bow(docs)
    print("\nBut identical BoW vectors:")
    print(f"  Vector 1: {vectors[0]}")
    print(f"  Vector 2: {vectors[1]}")
    print(f"  Equal: {np.array_equal(vectors[0], vectors[1])}")

    # Context
    print("\n2. LOSS OF CONTEXT")
    print("-" * 80)

    docs = [
        "The bank of the river",
        "Money in the bank"
    ]

    print("'bank' has different meanings:")
    for i, doc in enumerate(docs, 1):
        print(f"  {i}. {doc}")

    print("\nBoW treats 'bank' identically in both contexts")

    # Dimensionality
    print("\n3. HIGH DIMENSIONALITY")
    print("-" * 80)

    # Simulate large corpus
    vocab_sizes = [100, 1000, 10000, 100000]
    print("\nVocabulary size vs dimensions:")
    for size in vocab_sizes:
        print(f"  {size:>6} words → {size:>6} dimensions")

    print("\nWith millions of documents:")
    print("  - Sparse matrices (mostly zeros)")
    print("  - High memory usage")
    print("  - Computational challenges")

    # No semantics
    print("\n4. NO SEMANTIC UNDERSTANDING")
    print("-" * 80)

    docs = [
        "car automobile vehicle",
        "dog puppy canine"
    ]

    print("Semantically related words treated independently:")
    for i, doc in enumerate(docs, 1):
        print(f"  {i}. {doc}")

    _, vectors = bow.simple_bow(docs)
    sim = bow.document_similarity(vectors[0], vectors[1])
    print(f"\nCosine similarity: {sim:.4f}")
    print("(Zero! No shared words despite semantic similarity)")

    print("\n→ These limitations motivate more advanced methods:")
    print("  • TF-IDF (weights important words)")
    print("  • N-grams (captures some word order)")
    print("  • Word embeddings (semantic understanding)")
    print("  • Neural networks (contextual understanding)")


if __name__ == "__main__":
    demonstrate_bow()
    demonstrate_limitations()
