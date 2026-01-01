"""
TF-IDF (Term Frequency-Inverse Document Frequency)

An improvement over Bag of Words that weights words by their importance.

Key Concepts:
- Term Frequency (TF): How often a word appears in a document
- Inverse Document Frequency (IDF): How rare a word is across documents
- TF-IDF = TF × IDF
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List
import math


class TFIDF:
    """
    TF-IDF implementation and demonstrations.
    """

    @staticmethod
    def compute_tf(document: str) -> dict:
        """
        Compute Term Frequency.

        TF(term, doc) = (count of term in doc) / (total terms in doc)
        """
        words = document.lower().split()
        tf = {}
        total_words = len(words)

        for word in words:
            tf[word] = tf.get(word, 0) + 1

        # Normalize by document length
        for word in tf:
            tf[word] = tf[word] / total_words

        return tf

    @staticmethod
    def compute_idf(documents: List[str]) -> dict:
        """
        Compute Inverse Document Frequency.

        IDF(term) = log(total_docs / docs_containing_term)

        Intuition: Rare words have higher IDF
        """
        idf = {}
        total_docs = len(documents)

        # Count document frequency for each word
        for doc in documents:
            words = set(doc.lower().split())
            for word in words:
                idf[word] = idf.get(word, 0) + 1

        # Compute IDF
        for word in idf:
            idf[word] = math.log(total_docs / idf[word])

        return idf

    @staticmethod
    def compute_tfidf_simple(documents: List[str]) -> tuple:
        """
        Simple TF-IDF implementation from scratch.

        Benefits:
        - Weights important words higher
        - Downweights common words (like stop words)
        - More discriminative than BoW

        Shortcomings:
        - Still no word order
        - Still no semantics
        - Assumes rare words are more important (not always true!)

        Returns:
            (vocabulary, tfidf_matrix, idf_scores)
        """
        # Compute IDF first (needs all documents)
        idf = TFIDF.compute_idf(documents)

        # Build vocabulary
        vocabulary = sorted(list(idf.keys()))
        word_to_idx = {word: idx for idx, word in enumerate(vocabulary)}

        # Compute TF-IDF for each document
        tfidf_matrix = []
        for doc in documents:
            tf = TFIDF.compute_tf(doc)
            vector = np.zeros(len(vocabulary))

            for word, tf_score in tf.items():
                if word in word_to_idx:
                    idx = word_to_idx[word]
                    vector[idx] = tf_score * idf[word]

            tfidf_matrix.append(vector)

        return vocabulary, np.array(tfidf_matrix), idf

    @staticmethod
    def sklearn_tfidf(
        documents: List[str],
        max_features: int = None,
        ngram_range: tuple = (1, 1),
        use_idf: bool = True
    ) -> tuple:
        """
        TF-IDF using scikit-learn.

        Args:
            documents: List of text documents
            max_features: Limit vocabulary size
            ngram_range: Range of n-grams
            use_idf: If False, returns TF only

        Returns:
            (vectorizer, tfidf_matrix, feature_names)
        """
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            use_idf=use_idf
        )

        tfidf_matrix = vectorizer.fit_transform(documents)
        feature_names = vectorizer.get_feature_names_out()

        return vectorizer, tfidf_matrix, feature_names


def demonstrate_tfidf():
    """
    Demonstrate TF-IDF concepts.
    """
    print("=" * 80)
    print("TF-IDF DEMONSTRATION")
    print("=" * 80)

    tfidf = TFIDF()

    # Sample documents
    documents = [
        "the cat sat on the mat",
        "the dog sat on the log",
        "cats and dogs are pets",
        "python is a programming language used for machine learning"
    ]

    print("\nDocuments:")
    for i, doc in enumerate(documents, 1):
        print(f"  {i}. {doc}")

    # Show TF and IDF separately
    print("\n" + "=" * 80)
    print("1. TERM FREQUENCY (TF)")
    print("=" * 80)

    doc_example = documents[0]
    tf = tfidf.compute_tf(doc_example)
    print(f"\nDocument: '{doc_example}'")
    print("\nTerm Frequencies:")
    for word, score in sorted(tf.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {word:<15} {score:.4f}")

    # IDF
    print("\n" + "=" * 80)
    print("2. INVERSE DOCUMENT FREQUENCY (IDF)")
    print("=" * 80)

    idf_scores = tfidf.compute_idf(documents)
    print("\nIDF Scores (higher = more rare/important):")
    for word, score in sorted(idf_scores.items(), key=lambda x: x[1], reverse=True)[:15]:
        print(f"  {word:<15} {score:.4f}")

    print("\nObservation:")
    print("  - 'the' has low IDF (appears in many documents)")
    print("  - 'python', 'programming' have high IDF (rare, specific)")

    # TF-IDF combined
    print("\n" + "=" * 80)
    print("3. TF-IDF COMBINED")
    print("=" * 80)

    vocab, tfidf_matrix, _ = tfidf.compute_tfidf_simple(documents)

    print("\nTF-IDF Matrix shape:", tfidf_matrix.shape)

    # Show TF-IDF scores for each document
    for doc_idx, doc in enumerate(documents):
        print(f"\nDocument {doc_idx + 1}: '{doc}'")
        print("Top TF-IDF terms:")

        scores = tfidf_matrix[doc_idx]
        top_indices = np.argsort(scores)[::-1][:5]

        for idx in top_indices:
            if scores[idx] > 0:
                print(f"  {vocab[idx]:<15} {scores[idx]:.4f}")

    # Comparison with BoW
    print("\n" + "=" * 80)
    print("4. TF-IDF VS BAG OF WORDS")
    print("=" * 80)

    from sklearn.feature_extraction.text import CountVectorizer

    # BoW
    bow_vec = CountVectorizer()
    bow_matrix = bow_vec.fit_transform(documents).toarray()

    # TF-IDF
    tfidf_vec, tfidf_sklearn, _ = tfidf.sklearn_tfidf(documents)
    tfidf_sklearn = tfidf_sklearn.toarray()

    doc_idx = 3  # "python is a programming language..."
    print(f"\nDocument: '{documents[doc_idx]}'")

    print("\nTop words by BoW (raw counts):")
    bow_scores = bow_matrix[doc_idx]
    bow_features = bow_vec.get_feature_names_out()
    top_bow = np.argsort(bow_scores)[::-1][:5]
    for idx in top_bow:
        if bow_scores[idx] > 0:
            print(f"  {bow_features[idx]:<15} {bow_scores[idx]:.0f}")

    print("\nTop words by TF-IDF (importance):")
    tfidf_scores = tfidf_sklearn[doc_idx]
    tfidf_features = tfidf_vec.get_feature_names_out()
    top_tfidf = np.argsort(tfidf_scores)[::-1][:5]
    for idx in top_tfidf:
        if tfidf_scores[idx] > 0:
            print(f"  {tfidf_features[idx]:<15} {tfidf_scores[idx]:.4f}")

    print("\nKey Difference:")
    print("  TF-IDF emphasizes rare, discriminative words")
    print("  BoW treats all words equally")


def demonstrate_applications():
    """
    Demonstrate TF-IDF applications.
    """
    print("\n\n" + "=" * 80)
    print("TF-IDF APPLICATIONS")
    print("=" * 80)

    # Document Search/Retrieval
    print("\n1. DOCUMENT SEARCH")
    print("-" * 80)

    documents = [
        "Machine learning is a subset of artificial intelligence",
        "Deep learning uses neural networks with many layers",
        "Natural language processing deals with text and speech",
        "Python is a popular programming language for data science",
        "Statistics and probability are fundamental to machine learning"
    ]

    query = "machine learning algorithms"

    # Add query to documents for vectorization
    all_docs = documents + [query]

    tfidf_vec = TfidfVectorizer()
    tfidf_matrix = tfidf_vec.fit_transform(all_docs)

    # Query vector is the last one
    query_vec = tfidf_matrix[-1]
    doc_vecs = tfidf_matrix[:-1]

    # Compute similarity
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity(query_vec, doc_vecs)[0]

    print(f"\nQuery: '{query}'")
    print("\nDocument relevance scores:")
    ranked = sorted(enumerate(similarities), key=lambda x: x[1], reverse=True)
    for idx, score in ranked:
        print(f"  {score:.4f} - {documents[idx][:60]}...")

    # Keyword Extraction
    print("\n\n2. KEYWORD EXTRACTION")
    print("-" * 80)

    document = [
        "Python is an interpreted high-level programming language. "
        "Python's design philosophy emphasizes code readability. "
        "Python is dynamically typed and garbage-collected. "
        "It supports multiple programming paradigms including procedural, "
        "object-oriented, and functional programming."
    ]

    tfidf_vec = TfidfVectorizer(max_features=10, stop_words='english')
    tfidf_matrix = tfidf_vec.fit_transform(document)

    print("\nDocument keywords (by TF-IDF):")
    features = tfidf_vec.get_feature_names_out()
    scores = tfidf_matrix.toarray()[0]

    for word, score in sorted(zip(features, scores), key=lambda x: x[1], reverse=True):
        print(f"  {word:<20} {score:.4f}")


if __name__ == "__main__":
    demonstrate_tfidf()
    demonstrate_applications()
