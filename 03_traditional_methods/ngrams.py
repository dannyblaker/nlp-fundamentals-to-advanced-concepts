"""
N-grams

Capturing sequential information by considering sequences of n words.

Key Concepts:
- Unigrams (1-gram): Single words
- Bigrams (2-gram): Pairs of consecutive words
- Trigrams (3-gram): Triples of consecutive words
- Language modeling
"""

from collections import Counter, defaultdict
from typing import List, Tuple, Dict
import random


class NGrams:
    """
    N-gram implementation and language modeling.
    """

    @staticmethod
    def generate_ngrams(text: str, n: int = 2) -> List[Tuple[str]]:
        """
        Generate n-grams from text.

        Benefits:
        - Captures some word order (unlike BoW)
        - Useful for language modeling
        - Can capture phrases ("New York", "machine learning")

        Shortcomings:
        - Exponential vocabulary growth with n
        - Data sparsity for higher n
        - Fixed context window

        Example:
        - text = "the cat sat"
        - bigrams = [('the', 'cat'), ('cat', 'sat')]
        """
        words = text.lower().split()
        ngrams = []

        for i in range(len(words) - n + 1):
            ngram = tuple(words[i:i+n])
            ngrams.append(ngram)

        return ngrams

    @staticmethod
    def count_ngrams(text: str, n: int = 2) -> Dict[Tuple[str], int]:
        """
        Count n-gram frequencies.
        """
        ngrams = NGrams.generate_ngrams(text, n)
        return Counter(ngrams)

    @staticmethod
    def ngram_probability(ngrams: List[Tuple[str]], n: int = 2) -> Dict[Tuple[str], float]:
        """
        Compute n-gram probabilities.

        P(w_n | w_1, ..., w_{n-1}) = count(w_1, ..., w_n) / count(w_1, ..., w_{n-1})

        This is the foundation of n-gram language models.
        """
        counts = Counter(ngrams)

        if n == 1:
            total = sum(counts.values())
            return {ng: count / total for ng, count in counts.items()}

        # Count (n-1)-grams for conditioning
        context_counts = Counter(ng[:-1] for ng in ngrams)

        probabilities = {}
        for ngram, count in counts.items():
            context = ngram[:-1]
            probabilities[ngram] = count / context_counts[context]

        return probabilities


class NgramLanguageModel:
    """
    Simple n-gram language model for text generation.
    """

    def __init__(self, n: int = 2):
        """
        Initialize n-gram language model.

        Args:
            n: Order of n-gram (2 = bigram, 3 = trigram)
        """
        self.n = n
        self.ngram_counts = Counter()
        self.context_counts = Counter()

    def train(self, text: str):
        """
        Train the language model on text.
        """
        words = text.lower().split()

        # Add start and end tokens
        words = ['<START>'] * (self.n - 1) + words + ['<END>']

        # Count n-grams
        for i in range(len(words) - self.n + 1):
            ngram = tuple(words[i:i+self.n])
            context = ngram[:-1]

            self.ngram_counts[ngram] += 1
            self.context_counts[context] += 1

    def predict_next(self, context: Tuple[str]) -> Dict[str, float]:
        """
        Predict next word given context.

        Returns:
            Dictionary of {word: probability}
        """
        if len(context) != self.n - 1:
            raise ValueError(f"Context must have {self.n - 1} words")

        # Find all n-grams starting with this context
        candidates = {}
        for ngram, count in self.ngram_counts.items():
            if ngram[:-1] == context:
                word = ngram[-1]
                prob = count / self.context_counts[context]
                candidates[word] = prob

        return candidates

    def generate(self, seed: str = None, length: int = 20) -> str:
        """
        Generate text using the language model.

        Args:
            seed: Starting words (will use <START> if None)
            length: Number of words to generate

        Returns:
            Generated text
        """
        if seed is None:
            words = ['<START>'] * (self.n - 1)
        else:
            words = seed.lower().split()

        for _ in range(length):
            context = tuple(words[-(self.n-1):])
            candidates = self.predict_next(context)

            if not candidates or '<END>' in candidates:
                break

            # Sample next word based on probabilities
            next_word = random.choices(
                list(candidates.keys()),
                weights=list(candidates.values())
            )[0]

            if next_word == '<END>':
                break

            words.append(next_word)

        # Remove start tokens
        generated = [w for w in words if w != '<START>']
        return ' '.join(generated)


def demonstrate_ngrams():
    """
    Demonstrate n-gram concepts.
    """
    print("=" * 80)
    print("N-GRAMS DEMONSTRATION")
    print("=" * 80)

    ngrams_obj = NGrams()

    # Generate n-grams
    print("\n1. GENERATING N-GRAMS")
    print("-" * 80)

    text = "the quick brown fox jumps over the lazy dog"
    print(f"Text: '{text}'")

    unigrams = ngrams_obj.generate_ngrams(text, n=1)
    bigrams = ngrams_obj.generate_ngrams(text, n=2)
    trigrams = ngrams_obj.generate_ngrams(text, n=3)

    print(f"\nUnigrams (1-gram): {unigrams}")
    print(f"\nBigrams (2-gram): {bigrams[:5]}...")
    print(f"\nTrigrams (3-gram): {trigrams[:5]}...")

    # Vocabulary size growth
    print("\n2. VOCABULARY SIZE GROWTH")
    print("-" * 80)

    print("\nWith 10,000 unique words:")
    for n in [1, 2, 3, 4]:
        potential_size = 10000 ** n
        print(f"  {n}-grams: {potential_size:>20,} potential combinations")

    print("\n⚠️  Curse of dimensionality!")
    print("    - Higher n = more context but sparser data")
    print("    - Typically use n ≤ 3 in practice")

    # N-gram counts
    print("\n3. N-GRAM FREQUENCIES")
    print("-" * 80)

    corpus = """
    the cat sat on the mat. the dog sat on the log.
    the cat and the dog are friends. they sat together.
    """

    bigram_counts = ngrams_obj.count_ngrams(corpus, n=2)
    print("\nMost common bigrams:")
    for ngram, count in bigram_counts.most_common(10):
        print(f"  {' '.join(ngram):<20} {count:>3}")

    # N-gram probabilities
    print("\n4. N-GRAM PROBABILITIES")
    print("-" * 80)

    bigrams_list = ngrams_obj.generate_ngrams(corpus, n=2)
    probs = ngrams_obj.ngram_probability(bigrams_list, n=2)

    print("\nBigram probabilities P(word2 | word1):")
    for ngram, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {' '.join(ngram):<20} {prob:.4f}")

    # Language modeling
    print("\n5. LANGUAGE MODELING")
    print("-" * 80)

    # Train on a small corpus
    training_text = """
    the cat sat on the mat. the cat is happy.
    the dog ran in the park. the dog is playful.
    cats and dogs are pets. pets are wonderful.
    """

    lm = NgramLanguageModel(n=2)
    lm.train(training_text)

    print("\nTrained bigram language model")
    print("\nPredicting next word after 'the':")
    predictions = lm.predict_next(('the',))
    for word, prob in sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  {word:<15} {prob:.4f}")

    print("\nPredicting next word after 'the cat':")
    predictions = lm.predict_next(('cat',))
    for word, prob in sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  {word:<15} {prob:.4f}")

    # Text generation
    print("\n6. TEXT GENERATION")
    print("-" * 80)

    print("\nGenerating text with bigram model:")
    for i in range(3):
        generated = lm.generate(length=15)
        print(f"  {i+1}. {generated}")

    print("\nNote: Simple n-gram models generate somewhat coherent text")
    print("      but lack long-range dependencies and semantics.")


def demonstrate_sklearn_ngrams():
    """
    Demonstrate n-grams with scikit-learn.
    """
    print("\n\n" + "=" * 80)
    print("N-GRAMS WITH SKLEARN")
    print("=" * 80)

    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    documents = [
        "the cat sat on the mat",
        "the dog sat on the log",
        "cats and dogs are great pets"
    ]

    # Unigrams only
    print("\n1. UNIGRAMS ONLY")
    print("-" * 80)
    vec = CountVectorizer(ngram_range=(1, 1))
    X = vec.fit_transform(documents)
    print(f"Features: {vec.get_feature_names_out()}")
    print(f"Vocabulary size: {len(vec.vocabulary_)}")

    # Bigrams only
    print("\n2. BIGRAMS ONLY")
    print("-" * 80)
    vec = CountVectorizer(ngram_range=(2, 2))
    X = vec.fit_transform(documents)
    print(f"Features: {vec.get_feature_names_out()}")
    print(f"Vocabulary size: {len(vec.vocabulary_)}")

    # Unigrams + Bigrams
    print("\n3. UNIGRAMS + BIGRAMS")
    print("-" * 80)
    vec = CountVectorizer(ngram_range=(1, 2))
    X = vec.fit_transform(documents)
    print(f"Features (first 20): {vec.get_feature_names_out()[:20]}")
    print(f"Vocabulary size: {len(vec.vocabulary_)}")

    # TF-IDF with bigrams
    print("\n4. TF-IDF WITH BIGRAMS")
    print("-" * 80)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15)
    X = vec.fit_transform(documents)

    print("\nTop features per document:")
    for i, doc in enumerate(documents):
        print(f"\nDoc {i+1}: '{doc}'")
        scores = X[i].toarray()[0]
        top_indices = scores.argsort()[::-1][:5]
        for idx in top_indices:
            if scores[idx] > 0:
                print(
                    f"  {vec.get_feature_names_out()[idx]:<20} {scores[idx]:.4f}")


if __name__ == "__main__":
    demonstrate_ngrams()
    demonstrate_sklearn_ngrams()
