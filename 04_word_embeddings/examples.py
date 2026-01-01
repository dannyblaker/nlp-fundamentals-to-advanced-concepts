"""
Word Embeddings: Word2Vec, GloVe, FastText

Dense vector representations that capture semantic relationships.

Key Concepts:
- Word2Vec (CBOW and Skip-gram)
- GloVe (Global Vectors)
- FastText (with subword information)
- Pre-trained embeddings
- Semantic similarity and analogies
"""

import numpy as np
from gensim.models import Word2Vec, FastText
from gensim.models.keyedvectors import KeyedVectors
import gensim.downloader as api
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


class WordEmbeddingsDemo:
    """
    Demonstrate word embedding concepts and usage.
    """

    @staticmethod
    def train_word2vec(sentences, vector_size=100, window=5, min_count=1, sg=0):
        """
        Train Word2Vec model.

        Args:
            sentences: List of tokenized sentences
            vector_size: Dimensionality of word vectors
            window: Context window size
            min_count: Minimum word frequency
            sg: 0=CBOW, 1=Skip-gram

        Benefits:
        - Captures semantic relationships
        - Dense, low-dimensional vectors
        - Can compute similarity and analogies

        Shortcomings:
        - Static embeddings (one vector per word)
        - No handling of polysemy (multiple meanings)
        - OOV (out-of-vocabulary) issues
        """
        model = Word2Vec(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=sg,
            workers=4
        )
        return model

    @staticmethod
    def demonstrate_similarity(model):
        """
        Demonstrate word similarity.
        """
        print("\nWord Similarity Examples:")
        print("-" * 60)

        test_words = ['king', 'queen', 'man', 'woman', 'computer', 'phone']

        for word in test_words:
            try:
                similar = model.wv.most_similar(word, topn=5)
                print(f"\n{word}:")
                for similar_word, score in similar:
                    print(f"  {similar_word:<15} {score:.4f}")
            except KeyError:
                print(f"\n{word}: Not in vocabulary")

    @staticmethod
    def demonstrate_analogies(model):
        """
        Demonstrate word analogies: A is to B as C is to D.

        Famous example: king - man + woman ≈ queen
        """
        print("\nWord Analogies:")
        print("-" * 60)

        analogies = [
            ('king', 'man', 'woman'),  # king - man + woman = ?
            ('paris', 'france', 'london'),  # paris - france + london = ?
            ('good', 'better', 'bad'),  # good - better + bad = ?
        ]

        for word1, word2, word3 in analogies:
            try:
                result = model.wv.most_similar(
                    positive=[word1, word3],
                    negative=[word2],
                    topn=3
                )
                print(f"\n{word1} - {word2} + {word3} = ?")
                for word, score in result:
                    print(f"  {word:<15} {score:.4f}")
            except KeyError as e:
                print(
                    f"\n{word1} - {word2} + {word3} = ? [Word not in vocabulary: {e}]")

    @staticmethod
    def visualize_embeddings(model, words, filename='embeddings_2d.png'):
        """
        Visualize word embeddings in 2D using PCA.
        """
        # Get vectors for words
        vectors = []
        labels = []

        for word in words:
            try:
                vectors.append(model.wv[word])
                labels.append(word)
            except KeyError:
                pass

        if len(vectors) < 2:
            print("Not enough words in vocabulary for visualization")
            return

        # Reduce to 2D
        pca = PCA(n_components=2)
        vectors_2d = pca.fit_transform(vectors)

        # Plot
        plt.figure(figsize=(12, 8))
        plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1])

        for i, label in enumerate(labels):
            plt.annotate(label, xy=(vectors_2d[i, 0], vectors_2d[i, 1]))

        plt.title("Word Embeddings Visualization (2D PCA)")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(filename)
        print(f"\nVisualization saved to {filename}")


def demonstrate_word2vec():
    """
    Demonstrate Word2Vec training and usage.
    """
    print("=" * 80)
    print("WORD2VEC DEMONSTRATION")
    print("=" * 80)

    # Create training corpus
    sentences = [
        ['the', 'cat', 'sat', 'on', 'the', 'mat'],
        ['the', 'dog', 'sat', 'on', 'the', 'log'],
        ['cats', 'and', 'dogs', 'are', 'animals'],
        ['the', 'cat', 'is', 'an', 'animal'],
        ['python', 'is', 'a', 'programming', 'language'],
        ['machine', 'learning', 'uses', 'python'],
        ['deep', 'learning', 'is', 'a', 'subset', 'of', 'machine', 'learning'],
        ['neural', 'networks', 'are', 'used', 'in', 'deep', 'learning']
    ]

    print("\nTraining corpus:")
    for i, sent in enumerate(sentences[:5], 1):
        print(f"  {i}. {' '.join(sent)}")
    print(f"  ... ({len(sentences)} total sentences)")

    # Train CBOW
    print("\n" + "=" * 80)
    print("1. TRAINING WORD2VEC (CBOW)")
    print("=" * 80)

    print("\nCBOW: Predicts target word from context")
    print("Example: [the, cat, ?, on, the] → 'sat'")

    demo = WordEmbeddingsDemo()
    model_cbow = demo.train_word2vec(sentences, vector_size=50, window=2, sg=0)

    print(f"\nVocabulary size: {len(model_cbow.wv)}")
    print(f"Vector dimensions: {model_cbow.wv.vector_size}")

    # Show a vector
    word = 'cat'
    if word in model_cbow.wv:
        vector = model_cbow.wv[word]
        print(f"\nVector for '{word}' (first 10 dimensions):")
        print(vector[:10])

    # Train Skip-gram
    print("\n" + "=" * 80)
    print("2. TRAINING WORD2VEC (SKIP-GRAM)")
    print("=" * 80)

    print("\nSkip-gram: Predicts context from target word")
    print("Example: 'sat' → [the, cat, on, the]")

    model_sg = demo.train_word2vec(sentences, vector_size=50, window=2, sg=1)
    print(f"\nVocabulary size: {len(model_sg.wv)}")

    # Note: With such small corpus, results won't be meaningful
    print("\nNote: This corpus is too small for meaningful embeddings.")
    print("      In practice, train on millions of sentences!")


def demonstrate_pretrained():
    """
    Demonstrate using pre-trained embeddings.
    """
    print("\n\n" + "=" * 80)
    print("PRE-TRAINED EMBEDDINGS")
    print("=" * 80)

    print("\nLoading pre-trained GloVe embeddings (this may take a moment)...")
    print("Model: glove-wiki-gigaword-50 (50-dimensional)")

    try:
        # Load small pre-trained model
        model = api.load('glove-wiki-gigaword-50')

        print(f"\nVocabulary size: {len(model):,} words")
        print(f"Vector dimensions: {model.vector_size}")

        # Similarity
        print("\n" + "=" * 80)
        print("WORD SIMILARITY")
        print("=" * 80)

        word = 'king'
        similar_words = model.most_similar(word, topn=10)
        print(f"\nWords most similar to '{word}':")
        for word, score in similar_words:
            print(f"  {word:<15} {score:.4f}")

        # Analogies
        print("\n" + "=" * 80)
        print("WORD ANALOGIES")
        print("=" * 80)

        print("\nFamous example: king - man + woman = ?")
        result = model.most_similar(
            positive=['king', 'woman'], negative=['man'], topn=5)
        for word, score in result:
            print(f"  {word:<15} {score:.4f}")

        print("\nCapital-Country: paris - france + germany = ?")
        result = model.most_similar(
            positive=['paris', 'germany'], negative=['france'], topn=5)
        for word, score in result:
            print(f"  {word:<15} {score:.4f}")

        print("\nComparative: good - better + bad = ?")
        result = model.most_similar(
            positive=['good', 'bad'], negative=['better'], topn=5)
        for word, score in result:
            print(f"  {word:<15} {score:.4f}")

        # Similarity scores
        print("\n" + "=" * 80)
        print("SEMANTIC SIMILARITY SCORES")
        print("=" * 80)

        pairs = [
            ('cat', 'dog'),
            ('cat', 'feline'),
            ('car', 'automobile'),
            ('king', 'queen'),
            ('man', 'woman'),
            ('computer', 'laptop'),
            ('happy', 'sad'),
            ('good', 'bad'),
            ('python', 'snake'),
            ('python', 'programming'),
        ]

        print("\nSimilarity scores (0-1, higher = more similar):")
        for word1, word2 in pairs:
            try:
                similarity = model.similarity(word1, word2)
                print(f"  {word1:<12} - {word2:<12} : {similarity:.4f}")
            except KeyError:
                print(f"  {word1:<12} - {word2:<12} : Not in vocabulary")

        # Doesn't match
        print("\n" + "=" * 80)
        print("FINDING THE ODD ONE OUT")
        print("=" * 80)

        word_lists = [
            ['breakfast', 'lunch', 'dinner', 'car'],
            ['cat', 'dog', 'bird', 'table'],
            ['happy', 'joyful', 'cheerful', 'sad'],
        ]

        for words in word_lists:
            try:
                odd_one = model.doesnt_match(words)
                print(f"\n{words}")
                print(f"  Odd one out: {odd_one}")
            except KeyError:
                print(f"\n{words}")
                print(f"  Could not compute (word not in vocabulary)")

    except Exception as e:
        print(f"\nCould not load pre-trained embeddings: {e}")
        print("This requires internet connection and downloads ~70MB")


def compare_embeddings():
    """
    Compare different embedding approaches.
    """
    print("\n\n" + "=" * 80)
    print("COMPARING EMBEDDING APPROACHES")
    print("=" * 80)

    comparison = """
┌────────────────────────────────────────────────────────────────────────────┐
│ WORD2VEC                                                                   │
├────────────────────────────────────────────────────────────────────────────┤
│ Architecture: Neural network (CBOW or Skip-gram)                          │
│ Training: Predicts words from context (or vice versa)                     │
│                                                                            │
│ CBOW (Continuous Bag of Words):                                           │
│   ✓ Faster training                                                        │
│   ✓ Better for frequent words                                             │
│   ⚠ Less accurate for rare words                                          │
│                                                                            │
│ Skip-gram:                                                                 │
│   ✓ Better for rare words                                                  │
│   ✓ Works well with small training data                                    │
│   ⚠ Slower training                                                        │
│                                                                            │
│ Overall:                                                                   │
│   ✓ Fast training                                                          │
│   ✓ Memory efficient                                                       │
│   ⚠ No subword information (OOV issues)                                    │
│   ⚠ Static embeddings (no context)                                         │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ GLOVE (Global Vectors)                                                     │
├────────────────────────────────────────────────────────────────────────────┤
│ Architecture: Matrix factorization                                        │
│ Training: Co-occurrence matrix factorization                               │
│                                                                            │
│   ✓ Uses global corpus statistics                                          │
│   ✓ Fast training                                                          │
│   ✓ Good performance on word similarity                                    │
│   ✓ Pre-trained models widely available                                    │
│   ⚠ No subword information                                                 │
│   ⚠ Static embeddings                                                      │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ FASTTEXT                                                                   │
├────────────────────────────────────────────────────────────────────────────┤
│ Architecture: Extension of Word2Vec with subword information              │
│ Training: Like Word2Vec but uses character n-grams                         │
│                                                                            │
│   ✓ Handles OOV words (using subword information)                          │
│   ✓ Good for morphologically rich languages                                │
│   ✓ Works with misspellings                                                │
│   ⚠ Larger model size                                                      │
│   ⚠ Slower than Word2Vec                                                   │
│   ⚠ Still static embeddings                                                │
│                                                                            │
│ Example:                                                                   │
│   Word: "running"                                                          │
│   Subwords: "<ru", "run", "unn", "nni", "nin", "ing", "ng>"               │
│   Vector = average of subword vectors                                      │
│   → Can generate vectors for unseen words!                                 │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ COMPARISON SUMMARY                                                         │
├────────────────────────────────────────────────────────────────────────────┤
│                Word2Vec    GloVe        FastText     Transformers          │
│ Speed          ⚡⚡⚡       ⚡⚡⚡        ⚡⚡          ⚡                      │
│ OOV Handling   ❌          ❌           ✅           ✅                     │
│ Contextual     ❌          ❌           ❌           ✅                     │
│ Model Size     Small       Small        Medium       Very Large            │
│ Training Data  Medium      Medium       Medium       Very Large            │
│                                                                            │
│ Use When:                                                                  │
│ • Word2Vec: Fast training, standard tasks                                  │
│ • GloVe: Word similarity, pre-trained models                               │
│ • FastText: Morphologically rich languages, OOV words                      │
│ • Transformers: State-of-the-art, large datasets, context matters          │
└────────────────────────────────────────────────────────────────────────────┘
    """

    print(comparison)


def main():
    """
    Run all word embedding demonstrations.
    """
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + " " * 22 + "WORD EMBEDDINGS EXAMPLES" + " " * 32 + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)

    demonstrate_word2vec()
    demonstrate_pretrained()
    compare_embeddings()

    print("\n\n" + "=" * 80)
    print("KEY TAKEAWAYS")
    print("=" * 80)

    print("""
✓ Word embeddings represent words as dense vectors that capture semantic meaning
✓ Similar words have similar vectors (measured by cosine similarity)
✓ Supports semantic operations: king - man + woman ≈ queen
✓ Pre-trained embeddings save time and work well for many tasks
✓ FastText handles unknown words better than Word2Vec/GloVe
✓ Transformers (BERT, GPT) provide contextual embeddings (next modules!)

→ Proceed to 05_neural_methods for deep learning approaches
    """)


if __name__ == "__main__":
    main()
