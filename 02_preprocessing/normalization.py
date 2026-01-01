"""
Text Normalization

Techniques for standardizing text to reduce vocabulary and improve consistency.

Key Concepts:
- Lowercasing
- Stemming (Porter, Snowball)
- Lemmatization (WordNet, spaCy)
- Stop word removal
- Comparison of approaches
"""

import nltk
from nltk.stem import PorterStemmer, SnowballStemmer, LancasterStemmer
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords, wordnet
from nltk import pos_tag, word_tokenize
import spacy
from typing import List, Tuple, Set


class TextNormalizer:
    """
    Text normalization techniques for NLP.
    """

    def __init__(self):
        """Initialize normalizers."""
        # Download required NLTK data
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)

        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet', quiet=True)

        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger', quiet=True)

        # Initialize stemmers
        self.porter = PorterStemmer()
        self.snowball = SnowballStemmer('english')
        self.lancaster = LancasterStemmer()

        # Initialize lemmatizer
        self.lemmatizer = WordNetLemmatizer()

        # Load spaCy
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except OSError:
            print(
                "spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            self.nlp = None

        # Stop words
        self.stop_words = set(stopwords.words('english'))

    # === Stemming ===

    def stem_porter(self, text: str) -> List[str]:
        """
        Porter Stemmer: Most common, not too aggressive.

        Benefits:
        - Reduces vocabulary size
        - Groups related words
        - Fast

        Shortcomings:
        - Not actual words (e.g., "runner" → "runner", "running" → "run")
        - Can be too aggressive or too conservative
        - Language-specific

        Example:
        - "running", "runs", "ran" → "run"
        """
        words = word_tokenize(text)
        return [self.porter.stem(word) for word in words]

    def stem_snowball(self, text: str) -> List[str]:
        """
        Snowball Stemmer: Improved Porter stemmer.

        Benefits:
        - More aggressive than Porter
        - Supports multiple languages
        - Better for some applications

        Often preferred over Porter in practice.
        """
        words = word_tokenize(text)
        return [self.snowball.stem(word) for word in words]

    def stem_lancaster(self, text: str) -> List[str]:
        """
        Lancaster Stemmer: Most aggressive.

        Shortcomings:
        - Can over-stem (lose meaning)
        - Example: "maximum" → "maxim"

        Use with caution!
        """
        words = word_tokenize(text)
        return [self.lancaster.stem(word) for word in words]

    # === Lemmatization ===

    @staticmethod
    def get_wordnet_pos(treebank_tag: str) -> str:
        """
        Convert Penn Treebank tag to WordNet POS tag.

        This improves lemmatization accuracy.
        """
        if treebank_tag.startswith('J'):
            return wordnet.ADJ
        elif treebank_tag.startswith('V'):
            return wordnet.VERB
        elif treebank_tag.startswith('N'):
            return wordnet.NOUN
        elif treebank_tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN  # Default

    def lemmatize_simple(self, text: str) -> List[str]:
        """
        Simple lemmatization (without POS tags).

        Benefits:
        - Returns actual words (unlike stemming)
        - Uses linguistic knowledge (WordNet)

        Shortcomings:
        - Slower than stemming
        - Requires POS tags for best results

        Example:
        - "better" → "good"
        - "running" → "running" (without POS, assumes noun!)
        """
        words = word_tokenize(text)
        return [self.lemmatizer.lemmatize(word) for word in words]

    def lemmatize_with_pos(self, text: str) -> List[str]:
        """
        Lemmatization with POS tagging for better accuracy.

        This is the RECOMMENDED approach for lemmatization.

        Example:
        - "running" (verb) → "run"
        - "running" (noun) → "running"
        """
        words = word_tokenize(text)
        pos_tags = pos_tag(words)

        lemmas = []
        for word, tag in pos_tags:
            wordnet_pos = self.get_wordnet_pos(tag)
            lemmas.append(self.lemmatizer.lemmatize(word, pos=wordnet_pos))

        return lemmas

    def lemmatize_spacy(self, text: str) -> List[str]:
        """
        spaCy lemmatization.

        Benefits:
        - Fast (Cython)
        - Accurate
        - Part of full pipeline
        - Better handling of exceptions

        Often the best choice for production.
        """
        if self.nlp is None:
            return []
        doc = self.nlp(text)
        return [token.lemma_ for token in doc]

    # === Stop Word Removal ===

    def remove_stopwords(self, text: str, custom_stopwords: Set[str] = None) -> List[str]:
        """
        Remove stop words (common words with little semantic value).

        Benefits:
        - Reduces dimensionality
        - Focuses on content words
        - Improves some tasks (e.g., topic modeling)

        Shortcomings:
        - Can lose important information
        - Context-dependent: "not" is stop word but crucial for sentiment
        - Domain-specific: "system" might be stop word in tech docs

        Common stop words: the, is, at, which, on, etc.
        """
        words = word_tokenize(text.lower())
        stopwords_to_use = self.stop_words

        if custom_stopwords:
            stopwords_to_use = stopwords_to_use.union(custom_stopwords)

        return [word for word in words if word not in stopwords_to_use]

    def get_stopwords(self) -> Set[str]:
        """Get the set of stop words."""
        return self.stop_words

    # === Complete Normalization Pipeline ===

    def normalize(
        self,
        text: str,
        lowercase: bool = True,
        method: str = 'lemma',  # 'stem' or 'lemma'
        remove_stops: bool = False,
        custom_stopwords: Set[str] = None
    ) -> List[str]:
        """
        Complete normalization pipeline.

        Args:
            text: Input text
            lowercase: Convert to lowercase
            method: 'stem' (Porter) or 'lemma' (with POS)
            remove_stops: Remove stop words
            custom_stopwords: Additional stop words

        Returns:
            List of normalized tokens
        """
        if lowercase:
            text = text.lower()

        if method == 'stem':
            tokens = self.stem_porter(text)
        elif method == 'lemma':
            tokens = self.lemmatize_with_pos(text)
        else:
            tokens = word_tokenize(text)

        if remove_stops:
            stopwords_set = self.stop_words
            if custom_stopwords:
                stopwords_set = stopwords_set.union(custom_stopwords)
            tokens = [t for t in tokens if t.lower() not in stopwords_set]

        return tokens


def compare_normalization():
    """
    Compare different normalization techniques.
    """
    print("=" * 80)
    print("NORMALIZATION COMPARISON")
    print("=" * 80)

    normalizer = TextNormalizer()

    # Stemming vs Lemmatization
    print("\n1. STEMMING VS LEMMATIZATION")
    print("-" * 80)

    sentences = [
        "The runners were running and had run for miles",
        "He was eating and has eaten several times",
        "The cats are better than the dogs"
    ]

    for sent in sentences:
        print(f"\nOriginal: {sent}")
        print(f"Porter:   {' '.join(normalizer.stem_porter(sent))}")
        print(f"Snowball: {' '.join(normalizer.stem_snowball(sent))}")
        print(f"Lancaster:{' '.join(normalizer.stem_lancaster(sent))}")
        print(f"Lemma:    {' '.join(normalizer.lemmatize_with_pos(sent))}")
        print(f"spaCy:    {' '.join(normalizer.lemmatize_spacy(sent))}")

    # Detailed comparison
    print("\n\n2. DETAILED WORD-BY-WORD COMPARISON")
    print("-" * 80)

    test_words = [
        "running", "ran", "runs",
        "better", "best", "good",
        "studies", "studying", "studied",
        "maximum", "maximize", "maximal",
        "organization", "organize", "organizational"
    ]

    print(f"{'Word':<15} {'Porter':<12} {'Snowball':<12} {'Lancaster':<12} {'Lemma':<12}")
    print("-" * 80)

    for word in test_words:
        porter = normalizer.porter.stem(word)
        snowball = normalizer.snowball.stem(word)
        lancaster = normalizer.lancaster.stem(word)
        lemma = normalizer.lemmatizer.lemmatize(word, pos=wordnet.VERB)

        print(f"{word:<15} {porter:<12} {snowball:<12} {lancaster:<12} {lemma:<12}")

    # Stop words
    print("\n\n3. STOP WORD REMOVAL")
    print("-" * 80)

    text = "This is a sample sentence showing the removal of stop words"
    print(f"Original: {text}")
    print(f"Tokens: {word_tokenize(text)}")
    print(f"After removing stop words: {normalizer.remove_stopwords(text)}")
    print(f"\nTotal stop words in English: {len(normalizer.get_stopwords())}")
    print(f"Examples: {list(normalizer.get_stopwords())[:20]}")

    # Impact on sentiment
    print("\n\n4. IMPACT ON SENTIMENT ANALYSIS")
    print("-" * 80)

    sentiment_text = "This movie is not good at all"
    print(f"Original: {sentiment_text}")
    print(
        f"Without stop words: {' '.join(normalizer.remove_stopwords(sentiment_text))}")
    print("\n⚠️  WARNING: 'not' is removed, changing the sentiment!")
    print("    Consider keeping negation words for sentiment analysis")

    # Complete pipeline
    print("\n\n5. COMPLETE NORMALIZATION PIPELINE")
    print("-" * 80)

    text = "The students were studying various organizational methodologies"
    print(f"Original: {text}")

    print("\nWith stemming:")
    result = normalizer.normalize(text, method='stem')
    print(f"  {' '.join(result)}")

    print("\nWith lemmatization:")
    result = normalizer.normalize(text, method='lemma')
    print(f"  {' '.join(result)}")

    print("\nWith lemmatization + stop word removal:")
    result = normalizer.normalize(text, method='lemma', remove_stops=True)
    print(f"  {' '.join(result)}")


def demonstrate_tradeoffs():
    """
    Demonstrate trade-offs in normalization.
    """
    print("\n\n" + "=" * 80)
    print("NORMALIZATION TRADE-OFFS")
    print("=" * 80)

    normalizer = TextNormalizer()

    print("\n1. OVER-STEMMING (Lancaster)")
    print("-" * 80)
    words = ["maximum", "maximal", "maximize", "maxim"]
    print("Different words with different meanings:")
    for word in words:
        lancaster = normalizer.lancaster.stem(word)
        print(f"  {word:<12} → {lancaster}")
    print("\n⚠️  All stemmed to 'maxim' - lost distinctions!")

    print("\n2. UNDER-STEMMING (Porter)")
    print("-" * 80)
    words = ["alumnus", "alumni", "alumna", "alumnae"]
    print("Related words that should group together:")
    for word in words:
        porter = normalizer.porter.stem(word)
        print(f"  {word:<12} → {porter}")
    print("\n⚠️  Not stemmed together - will be treated as different!")

    print("\n3. WHEN TO USE WHAT")
    print("-" * 80)

    scenarios = [
        ("Search/IR", "Stemming", "Fast, groups related terms"),
        ("Chatbots", "Lemmatization", "Maintains readability"),
        ("Classification", "Either", "Depends on domain"),
        ("NER", "Neither", "Need original forms"),
        ("Topic Modeling", "Stemming", "Group variants"),
        ("Machine Translation", "Neither", "Need exact forms"),
        ("Sentiment Analysis", "Lemmatization", "Preserve negations"),
    ]

    print(f"{'Task':<20} {'Recommended':<15} {'Reason':<30}")
    print("-" * 80)
    for task, method, reason in scenarios:
        print(f"{task:<20} {method:<15} {reason:<30}")


if __name__ == "__main__":
    compare_normalization()
    demonstrate_tradeoffs()
