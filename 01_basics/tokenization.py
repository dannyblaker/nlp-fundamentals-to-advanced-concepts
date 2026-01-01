"""
Tokenization

Breaking text into smaller units (tokens) - the fundamental first step in NLP.

Key Concepts:
- Word tokenization
- Sentence tokenization
- Subword tokenization
- Part-of-speech tagging

Approaches compared:
- Rule-based (split, regex)
- Statistical (NLTK, spaCy)
- Subword (BPE, WordPiece)
"""

import re
from typing import List, Tuple
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize, TweetTokenizer
from nltk import pos_tag
import spacy


class Tokenization:
    """
    Demonstrate various tokenization approaches.
    """

    def __init__(self):
        """Initialize tokenizers."""
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)

        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger', quiet=True)

        # Load spaCy model (smaller model for demo)
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except OSError:
            print(
                "spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            self.nlp = None

    # === Word Tokenization ===

    @staticmethod
    def simple_split(text: str) -> List[str]:
        """
        Simplest tokenization: split by whitespace.

        Benefits:
        - Fast
        - Simple to implement

        Shortcomings:
        - Doesn't handle punctuation well
        - Misses contractions (don't → don't, not don + 't)
        - Language-specific issues
        """
        return text.split()

    @staticmethod
    def regex_tokenize(text: str) -> List[str]:
        """
        Regex-based tokenization.

        Benefits:
        - More control than split()
        - Handles punctuation better

        Shortcomings:
        - Still rule-based
        - Requires careful pattern design
        """
        # Match words (including contractions) and punctuation
        pattern = r'\w+(?:\'\w+)?|[^\w\s]'
        return re.findall(pattern, text)

    @staticmethod
    def nltk_word_tokenize(text: str) -> List[str]:
        """
        NLTK's word tokenizer.

        Benefits:
        - Handles contractions well
        - Separates punctuation intelligently
        - Well-tested

        Uses Penn Treebank tokenization conventions.
        """
        return word_tokenize(text)

    def spacy_tokenize(self, text: str) -> List[str]:
        """
        spaCy's tokenizer.

        Benefits:
        - Very fast (written in Cython)
        - Language-aware
        - Handles special cases (URLs, emails)
        - Part of full NLP pipeline

        Considered one of the best tokenizers available.
        """
        if self.nlp is None:
            return []
        doc = self.nlp(text)
        return [token.text for token in doc]

    @staticmethod
    def tweet_tokenize(text: str) -> List[str]:
        """
        Specialized tokenizer for social media text.

        Benefits:
        - Handles hashtags, mentions, emoticons
        - Preserves repeated characters (loooove)
        - Case-sensitive options
        """
        tokenizer = TweetTokenizer()
        return tokenizer.tokenize(text)

    # === Sentence Tokenization ===

    @staticmethod
    def simple_sentence_split(text: str) -> List[str]:
        """
        Simple sentence splitting by period.

        Shortcomings:
        - Fails on abbreviations (Dr., Mr., U.S.A.)
        - Doesn't handle other punctuation (!, ?)
        - Misses decimal numbers (3.14)
        """
        return text.split('.')

    @staticmethod
    def nltk_sent_tokenize(text: str) -> List[str]:
        """
        NLTK's sentence tokenizer.

        Benefits:
        - Handles abbreviations
        - Understands multiple sentence-ending punctuation
        - Pre-trained on large corpus

        Uses Punkt sentence tokenizer (unsupervised learning).
        """
        return sent_tokenize(text)

    def spacy_sent_tokenize(self, text: str) -> List[str]:
        """
        spaCy's sentence tokenizer.

        Benefits:
        - Fast and accurate
        - Uses dependency parsing for better boundaries
        - Handles complex cases
        """
        if self.nlp is None:
            return []
        doc = self.nlp(text)
        return [sent.text for sent in doc.sents]

    # === Part-of-Speech Tagging ===

    @staticmethod
    def nltk_pos_tag(text: str) -> List[Tuple[str, str]]:
        """
        NLTK POS tagging.

        Benefits:
        - Identifies grammatical roles
        - Helps with word sense disambiguation
        - Foundation for parsing

        Uses Penn Treebank tagset (NN, VB, JJ, etc.)
        """
        tokens = word_tokenize(text)
        return pos_tag(tokens)

    def spacy_pos_tag(self, text: str) -> List[Tuple[str, str, str]]:
        """
        spaCy POS tagging with fine-grained tags.

        Benefits:
        - More detailed tags
        - Includes lemmas
        - Part of dependency parsing

        Returns: (token, coarse POS, fine-grained tag, lemma)
        """
        if self.nlp is None:
            return []
        doc = self.nlp(text)
        return [(token.text, token.pos_, token.tag_, token.lemma_) for token in doc]

    # === Subword Tokenization ===

    @staticmethod
    def character_tokenize(text: str) -> List[str]:
        """
        Character-level tokenization.

        Benefits:
        - No OOV (out-of-vocabulary) issues
        - Works for any text
        - Good for character-level models

        Shortcomings:
        - Loses word-level semantics
        - Longer sequences
        """
        return list(text)

    @staticmethod
    def simple_subword_split(word: str, max_length: int = 3) -> List[str]:
        """
        Simple subword splitting (demonstration).

        Real subword tokenization (BPE, WordPiece) is more sophisticated.
        This is just to illustrate the concept.

        Example: "unhappiness" → ["un", "happi", "ness"]

        Benefits of real subword tokenization:
        - Handles rare/unknown words
        - Smaller vocabulary
        - Captures morphology

        Used in: BERT (WordPiece), GPT (BPE), T5 (SentencePiece)
        """
        if len(word) <= max_length:
            return [word]

        subwords = []
        for i in range(0, len(word), max_length):
            subwords.append(word[i:i+max_length])
        return subwords


def compare_tokenizers():
    """
    Compare different tokenization approaches.
    """
    print("=" * 80)
    print("TOKENIZATION COMPARISON")
    print("=" * 80)

    tokenizer = Tokenization()

    # Test sentence
    text = "Don't worry! Dr. Smith's email is john.doe@example.com. Visit http://example.com."

    print(f"\nOriginal text:\n{text}")

    print("\n" + "=" * 80)
    print("1. WORD TOKENIZATION")
    print("=" * 80)

    print("\nSimple split():")
    print(tokenizer.simple_split(text))
    print("Issues: Punctuation attached, doesn't split contractions")

    print("\nRegex tokenization:")
    print(tokenizer.regex_tokenize(text))
    print("Better: Handles punctuation separately")

    print("\nNLTK tokenization:")
    print(tokenizer.nltk_word_tokenize(text))
    print("Best: Handles contractions, keeps URLs intact")

    print("\nspaCy tokenization:")
    print(tokenizer.spacy_tokenize(text))
    print("Production-ready: Fast and accurate")

    # Social media
    print("\n" + "=" * 80)
    print("2. SOCIAL MEDIA TOKENIZATION")
    print("=" * 80)

    tweet = "OMG! This is sooo cool 😊 #NLP #AI @github https://t.co/xyz"
    print(f"\nTweet: {tweet}")
    print(f"\nStandard: {tokenizer.nltk_word_tokenize(tweet)}")
    print(f"Tweet tokenizer: {tokenizer.tweet_tokenize(tweet)}")
    print("Tweet tokenizer preserves hashtags, mentions, and emoticons better")

    # Sentence tokenization
    print("\n" + "=" * 80)
    print("3. SENTENCE TOKENIZATION")
    print("=" * 80)

    text = "Dr. Smith works at U.S. Embassy. He earned his Ph.D. in 2020. Amazing!"
    print(f"\nText: {text}")

    print("\nSimple split by period:")
    print(tokenizer.simple_sentence_split(text))
    print("Issues: Splits on abbreviations")

    print("\nNLTK sentence tokenizer:")
    print(tokenizer.nltk_sent_tokenize(text))
    print("Correct: Handles abbreviations properly")

    print("\nspaCy sentence tokenizer:")
    print(tokenizer.spacy_sent_tokenize(text))
    print("Also correct and faster")

    # POS tagging
    print("\n" + "=" * 80)
    print("4. PART-OF-SPEECH TAGGING")
    print("=" * 80)

    text = "The quick brown fox jumps over the lazy dog."
    print(f"\nText: {text}")

    print("\nNLTK POS tags:")
    pos_tags = tokenizer.nltk_pos_tag(text)
    for word, tag in pos_tags:
        print(f"  {word:10s} → {tag}")

    print("\nspaCy POS tags (with lemmas):")
    if tokenizer.nlp:
        spacy_tags = tokenizer.spacy_pos_tag(text)
        print(f"{'Token':10s} {'POS':6s} {'Tag':6s} {'Lemma':10s}")
        print("-" * 40)
        for token, pos, tag, lemma in spacy_tags:
            print(f"{token:10s} {pos:6s} {tag:6s} {lemma:10s}")

    # Character and subword
    print("\n" + "=" * 80)
    print("5. CHARACTER AND SUBWORD TOKENIZATION")
    print("=" * 80)

    word = "unhappiness"
    print(f"\nWord: {word}")
    print(f"Characters: {tokenizer.character_tokenize(word)}")
    print(f"Simple subwords: {tokenizer.simple_subword_split(word)}")
    print("\nNote: Real subword tokenization (BPE, WordPiece) is data-driven")
    print("and learns optimal splits from a corpus.")


def demonstrate_edge_cases():
    """
    Demonstrate challenging tokenization cases.
    """
    print("\n" + "=" * 80)
    print("EDGE CASES AND CHALLENGES")
    print("=" * 80)

    tokenizer = Tokenization()

    cases = [
        ("Contractions", "I'm, you're, won't, can't, shouldn't've"),
        ("Possessives", "John's book, the dogs' toys, Charles' car"),
        ("Hyphenated", "state-of-the-art, twenty-one, co-operate"),
        ("URLs/Emails", "https://example.com john@email.com"),
        ("Numbers", "3.14, 1,000,000, $100.50, -42"),
        ("Abbreviations", "Dr. Smith, U.S.A., Ph.D., etc."),
        ("Emoticons", ":) :( :D :-) ^_^"),
        ("Unicode", "café résumé naïve 你好 مرحبا"),
    ]

    for category, text in cases:
        print(f"\n{category}:")
        print(f"Text: {text}")
        print(f"NLTK: {tokenizer.nltk_word_tokenize(text)}")
        print(f"spaCy: {tokenizer.spacy_tokenize(text)}")


if __name__ == "__main__":
    compare_tokenizers()
    demonstrate_edge_cases()
