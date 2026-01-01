"""
Text Fundamentals

Understanding Unicode, character encoding, and basic string operations
that form the foundation of NLP.

Key Concepts:
- Unicode and character encoding
- String operations
- Regular expressions
- Character-level processing
"""

import re
import unicodedata
from typing import List, Dict


class TextFundamentals:
    """
    A class demonstrating fundamental text operations for NLP.
    """

    def __init__(self):
        """Initialize TextFundamentals."""
        pass

    # === Unicode and Encoding ===

    @staticmethod
    def show_unicode_info(text: str) -> List[Dict]:
        """
        Display Unicode information for each character.

        Benefits:
        - Understand text at character level
        - Debug encoding issues
        - Handle multilingual text

        Args:
            text: Input text string

        Returns:
            List of dictionaries with character info
        """
        info = []
        for char in text:
            info.append({
                'char': char,
                'unicode': f'U+{ord(char):04X}',
                'name': unicodedata.name(char, 'UNKNOWN'),
                'category': unicodedata.category(char)
            })
        return info

    @staticmethod
    def normalize_unicode(text: str, form: str = 'NFC') -> str:
        """
        Normalize Unicode text.

        Different representations of same character can cause problems.
        Example: é can be one character (U+00E9) or two (e + ´)

        Args:
            text: Input text
            form: Normalization form (NFC, NFD, NFKC, NFKD)
                 NFC: Canonical composition (recommended for most cases)
                 NFD: Canonical decomposition
                 NFKC: Compatibility composition
                 NFKD: Compatibility decomposition

        Returns:
            Normalized text
        """
        return unicodedata.normalize(form, text)

    # === Regular Expressions ===

    @staticmethod
    def extract_emails(text: str) -> List[str]:
        """
        Extract email addresses using regex.

        Benefits:
        - Quick pattern matching
        - No ML required

        Shortcomings:
        - May miss edge cases
        - Can have false positives
        """
        pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        return re.findall(pattern, text)

    @staticmethod
    def extract_urls(text: str) -> List[str]:
        """
        Extract URLs from text.
        """
        pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        return re.findall(pattern, text)

    @staticmethod
    def extract_hashtags(text: str) -> List[str]:
        """
        Extract hashtags from text (useful for social media).
        """
        pattern = r'#\w+'
        return re.findall(pattern, text)

    @staticmethod
    def extract_mentions(text: str) -> List[str]:
        """
        Extract @mentions from text (useful for social media).
        """
        pattern = r'@\w+'
        return re.findall(pattern, text)

    @staticmethod
    def extract_numbers(text: str) -> List[str]:
        """
        Extract numbers (integers and floats) from text.
        """
        pattern = r'\b\d+\.?\d*\b'
        return re.findall(pattern, text)

    @staticmethod
    def remove_special_chars(text: str, keep_spaces: bool = True) -> str:
        """
        Remove special characters from text.

        Args:
            text: Input text
            keep_spaces: Whether to keep spaces

        Returns:
            Cleaned text
        """
        if keep_spaces:
            pattern = r'[^A-Za-z0-9\s]'
        else:
            pattern = r'[^A-Za-z0-9]'
        return re.sub(pattern, '', text)

    # === Character-Level Operations ===

    @staticmethod
    def char_level_stats(text: str) -> Dict:
        """
        Compute character-level statistics.

        Useful for:
        - Understanding text composition
        - Language identification
        - Detecting anomalies
        """
        stats = {
            'total_chars': len(text),
            'unique_chars': len(set(text)),
            'alphabetic': sum(c.isalpha() for c in text),
            'numeric': sum(c.isdigit() for c in text),
            'whitespace': sum(c.isspace() for c in text),
            'punctuation': sum(not c.isalnum() and not c.isspace() for c in text),
        }
        return stats

    @staticmethod
    def count_char_ngrams(text: str, n: int = 2) -> Dict[str, int]:
        """
        Count character n-grams.

        Benefits:
        - Language identification
        - Authorship attribution
        - Spelling correction
        """
        ngrams = {}
        for i in range(len(text) - n + 1):
            ngram = text[i:i+n]
            ngrams[ngram] = ngrams.get(ngram, 0) + 1
        return dict(sorted(ngrams.items(), key=lambda x: x[1], reverse=True))

    # === Text Cleaning Utilities ===

    @staticmethod
    def remove_extra_whitespace(text: str) -> str:
        """
        Remove extra whitespace (multiple spaces, tabs, newlines).
        """
        return ' '.join(text.split())

    @staticmethod
    def remove_accents(text: str) -> str:
        """
        Remove accents from characters.

        Example: café → cafe

        Benefits:
        - Simplifies text for some tasks
        - Reduces vocabulary size

        Shortcomings:
        - Loses information (café vs cafe may be different words)
        - Language-dependent (important in some languages)
        """
        nfd = unicodedata.normalize('NFD', text)
        return ''.join(char for char in nfd if unicodedata.category(char) != 'Mn')

    @staticmethod
    def case_folding(text: str) -> str:
        """
        Case folding for case-insensitive comparison.

        More aggressive than lowercase():
        - ß → ss (German)
        - σ/ς → σ (Greek)
        """
        return text.casefold()


def demonstrate_basics():
    """
    Demonstrate text fundamental concepts.
    """
    print("=" * 60)
    print("TEXT FUNDAMENTALS DEMONSTRATION")
    print("=" * 60)

    tf = TextFundamentals()

    # Unicode
    print("\n1. UNICODE HANDLING")
    print("-" * 60)
    text = "café"
    print(f"Text: {text}")
    print(f"Length: {len(text)} characters")
    for info in tf.show_unicode_info(text):
        print(f"  {info['char']}: {info['unicode']} - {info['name']}")

    # Normalization
    print("\n2. UNICODE NORMALIZATION")
    print("-" * 60)
    text1 = "café"  # Single é character
    text2 = "cafe\u0301"  # e + combining acute accent
    print(f"Text 1: {text1} (length: {len(text1)})")
    print(f"Text 2: {text2} (length: {len(text2)})")
    print(f"Are they equal? {text1 == text2}")
    print(
        f"After NFC normalization: {tf.normalize_unicode(text1) == tf.normalize_unicode(text2)}")

    # Regular expressions
    print("\n3. PATTERN EXTRACTION")
    print("-" * 60)
    text = """
    Contact me at john@example.com or visit https://example.com
    Follow us at @company #NLP #AI
    Call us at 123-456-7890 or 555.123.4567
    """
    print(f"Text: {text.strip()}")
    print(f"\nEmails: {tf.extract_emails(text)}")
    print(f"URLs: {tf.extract_urls(text)}")
    print(f"Hashtags: {tf.extract_hashtags(text)}")
    print(f"Mentions: {tf.extract_mentions(text)}")
    print(f"Numbers: {tf.extract_numbers(text)}")

    # Character statistics
    print("\n4. CHARACTER-LEVEL STATISTICS")
    print("-" * 60)
    text = "Hello, World! This is NLP 101."
    print(f"Text: {text}")
    stats = tf.char_level_stats(text)
    for key, value in stats.items():
        print(f"  {key}: {value}")

    # Character n-grams
    print("\n5. CHARACTER N-GRAMS")
    print("-" * 60)
    text = "hello"
    bigrams = tf.count_char_ngrams(text, n=2)
    print(f"Text: {text}")
    print(f"Character bigrams: {bigrams}")

    # Text cleaning
    print("\n6. TEXT CLEANING")
    print("-" * 60)
    text = "  Hello,   World!  \n\n  How   are   you?  "
    print(f"Original: |{text}|")
    print(f"Cleaned: |{tf.remove_extra_whitespace(text)}|")

    text = "café résumé naïve"
    print(f"\nOriginal: {text}")
    print(f"Without accents: {tf.remove_accents(text)}")

    text = "StraBe"  # German street (ß)
    print(f"\nOriginal: {text}")
    print(f"Lowercase: {text.lower()}")
    print(f"Case folding: {tf.case_folding(text)}")


if __name__ == "__main__":
    demonstrate_basics()
