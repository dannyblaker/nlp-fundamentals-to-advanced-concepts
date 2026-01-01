"""
Examples for 01_basics module

Run this file to see all basic NLP concepts in action.
"""

from text_fundamentals import TextFundamentals, demonstrate_basics
from tokenization import Tokenization, compare_tokenizers, demonstrate_edge_cases


def main():
    """
    Run all examples from the basics module.
    """
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + " " * 20 + "NLP BASICS EXAMPLES" + " " * 39 + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)

    print("\n\nPart 1: TEXT FUNDAMENTALS")
    print("=" * 80)
    demonstrate_basics()

    print("\n\n\nPart 2: TOKENIZATION")
    print("=" * 80)
    compare_tokenizers()
    demonstrate_edge_cases()

    # Summary
    print("\n\n" + "=" * 80)
    print("SUMMARY: KEY TAKEAWAYS")
    print("=" * 80)

    print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│ TEXT FUNDAMENTALS                                                           │
├─────────────────────────────────────────────────────────────────────────────┤
│ ✓ Unicode handling is crucial for multilingual text                        │
│ ✓ Regular expressions are powerful for pattern extraction                  │
│ ✓ Character-level analysis provides insights                               │
│ ⚠ Be careful with normalization - it can lose information                  │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ TOKENIZATION                                                                │
├─────────────────────────────────────────────────────────────────────────────┤
│ Simple split():                                                             │
│   ✓ Fast                                                                    │
│   ⚠ Poor handling of punctuation and contractions                          │
│                                                                             │
│ Regex tokenization:                                                         │
│   ✓ More control                                                            │
│   ⚠ Still rule-based, requires careful design                              │
│                                                                             │
│ NLTK tokenization:                                                          │
│   ✓ Handles most English text well                                         │
│   ✓ Good for educational purposes                                          │
│   ⚠ Slower than spaCy                                                       │
│                                                                             │
│ spaCy tokenization:                                                         │
│   ✓ Fast (Cython implementation)                                            │
│   ✓ Production-ready                                                        │
│   ✓ Handles edge cases well                                                │
│   ✓ Part of full NLP pipeline                                              │
│   ⚠ Requires model download                                                │
│                                                                             │
│ Subword tokenization (BPE, WordPiece):                                     │
│   ✓ Handles OOV words                                                       │
│   ✓ Smaller vocabulary                                                      │
│   ✓ Used in modern models (BERT, GPT)                                      │
│   ⚠ Less interpretable                                                     │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ BEST PRACTICES                                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│ 1. Choose tokenizer based on your needs:                                   │
│    - Quick prototyping: NLTK                                               │
│    - Production: spaCy                                                      │
│    - Modern DL models: Subword tokenization                                │
│                                                                             │
│ 2. Always normalize Unicode (NFC recommended)                              │
│                                                                             │
│ 3. Be consistent in preprocessing across train/test                        │
│                                                                             │
│ 4. Consider domain-specific tokenizers (e.g., TweetTokenizer for Twitter) │
│                                                                             │
│ 5. Test on edge cases (contractions, URLs, numbers)                       │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ NEXT STEPS                                                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│ → Proceed to 02_preprocessing to learn about:                              │
│   • Text cleaning                                                           │
│   • Normalization (lowercasing, stemming, lemmatization)                   │
│   • Stop word removal                                                       │
│   • Handling noise and special characters                                  │
└─────────────────────────────────────────────────────────────────────────────┘
    """)


if __name__ == "__main__":
    main()
