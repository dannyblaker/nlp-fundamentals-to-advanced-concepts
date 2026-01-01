"""
Examples for 02_preprocessing module

Run this file to see text preprocessing techniques in action.
"""

from cleaning import TextCleaner, demonstrate_cleaning
from normalization import TextNormalizer, compare_normalization, demonstrate_tradeoffs


def demonstrate_complete_pipeline():
    """
    Demonstrate a complete preprocessing pipeline.
    """
    print("\n\n" + "=" * 80)
    print("COMPLETE PREPROCESSING PIPELINE")
    print("=" * 80)

    cleaner = TextCleaner()
    normalizer = TextNormalizer()

    # Raw text with various issues
    raw_text = """
    <p>Hey @user! 🎉 Check out this AMAZING article at https://example.com</p>
    
    I can't believe we've reached 10,000 followers! #success #NLP #AI
    
    Contact us: info@example.com or call 555-123-4567
    
    The researchers were studying various computational methodologies for 
    natural language processing. They've found that different approaches 
    work better for different tasks.
    """

    print("\n" + "=" * 80)
    print("STEP-BY-STEP PREPROCESSING")
    print("=" * 80)

    print("\n1. ORIGINAL TEXT")
    print("-" * 80)
    print(raw_text)

    # Step 2: Clean
    print("\n2. AFTER CLEANING")
    print("-" * 80)
    cleaned = cleaner.clean_text(
        raw_text,
        lowercase=False,  # Keep case for now
        remove_html_tags=True,
        remove_urls_flag=True,
        remove_emails_flag=True,
        remove_mentions_flag=True,
        remove_hashtags_flag=True,
        expand_contractions_flag=True,
        remove_special=False,  # Keep punctuation for now
        remove_numbers_flag=False,
        normalize_ws=True
    )
    print(cleaned)

    # Step 3: Tokenize and normalize
    print("\n3. AFTER NORMALIZATION (Lemmatization)")
    print("-" * 80)
    normalized = normalizer.normalize(
        cleaned,
        lowercase=True,
        method='lemma',
        remove_stops=False
    )
    print(' '.join(normalized))

    # Step 4: Remove stop words
    print("\n4. AFTER STOP WORD REMOVAL")
    print("-" * 80)
    normalized_no_stops = normalizer.normalize(
        cleaned,
        lowercase=True,
        method='lemma',
        remove_stops=True
    )
    print(' '.join(normalized_no_stops))

    # Comparison
    print("\n\n" + "=" * 80)
    print("IMPACT OF PREPROCESSING")
    print("=" * 80)

    from nltk import word_tokenize

    original_tokens = word_tokenize(raw_text.lower())
    final_tokens = normalized_no_stops

    print(f"\nOriginal token count: {len(original_tokens)}")
    print(f"Final token count: {len(final_tokens)}")
    print(
        f"Reduction: {100 * (1 - len(final_tokens) / len(original_tokens)):.1f}%")

    print(f"\nOriginal unique tokens: {len(set(original_tokens))}")
    print(f"Final unique tokens: {len(set(final_tokens))}")
    print(
        f"Vocabulary reduction: {100 * (1 - len(set(final_tokens)) / len(set(original_tokens))):.1f}%")


def main():
    """
    Run all preprocessing examples.
    """
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + " " * 18 + "NLP PREPROCESSING EXAMPLES" + " " * 34 + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)

    print("\n\nPart 1: TEXT CLEANING")
    print("=" * 80)
    demonstrate_cleaning()

    print("\n\n\nPart 2: TEXT NORMALIZATION")
    print("=" * 80)
    compare_normalization()
    demonstrate_tradeoffs()

    print("\n\n\nPart 3: COMPLETE PIPELINE")
    print("=" * 80)
    demonstrate_complete_pipeline()

    # Summary
    print("\n\n" + "=" * 80)
    print("SUMMARY: KEY TAKEAWAYS")
    print("=" * 80)

    print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│ TEXT CLEANING                                                               │
├─────────────────────────────────────────────────────────────────────────────┤
│ HTML/Markup Removal:                                                        │
│   ✓ Essential for web-scraped data                                         │
│   ✓ Removes formatting artifacts                                           │
│                                                                             │
│ URL/Email Removal:                                                          │
│   ✓ Reduces noise in most NLP tasks                                        │
│   ⚠ Consider replacing with tokens instead of removing                     │
│                                                                             │
│ Contraction Expansion:                                                      │
│   ✓ Standardizes text                                                       │
│   ✓ Helps with lemmatization                                               │
│   ⚠ Changes character positions (issue for some tasks)                     │
│                                                                             │
│ Special Character Removal:                                                  │
│   ✓ Reduces vocabulary                                                      │
│   ⚠ Punctuation can be important! ("Let's eat, Grandma!")                  │
│   ⚠ Domain-specific considerations (code, math formulas)                   │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ NORMALIZATION: STEMMING VS LEMMATIZATION                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│ Stemming (Porter/Snowball):                                                │
│   ✓ Fast                                                                    │
│   ✓ Reduces vocabulary size                                                │
│   ✓ Good for search/IR                                                      │
│   ⚠ Not real words ("running" → "run", "ran" → "ran" might → "runner")    │
│   ⚠ Can over-stem or under-stem                                            │
│                                                                             │
│ Lemmatization:                                                              │
│   ✓ Returns actual words                                                    │
│   ✓ Uses linguistic knowledge                                              │
│   ✓ Better for readability                                                 │
│   ✓ Recommended for most tasks                                             │
│   ⚠ Slower than stemming                                                   │
│   ⚠ Requires POS tags for best results                                     │
│                                                                             │
│ Best Practice: Use lemmatization with POS tags (or spaCy)                 │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ STOP WORD REMOVAL                                                           │
├─────────────────────────────────────────────────────────────────────────────┤
│ Benefits:                                                                   │
│   ✓ Reduces dimensionality (important for traditional methods)            │
│   ✓ Focuses on content words                                               │
│   ✓ Improves some tasks (topic modeling, search)                           │
│                                                                             │
│ Shortcomings:                                                               │
│   ⚠ Context-dependent: "not" crucial for sentiment                         │
│   ⚠ Modern models (BERT, GPT) don't need stop word removal                 │
│   ⚠ Can lose important information                                         │
│                                                                             │
│ Recommendation:                                                             │
│   • Use for traditional methods (TF-IDF, BoW)                              │
│   • Skip for deep learning models                                          │
│   • Be task-specific (keep negations for sentiment)                        │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ PREPROCESSING BY TASK                                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│ Sentiment Analysis:                                                         │
│   • Clean HTML, URLs                                                        │
│   • Expand contractions                                                     │
│   • Lemmatize (preserve "not", "no")                                       │
│   • Keep punctuation (!!!, ???)                                            │
│                                                                             │
│ Topic Modeling:                                                             │
│   • Aggressive cleaning                                                     │
│   • Stemming (group variants)                                              │
│   • Remove stop words                                                       │
│                                                                             │
│ Named Entity Recognition:                                                   │
│   • Minimal preprocessing                                                   │
│   • Keep case (important for NER)                                          │
│   • No stemming/lemmatization                                              │
│                                                                             │
│ Machine Translation:                                                        │
│   • Minimal preprocessing                                                   │
│   • Normalize Unicode                                                       │
│   • Keep all words                                                          │
│                                                                             │
│ Modern Transformers:                                                        │
│   • Minimal preprocessing                                                   │
│   • Just clean HTML, normalize whitespace                                  │
│   • Models handle the rest                                                 │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ BEST PRACTICES                                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│ 1. Understand your task before preprocessing                               │
│ 2. Start with minimal preprocessing, add as needed                         │
│ 3. Be consistent across train/dev/test sets                                │
│ 4. Document your preprocessing pipeline                                    │
│ 5. Consider domain-specific requirements                                   │
│ 6. Test impact on downstream task performance                              │
│ 7. Modern models need less preprocessing!                                  │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ NEXT STEPS                                                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│ → Proceed to 03_traditional_methods to learn about:                        │
│   • Bag of Words (BoW)                                                      │
│   • TF-IDF                                                                  │
│   • N-grams                                                                 │
│   • Classical sentiment analysis                                           │
│   • Text classification with traditional methods                           │
└─────────────────────────────────────────────────────────────────────────────┘
    """)


if __name__ == "__main__":
    main()
