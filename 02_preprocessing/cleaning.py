"""
Text Cleaning

Techniques for cleaning and preparing raw text data for NLP tasks.

Key Concepts:
- Removing noise (HTML, special characters)
- Handling URLs, emails, mentions
- Dealing with contractions
- Whitespace normalization
"""

import re
import html
from typing import List, Dict, Optional
from urllib.parse import urlparse


class TextCleaner:
    """
    A comprehensive text cleaning toolkit.
    """

    def __init__(self):
        """Initialize TextCleaner with common patterns."""
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        self.email_pattern = re.compile(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        )
        self.mention_pattern = re.compile(r'@\w+')
        self.hashtag_pattern = re.compile(r'#\w+')
        self.phone_pattern = re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b')

        # Common contractions
        self.contractions = {
            "ain't": "am not",
            "aren't": "are not",
            "can't": "cannot",
            "can't've": "cannot have",
            "could've": "could have",
            "couldn't": "could not",
            "didn't": "did not",
            "doesn't": "does not",
            "don't": "do not",
            "hadn't": "had not",
            "hasn't": "has not",
            "haven't": "have not",
            "he'd": "he would",
            "he'll": "he will",
            "he's": "he is",
            "i'd": "I would",
            "i'll": "I will",
            "i'm": "I am",
            "i've": "I have",
            "isn't": "is not",
            "it'd": "it would",
            "it'll": "it will",
            "it's": "it is",
            "let's": "let us",
            "shouldn't": "should not",
            "that's": "that is",
            "there's": "there is",
            "they'd": "they would",
            "they'll": "they will",
            "they're": "they are",
            "they've": "they have",
            "wasn't": "was not",
            "we'd": "we would",
            "we'll": "we will",
            "we're": "we are",
            "we've": "we have",
            "weren't": "were not",
            "what's": "what is",
            "won't": "will not",
            "wouldn't": "would not",
            "you'd": "you would",
            "you'll": "you will",
            "you're": "you are",
            "you've": "you have"
        }

    # === HTML and Markup Cleaning ===

    @staticmethod
    def remove_html(text: str) -> str:
        """
        Remove HTML tags and decode HTML entities.

        Benefits:
        - Essential for web-scraped data
        - Removes formatting artifacts

        Example:
        - Input: "&lt;p&gt;Hello &amp; goodbye&lt;/p&gt;"
        - Output: "Hello & goodbye"
        """
        # Decode HTML entities first
        text = html.unescape(text)
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        return text

    @staticmethod
    def remove_markdown(text: str) -> str:
        """
        Remove common markdown formatting.

        Removes: headers (#), bold (**), italic (*), links, code blocks
        """
        # Remove code blocks
        text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
        text = re.sub(r'`[^`]+`', '', text)
        # Remove links [text](url)
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        # Remove bold and italic
        text = re.sub(r'\*\*([^\*]+)\*\*', r'\1', text)
        text = re.sub(r'\*([^\*]+)\*', r'\1', text)
        # Remove headers
        text = re.sub(r'^#+\s+', '', text, flags=re.MULTILINE)
        return text

    # === URL, Email, Social Media ===

    def remove_urls(self, text: str, replace_with: str = '') -> str:
        """
        Remove or replace URLs.

        Benefits:
        - URLs often don't add semantic value
        - Reduces vocabulary size

        Shortcomings:
        - Might lose context (e.g., in news articles)

        Options:
        - Remove entirely (replace_with='')
        - Replace with token (replace_with='URL')
        """
        return self.url_pattern.sub(replace_with, text)

    def remove_emails(self, text: str, replace_with: str = '') -> str:
        """
        Remove or replace email addresses.
        """
        return self.email_pattern.sub(replace_with, text)

    def remove_mentions(self, text: str, replace_with: str = '') -> str:
        """
        Remove or replace @mentions (Twitter, etc.).
        """
        return self.mention_pattern.sub(replace_with, text)

    def remove_hashtags(self, text: str, keep_text: bool = True) -> str:
        """
        Handle hashtags.

        Args:
            text: Input text
            keep_text: If True, keep text without #; if False, remove entirely

        Example:
        - "#NaturalLanguageProcessing" → "NaturalLanguageProcessing" (keep_text=True)
        - "#NaturalLanguageProcessing" → "" (keep_text=False)
        """
        if keep_text:
            return re.sub(r'#(\w+)', r'\1', text)
        else:
            return self.hashtag_pattern.sub('', text)

    def remove_phone_numbers(self, text: str, replace_with: str = '') -> str:
        """
        Remove or replace phone numbers.
        """
        return self.phone_pattern.sub(replace_with, text)

    # === Contractions ===

    def expand_contractions(self, text: str) -> str:
        """
        Expand contractions to full forms.

        Benefits:
        - Standardizes text
        - Helps with lemmatization

        Shortcomings:
        - Changes character count (issue for character-level models)
        - May not capture all contractions

        Example:
        - "I can't don't won't" → "I cannot do not will not"
        """
        words = text.split()
        expanded = []
        for word in words:
            # Check lowercase version
            lower_word = word.lower()
            if lower_word in self.contractions:
                expanded.append(self.contractions[lower_word])
            else:
                expanded.append(word)
        return ' '.join(expanded)

    # === Special Characters and Numbers ===

    @staticmethod
    def remove_special_chars(text: str, keep_spaces: bool = True) -> str:
        """
        Remove special characters, keep only alphanumeric.

        Benefits:
        - Reduces noise
        - Simplifies vocabulary

        Shortcomings:
        - Loses punctuation (which can be important!)
        - May damage domain-specific text (code, math)
        """
        if keep_spaces:
            return re.sub(r'[^a-zA-Z0-9\s]', '', text)
        else:
            return re.sub(r'[^a-zA-Z0-9]', '', text)

    @staticmethod
    def remove_punctuation(text: str) -> str:
        """
        Remove all punctuation.

        Shortcomings:
        - Punctuation can be important for meaning!
        - "Let's eat, Grandma!" vs "Let's eat Grandma!"
        """
        return re.sub(r'[^\w\s]', '', text)

    @staticmethod
    def remove_numbers(text: str, replace_with: str = '') -> str:
        """
        Remove or replace numbers.

        Options:
        - Remove: replace_with=''
        - Replace with token: replace_with='NUM'
        """
        return re.sub(r'\d+', replace_with, text)

    # === Whitespace ===

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """
        Normalize whitespace to single spaces.

        Benefits:
        - Cleans up messy text
        - Reduces token count
        """
        # Replace multiple spaces/tabs/newlines with single space
        text = re.sub(r'\s+', ' ', text)
        # Strip leading/trailing whitespace
        return text.strip()

    # === Case Handling ===

    @staticmethod
    def to_lowercase(text: str) -> str:
        """
        Convert to lowercase.

        Benefits:
        - Reduces vocabulary size
        - "The" and "the" treated the same

        Shortcomings:
        - Loses information (proper nouns, acronyms)
        - "US" (country) vs "us" (pronoun)
        - Case can indicate sentiment (ALL CAPS = shouting)
        """
        return text.lower()

    # === Complete Cleaning Pipeline ===

    def clean_text(
        self,
        text: str,
        lowercase: bool = True,
        remove_html_tags: bool = True,
        remove_urls_flag: bool = True,
        remove_emails_flag: bool = True,
        remove_mentions_flag: bool = False,
        remove_hashtags_flag: bool = False,
        expand_contractions_flag: bool = True,
        remove_special: bool = False,
        remove_numbers_flag: bool = False,
        normalize_ws: bool = True
    ) -> str:
        """
        Complete cleaning pipeline with configurable options.

        Args:
            text: Input text
            lowercase: Convert to lowercase
            remove_html_tags: Remove HTML
            remove_urls_flag: Remove URLs
            remove_emails_flag: Remove emails
            remove_mentions_flag: Remove @mentions
            remove_hashtags_flag: Remove hashtags
            expand_contractions_flag: Expand contractions
            remove_special: Remove special characters
            remove_numbers_flag: Remove numbers
            normalize_ws: Normalize whitespace

        Returns:
            Cleaned text
        """
        if remove_html_tags:
            text = self.remove_html(text)

        if remove_urls_flag:
            text = self.remove_urls(text)

        if remove_emails_flag:
            text = self.remove_emails(text)

        if remove_mentions_flag:
            text = self.remove_mentions(text)

        if remove_hashtags_flag:
            text = self.remove_hashtags(text, keep_text=False)

        if expand_contractions_flag:
            text = self.expand_contractions(text)

        if remove_numbers_flag:
            text = self.remove_numbers(text)

        if remove_special:
            text = self.remove_special_chars(text)

        if lowercase:
            text = self.to_lowercase(text)

        if normalize_ws:
            text = self.normalize_whitespace(text)

        return text


def demonstrate_cleaning():
    """
    Demonstrate text cleaning techniques.
    """
    print("=" * 80)
    print("TEXT CLEANING DEMONSTRATION")
    print("=" * 80)

    cleaner = TextCleaner()

    # HTML cleaning
    print("\n1. HTML CLEANING")
    print("-" * 80)
    html_text = "<p>This is <b>bold</b> and this is <i>italic</i>.</p> &nbsp; &amp; &lt;test&gt;"
    print(f"Original: {html_text}")
    print(f"Cleaned:  {cleaner.remove_html(html_text)}")

    # URL and email removal
    print("\n2. URL AND EMAIL REMOVAL")
    print("-" * 80)
    text = "Visit https://example.com or email john@example.com for more info!"
    print(f"Original: {text}")
    print(f"Remove:   {cleaner.remove_urls(cleaner.remove_emails(text))}")
    print(
        f"Replace:  {cleaner.remove_urls(cleaner.remove_emails(text, 'EMAIL'), 'URL')}")

    # Social media
    print("\n3. SOCIAL MEDIA CLEANING")
    print("-" * 80)
    text = "Hey @john! Check out #NLP and #AI at https://example.com 🚀"
    print(f"Original: {text}")
    cleaned = cleaner.clean_text(
        text,
        remove_mentions_flag=True,
        remove_hashtags_flag=True,
        remove_urls_flag=True
    )
    print(f"Cleaned:  {cleaned}")

    # Contractions
    print("\n4. CONTRACTION EXPANSION")
    print("-" * 80)
    text = "I can't believe it! Don't you think it's amazing? We've won!"
    print(f"Original: {text}")
    print(f"Expanded: {cleaner.expand_contractions(text)}")

    # Complete pipeline
    print("\n5. COMPLETE CLEANING PIPELINE")
    print("-" * 80)
    messy_text = """
    <p>Hey @user!!! Check out https://example.com 😊</p>
    I can't believe we've got 1,000+ followers! #success #NLP
    Contact: info@example.com or call 555-123-4567
    """
    print(f"Original:\n{messy_text}")

    cleaned = cleaner.clean_text(
        messy_text,
        lowercase=True,
        remove_html_tags=True,
        remove_urls_flag=True,
        remove_emails_flag=True,
        remove_mentions_flag=True,
        remove_hashtags_flag=True,
        expand_contractions_flag=True,
        remove_special=True,
        remove_numbers_flag=True,
        normalize_ws=True
    )
    print(f"\nCleaned:\n{cleaned}")

    # Show trade-offs
    print("\n6. CLEANING TRADE-OFFS")
    print("-" * 80)
    text = "Dr. Smith (Ph.D.) earned $100,000 in 2023!"

    print(f"Original:              {text}")
    print(f"Remove punctuation:    {cleaner.remove_punctuation(text)}")
    print(f"Remove special chars:  {cleaner.remove_special_chars(text)}")
    print(f"Remove numbers:        {cleaner.remove_numbers(text)}")
    print("\nNote: Aggressive cleaning removes information!")
    print("      Choose cleaning based on your task.")


if __name__ == "__main__":
    demonstrate_cleaning()
