"""
Sentiment Analysis (Traditional Methods)

Classifying text sentiment using traditional ML approaches.

Key Concepts:
- Feature extraction (BoW, TF-IDF)
- Classification algorithms (Naive Bayes, SVM, Logistic Regression)
- Evaluation metrics
- Real-world dataset usage
"""

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np


class SentimentAnalyzer:
    """
    Traditional sentiment analysis methods.
    """

    def __init__(self, vectorizer_type='tfidf', classifier_type='nb'):
        """
        Initialize sentiment analyzer.

        Args:
            vectorizer_type: 'tfidf' or 'bow'
            classifier_type: 'nb' (Naive Bayes), 'lr' (Logistic Regression), 'svm'
        """
        # Vectorizer
        if vectorizer_type == 'tfidf':
            self.vectorizer = TfidfVectorizer(
                max_features=5000, ngram_range=(1, 2))
        else:
            self.vectorizer = CountVectorizer(
                max_features=5000, ngram_range=(1, 2))

        # Classifier
        if classifier_type == 'nb':
            self.classifier = MultinomialNB()
        elif classifier_type == 'lr':
            self.classifier = LogisticRegression(max_iter=1000)
        elif classifier_type == 'svm':
            self.classifier = LinearSVC()
        else:
            raise ValueError(f"Unknown classifier: {classifier_type}")

        self.classifier_name = {
            'nb': 'Naive Bayes',
            'lr': 'Logistic Regression',
            'svm': 'SVM'
        }[classifier_type]

    def train(self, texts, labels):
        """
        Train the sentiment analyzer.

        Args:
            texts: List of text documents
            labels: List of labels (0=negative, 1=positive)
        """
        # Vectorize
        X = self.vectorizer.fit_transform(texts)

        # Train classifier
        self.classifier.fit(X, labels)

    def predict(self, texts):
        """
        Predict sentiment for new texts.

        Returns:
            Array of predictions (0=negative, 1=positive)
        """
        X = self.vectorizer.transform(texts)
        return self.classifier.predict(X)

    def predict_proba(self, texts):
        """
        Predict sentiment probabilities.

        Returns:
            Array of shape (n_samples, 2) with probabilities
        """
        X = self.vectorizer.transform(texts)

        if hasattr(self.classifier, 'predict_proba'):
            return self.classifier.predict_proba(X)
        else:
            # SVM doesn't have predict_proba, use decision_function
            scores = self.classifier.decision_function(X)
            # Convert to probabilities using sigmoid
            probs = 1 / (1 + np.exp(-scores))
            return np.column_stack([1 - probs, probs])

    def get_top_features(self, label, n=20):
        """
        Get top features for a given label.

        Useful for understanding what words indicate each sentiment.
        """
        feature_names = self.vectorizer.get_feature_names_out()

        if hasattr(self.classifier, 'feature_log_prob_'):
            # Naive Bayes
            log_probs = self.classifier.feature_log_prob_[label]
            top_indices = np.argsort(log_probs)[::-1][:n]
        elif hasattr(self.classifier, 'coef_'):
            # Logistic Regression or SVM
            coefs = self.classifier.coef_[0] if len(
                self.classifier.coef_.shape) == 2 else self.classifier.coef_
            if label == 0:
                # Negative sentiment (low coefficients)
                top_indices = np.argsort(coefs)[:n]
            else:
                # Positive sentiment (high coefficients)
                top_indices = np.argsort(coefs)[::-1][:n]
        else:
            return []

        return [(feature_names[i], coefs[i] if hasattr(self.classifier, 'coef_') else log_probs[i])
                for i in top_indices]


def demonstrate_sentiment_analysis():
    """
    Demonstrate sentiment analysis with toy dataset.
    """
    print("=" * 80)
    print("SENTIMENT ANALYSIS DEMONSTRATION")
    print("=" * 80)

    # Simple training data
    texts = [
        # Positive
        "I love this product! It's amazing and works perfectly.",
        "Best purchase ever! Highly recommended.",
        "Excellent quality and fast shipping. Very satisfied.",
        "This is wonderful! Exceeded my expectations.",
        "Fantastic! I'm very happy with this.",
        "Great product, great price, great service!",
        "Absolutely love it! Will buy again.",

        # Negative
        "Terrible product. Waste of money.",
        "Very disappointed. Does not work as advertised.",
        "Poor quality. Broke after one use.",
        "Worst purchase ever. Do not buy!",
        "Completely useless. Total waste.",
        "Horrible experience. Never again.",
        "Not worth it. Very unhappy with this."
    ]

    labels = [1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
              0, 0, 0, 0]  # 1=positive, 0=negative

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.3, random_state=42
    )

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # Compare different classifiers
    print("\n" + "=" * 80)
    print("COMPARING CLASSIFIERS")
    print("=" * 80)

    classifiers = ['nb', 'lr', 'svm']

    for clf_type in classifiers:
        print(f"\n{'-' * 80}")
        analyzer = SentimentAnalyzer(
            vectorizer_type='tfidf', classifier_type=clf_type)
        analyzer.train(X_train, y_train)

        # Predict
        y_pred = analyzer.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n{analyzer.classifier_name}")
        print(f"Accuracy: {accuracy:.2%}")

        # Show predictions
        print("\nPredictions on test set:")
        for text, true_label, pred_label in zip(X_test, y_test, y_pred):
            sentiment_true = "POS" if true_label == 1 else "NEG"
            sentiment_pred = "POS" if pred_label == 1 else "NEG"
            correct = "✓" if true_label == pred_label else "✗"
            print(
                f"  {correct} True: {sentiment_true}, Pred: {sentiment_pred} - {text[:50]}...")

    # Feature analysis
    print("\n\n" + "=" * 80)
    print("FEATURE ANALYSIS")
    print("=" * 80)

    analyzer = SentimentAnalyzer(vectorizer_type='tfidf', classifier_type='lr')
    analyzer.train(texts, labels)

    print("\nTop features for POSITIVE sentiment:")
    pos_features = analyzer.get_top_features(label=1, n=10)
    for feature, score in pos_features:
        print(f"  {feature:<25} {score:>8.4f}")

    print("\nTop features for NEGATIVE sentiment:")
    neg_features = analyzer.get_top_features(label=0, n=10)
    for feature, score in neg_features:
        print(f"  {feature:<25} {score:>8.4f}")

    # Test on new examples
    print("\n\n" + "=" * 80)
    print("TESTING ON NEW EXAMPLES")
    print("=" * 80)

    test_examples = [
        "This is absolutely fantastic! Love it!",
        "Terrible. Complete waste of time and money.",
        "It's okay, not great but not terrible either.",
        "Best product I've ever used! Amazing quality!"
    ]

    predictions = analyzer.predict(test_examples)
    probabilities = analyzer.predict_proba(test_examples)

    print("\nPredictions:")
    for text, pred, probs in zip(test_examples, predictions, probabilities):
        sentiment = "POSITIVE" if pred == 1 else "NEGATIVE"
        confidence = probs[pred]
        print(f"\n  Text: {text}")
        print(f"  Prediction: {sentiment} (confidence: {confidence:.2%})")
        print(f"  Probabilities: NEG={probs[0]:.2%}, POS={probs[1]:.2%}")


def demonstrate_with_nltk_data():
    """
    Demonstrate with NLTK movie reviews dataset.
    """
    print("\n\n" + "=" * 80)
    print("SENTIMENT ANALYSIS WITH NLTK MOVIE REVIEWS")
    print("=" * 80)

    try:
        import nltk
        from nltk.corpus import movie_reviews

        # Download data if needed
        try:
            nltk.data.find('corpora/movie_reviews')
        except LookupError:
            print("\nDownloading movie reviews dataset...")
            nltk.download('movie_reviews', quiet=True)

        # Load data
        print("\nLoading NLTK movie reviews dataset...")
        documents = []
        labels = []

        for category in movie_reviews.categories():
            for fileid in movie_reviews.fileids(category):
                documents.append(movie_reviews.raw(fileid))
                labels.append(1 if category == 'pos' else 0)

        print(f"Total reviews: {len(documents)}")
        print(
            f"Positive: {sum(labels)}, Negative: {len(labels) - sum(labels)}")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            documents, labels, test_size=0.2, random_state=42
        )

        # Train and evaluate
        print("\nTraining Logistic Regression classifier...")
        analyzer = SentimentAnalyzer(
            vectorizer_type='tfidf', classifier_type='lr')
        analyzer.train(X_train, y_train)

        y_pred = analyzer.predict(X_test)

        print("\nResults:")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred,
              target_names=['Negative', 'Positive']))

        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"                 Predicted")
        print(f"                 Neg    Pos")
        print(f"Actual Neg    {cm[0][0]:>5}  {cm[0][1]:>5}")
        print(f"       Pos    {cm[1][0]:>5}  {cm[1][1]:>5}")

        # Sample predictions
        print("\n\nSample Predictions:")
        sample_indices = np.random.choice(len(X_test), 3, replace=False)
        for idx in sample_indices:
            text = X_test[idx][:200] + "..."
            true_label = "POSITIVE" if y_test[idx] == 1 else "NEGATIVE"
            pred_label = "POSITIVE" if y_pred[idx] == 1 else "NEGATIVE"
            correct = "✓" if y_test[idx] == y_pred[idx] else "✗"

            print(f"\n{correct} Text: {text}")
            print(f"  True: {true_label}, Predicted: {pred_label}")

    except Exception as e:
        print(f"\nCould not load NLTK data: {e}")
        print("Skipping this demonstration.")


if __name__ == "__main__":
    demonstrate_sentiment_analysis()
    demonstrate_with_nltk_data()
