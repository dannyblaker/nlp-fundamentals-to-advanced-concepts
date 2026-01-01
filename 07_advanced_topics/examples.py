"""
Advanced NLP Applications

Real-world applications: NER, Question Answering, Summarization, and more.

Key Topics:
- Named Entity Recognition (NER)
- Question Answering (QA)
- Text Summarization
- Machine Translation
- Best practices and production tips
"""

from transformers import pipeline
import spacy


def demonstrate_ner():
    """
    Named Entity Recognition demonstration.
    """
    print("=" * 80)
    print("NAMED ENTITY RECOGNITION (NER)")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ NAMED ENTITY RECOGNITION                                                   │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Task: Identify and classify named entities in text                         │
│                                                                            │
│ Common Entity Types:                                                       │
│   • PERSON: People names                                                   │
│   • ORG: Organizations, companies                                          │
│   • LOC/GPE: Locations, countries, cities                                  │
│   • DATE: Dates and time expressions                                       │
│   • MONEY: Monetary values                                                 │
│   • PRODUCT: Product names                                                 │
│                                                                            │
│ Applications:                                                              │
│   • Information extraction                                                 │
│   • Content classification                                                 │
│   • Question answering                                                     │
│   • Knowledge base construction                                            │
│                                                                            │
│ Approaches:                                                                │
│   1. Rule-based: Pattern matching, gazeteers                               │
│   2. Traditional ML: CRF with hand-crafted features                        │
│   3. Deep Learning: BiLSTM-CRF                                             │
│   4. Transformers: BERT-based models (current SOTA)                        │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
    """)

    print("\nPractical Examples:\n")
    print("-" * 80)

    try:
        # spaCy NER
        print("\n1. SPACY NER (Fast and Accurate)")
        nlp = spacy.load("en_core_web_sm")

        text = """
        Apple Inc. was founded by Steve Jobs in California on April 1, 1976.
        The company is now worth over $2 trillion and employs over 150,000 people worldwide.
        Tim Cook became CEO in August 2011.
        """

        doc = nlp(text.strip())

        print(f"Text: {text.strip()}\n")
        print("Entities found:")
        print(f"{'Text':<25} {'Label':<15} {'Explanation':<30}")
        print("-" * 70)

        for ent in doc.ents:
            print(f"{ent.text:<25} {ent.label_:<15} {spacy.explain(ent.label_):<30}")

        # Transformer-based NER
        print("\n2. TRANSFORMER-BASED NER (State-of-the-Art)")
        ner = pipeline("ner", model="dslim/bert-base-NER",
                       grouped_entities=True)

        text2 = "Elon Musk founded SpaceX in 2002 and Tesla Motors in 2003. He was born in South Africa."

        results = ner(text2)

        print(f"\nText: {text2}\n")
        print("Entities found:")
        print(f"{'Text':<20} {'Entity Type':<15} {'Score':<10}")
        print("-" * 50)

        for entity in results:
            print(
                f"{entity['word']:<20} {entity['entity_group']:<15} {entity['score']:.4f}")

    except Exception as e:
        print(f"\nError: {e}")
        print("Make sure to install models: python -m spacy download en_core_web_sm")


def demonstrate_qa():
    """
    Question Answering demonstration.
    """
    print("\n\n" + "=" * 80)
    print("QUESTION ANSWERING")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ QUESTION ANSWERING                                                         │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Task: Answer questions based on given context                              │
│                                                                            │
│ Types:                                                                     │
│   • Extractive QA: Extract answer span from context                        │
│   • Abstractive QA: Generate answer (not necessarily in context)           │
│   • Open-domain QA: Answer from large knowledge base                       │
│   • Multiple-choice QA: Select from options                                │
│                                                                            │
│ Architecture:                                                              │
│   Input: [CLS] Question [SEP] Context [SEP]                                │
│   Output: Start and end positions of answer span                           │
│                                                                            │
│ Datasets:                                                                  │
│   • SQuAD: Stanford Question Answering Dataset                             │
│   • Natural Questions: Google's QA dataset                                 │
│   • TriviaQA: Web-based question answering                                 │
│                                                                            │
│ Models:                                                                    │
│   • BERT-based: DistilBERT, RoBERTa for QA                                 │
│   • T5: Text-to-text approach                                              │
│   • Large LMs: GPT-3, ChatGPT with prompting                               │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
    """)

    print("\nPractical Example:\n")
    print("-" * 80)

    try:
        print("\nEXTRACTIVE QUESTION ANSWERING")

        qa_pipeline = pipeline("question-answering",
                               model="distilbert-base-cased-distilled-squad")

        context = """
        The Amazon rainforest is a moist broadleaf tropical rainforest in the Amazon biome that covers 
        most of the Amazon basin of South America. This basin encompasses 7,000,000 km² (2,700,000 sq mi), 
        of which 5,500,000 km² (2,100,000 sq mi) are covered by the rainforest. The majority of the forest 
        is contained within Brazil, with 60% of the rainforest, followed by Peru with 13%, and Colombia with 10%.
        """

        questions = [
            "Where is the Amazon rainforest located?",
            "What percentage of the Amazon rainforest is in Brazil?",
            "How much area does the Amazon basin cover?",
            "Which country has the second largest portion?"
        ]

        print(f"Context:\n{context}\n")
        print("Questions and Answers:")
        print("-" * 80)

        for question in questions:
            result = qa_pipeline(question=question, context=context)
            print(f"\nQ: {question}")
            print(f"A: {result['answer']}")
            print(f"   (confidence: {result['score']:.2%})")

    except Exception as e:
        print(f"\nError: {e}")


def demonstrate_summarization():
    """
    Text Summarization demonstration.
    """
    print("\n\n" + "=" * 80)
    print("TEXT SUMMARIZATION")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ TEXT SUMMARIZATION                                                         │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Types:                                                                     │
│                                                                            │
│ 1. Extractive Summarization:                                               │
│    • Select important sentences from original text                         │
│    • Benefits: Grammatical, factually accurate                             │
│    • Shortcomings: May not be coherent, no paraphrasing                    │
│    • Methods: TextRank, LexRank, TF-IDF                                    │
│                                                                            │
│ 2. Abstractive Summarization:                                              │
│    • Generate new sentences that capture key points                        │
│    • Benefits: More concise, better coherence                              │
│    • Shortcomings: May introduce errors, harder to evaluate                │
│    • Methods: Seq2Seq, Transformer models (BART, T5, Pegasus)             │
│                                                                            │
│ Applications:                                                              │
│   • News articles summarization                                            │
│   • Document summarization for search                                      │
│   • Meeting notes generation                                               │
│   • Email summarization                                                    │
│                                                                            │
│ Challenges:                                                                │
│   • Maintaining factual accuracy                                           │
│   • Preserving important information                                       │
│   • Avoiding redundancy                                                    │
│   • Evaluation (no single correct summary)                                 │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
    """)

    print("\nPractical Example:\n")
    print("-" * 80)

    try:
        print("\nABSTRACTIVE SUMMARIZATION")

        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

        article = """
        Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to natural 
        intelligence displayed by animals including humans. AI research has been defined as the field 
        of study of intelligent agents, which refers to any system that perceives its environment and 
        takes actions that maximize its chance of achieving its goals. The term "artificial intelligence" 
        had previously been used to describe machines that mimic and display "human" cognitive skills 
        that are associated with the human mind, such as "learning" and "problem-solving". This definition 
        has since been rejected by major AI researchers who now describe AI in terms of rationality and 
        acting rationally, which does not limit how intelligence can be articulated. AI applications 
        include advanced web search engines, recommendation systems, understanding human speech, 
        self-driving cars, automated decision-making, and competing at the highest level in strategic 
        game systems. As machines become increasingly capable, tasks considered to require "intelligence" 
        are often removed from the definition of AI, a phenomenon known as the AI effect.
        """

        summary = summarizer(article, max_length=100,
                             min_length=30, do_sample=False)

        print(f"Original Article ({len(article.split())} words):")
        print(f"{article}\n")

        print(f"Summary ({len(summary[0]['summary_text'].split())} words):")
        print(f"{summary[0]['summary_text']}")

    except Exception as e:
        print(f"\nError: {e}")


def demonstrate_best_practices():
    """
    Best practices for production NLP systems.
    """
    print("\n\n" + "=" * 80)
    print("PRODUCTION NLP: BEST PRACTICES")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ MODEL SELECTION                                                            │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ 1. Start Simple:                                                           │
│    • Begin with traditional methods (TF-IDF + LogReg)                      │
│    • Establish baseline performance                                        │
│    • Faster iteration, easier debugging                                    │
│                                                                            │
│ 2. Consider Resources:                                                     │
│    • Training data size                                                    │
│    • Computational budget                                                  │
│    • Latency requirements                                                  │
│    • Model size constraints                                                │
│                                                                            │
│ 3. Progressive Enhancement:                                                │
│    • TF-IDF → Word embeddings → LSTM → Transformers                        │
│    • Only increase complexity if justified by performance gains            │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ DATA PREPARATION                                                           │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ 1. Data Quality:                                                           │
│    • Clean and deduplicate data                                            │
│    • Handle class imbalance                                                │
│    • Validate annotations                                                  │
│                                                                            │
│ 2. Train/Dev/Test Split:                                                   │
│    • Keep test set separate                                                │
│    • Use stratified splits for classification                              │
│    • Consider temporal splits for time-sensitive data                      │
│                                                                            │
│ 3. Preprocessing:                                                          │
│    • Document all preprocessing steps                                      │
│    • Apply same preprocessing to train and inference                       │
│    • Version your preprocessing pipeline                                   │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ TRAINING AND EVALUATION                                                    │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ 1. Training:                                                               │
│    • Use cross-validation for small datasets                               │
│    • Monitor training/validation curves (detect overfitting)               │
│    • Save checkpoints                                                      │
│    • Use early stopping                                                    │
│                                                                            │
│ 2. Evaluation:                                                             │
│    • Use multiple metrics (accuracy, F1, precision, recall)                │
│    • Evaluate on diverse test sets                                         │
│    • Analyze errors qualitatively                                          │
│    • Test edge cases                                                       │
│                                                                            │
│ 3. Model Selection:                                                        │
│    • Ensemble different models                                             │
│    • Consider inference speed vs accuracy trade-off                        │
│    • A/B test in production                                                │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ DEPLOYMENT                                                                 │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ 1. Model Optimization:                                                     │
│    • Quantization (FP32 → FP16 → INT8)                                     │
│    • Distillation (large model → small model)                              │
│    • Pruning (remove unnecessary weights)                                  │
│    • Use optimized inference engines (ONNX, TensorRT)                      │
│                                                                            │
│ 2. Serving:                                                                │
│    • Use model serving frameworks (TorchServe, TF Serving)                 │
│    • Batch requests when possible                                          │
│    • Cache frequent inputs                                                 │
│    • Monitor latency and throughput                                        │
│                                                                            │
│ 3. Monitoring:                                                             │
│    • Track model performance over time                                     │
│    • Detect data drift                                                     │
│    • Log failures and edge cases                                           │
│    • Set up alerts for degraded performance                                │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ COMMON PITFALLS                                                            │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ ❌ Training on test data (data leakage)                                     │
│ ❌ Not handling class imbalance                                             │
│ ❌ Over-preprocessing (losing important information)                        │
│ ❌ Not versioning models and data                                           │
│ ❌ Optimizing for accuracy only (ignoring fairness, latency)                │
│ ❌ Not testing on real-world data                                           │
│ ❌ Deploying without proper monitoring                                      │
│ ❌ Ignoring model biases                                                    │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ RECOMMENDED TOOLS & LIBRARIES                                              │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Core Libraries:                                                            │
│   • Transformers (Hugging Face): Pre-trained models                        │
│   • spaCy: Production-ready NLP                                            │
│   • NLTK: Educational and prototyping                                      │
│   • Gensim: Topic modeling and embeddings                                  │
│                                                                            │
│ Deep Learning:                                                             │
│   • PyTorch / TensorFlow: Model development                                │
│   • PyTorch Lightning: Training abstractions                               │
│   • FastAI: High-level deep learning                                       │
│                                                                            │
│ Experiment Tracking:                                                       │
│   • Weights & Biases (wandb)                                               │
│   • MLflow                                                                 │
│   • TensorBoard                                                            │
│                                                                            │
│ Deployment:                                                                │
│   • TorchServe / TF Serving: Model serving                                 │
│   • ONNX: Model interchange format                                         │
│   • FastAPI: API development                                               │
│   • Docker: Containerization                                               │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
    """)


def main():
    """
    Run all advanced topics demonstrations.
    """
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + " " * 23 + "ADVANCED NLP TOPICS" + " " * 36 + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)

    demonstrate_ner()
    demonstrate_qa()
    demonstrate_summarization()
    demonstrate_best_practices()

    print("\n\n" + "=" * 80)
    print("CONGRATULATIONS!")
    print("=" * 80)

    print("""
You've completed the NLP learning journey from basics to advanced topics!

📚 What You've Learned:

01. Basics: Tokenization, text fundamentals
02. Preprocessing: Cleaning, normalization, stemming/lemmatization
03. Traditional Methods: BoW, TF-IDF, N-grams, classical ML
04. Word Embeddings: Word2Vec, GloVe, FastText
05. Neural Methods: RNNs, LSTMs, GRUs, Seq2Seq
06. Transformers: BERT, GPT, attention mechanism
07. Advanced Topics: NER, QA, summarization, best practices

🚀 Next Steps:

1. Practice with Real Datasets:
   - Kaggle competitions
   - UCI ML Repository
   - Papers With Code leaderboards

2. Build Projects:
   - Sentiment analysis on reviews
   - Chatbot for specific domain
   - Text summarization tool
   - Named entity recognition system

3. Stay Updated:
   - Follow AI/NLP conferences (ACL, EMNLP, NeurIPS)
   - Read papers on arXiv
   - Join NLP communities (r/MachineLearning, Hugging Face forums)

4. Specialize:
   - Multilingual NLP
   - Low-resource languages
   - Domain-specific applications (medical, legal)
   - Responsible AI and fairness

Remember: The field is evolving rapidly. Keep learning and experimenting!

📖 See NLP_CHALLENGES.md for detailed discussion of common challenges.
📖 See README.md for full repository overview and resources.
    """)


if __name__ == "__main__":
    main()
