"""
Transformers: BERT, GPT, and Modern NLP

Attention-based models that have become the standard in NLP.

Key Concepts:
- Self-attention mechanism
- Transformer architecture
- BERT (Bidirectional Encoder)
- GPT (Autoregressive Decoder)
- Fine-tuning and transfer learning
"""

from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
    pipeline, BertTokenizer, BertModel, GPT2Tokenizer, GPT2LMHeadModel
)
import torch


def demonstrate_attention():
    """
    Explain attention mechanism.
    """
    print("=" * 80)
    print("ATTENTION MECHANISM")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ SELF-ATTENTION MECHANISM                                                   │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Key Idea: Each word attends to all other words in the sequence            │
│                                                                            │
│ For each word:                                                             │
│   1. Create Query (Q), Key (K), and Value (V) vectors                      │
│   2. Compute attention scores: Q · K^T                                     │
│   3. Apply softmax to get attention weights                                │
│   4. Weighted sum of Values                                                │
│                                                                            │
│ Formula:                                                                   │
│   Attention(Q, K, V) = softmax(QK^T / √d_k) V                              │
│                                                                            │
│ where d_k is the dimension of key vectors (scaling factor)                 │
│                                                                            │
│ Example: "The cat sat on the mat"                                          │
│                                                                            │
│   When processing "sat":                                                   │
│     - High attention to "cat" (subject)                                    │
│     - Medium attention to "on" (preposition)                               │
│     - Lower attention to "the" (less relevant)                             │
│                                                                            │
│ Benefits:                                                                  │
│   ✓ Parallel processing (no sequential dependency)                         │
│   ✓ Direct connections between all words                                   │
│   ✓ No distance decay (unlike RNN)                                         │
│   ✓ Captures long-range dependencies                                       │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ MULTI-HEAD ATTENTION                                                       │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Instead of one attention, use multiple attention "heads" in parallel       │
│                                                                            │
│ Each head can learn different aspects:                                     │
│   • Head 1: Syntactic dependencies (subject-verb)                          │
│   • Head 2: Semantic relationships (synonyms)                              │
│   • Head 3: Positional information (nearby words)                          │
│   • etc.                                                                   │
│                                                                            │
│ Formula:                                                                   │
│   MultiHead(Q,K,V) = Concat(head_1, ..., head_h) W^O                       │
│   where head_i = Attention(QW^Q_i, KW^K_i, VW^V_i)                         │
│                                                                            │
│ Benefits:                                                                  │
│   ✓ Learn multiple types of relationships                                  │
│   ✓ More expressive than single attention                                  │
│   ✓ Typical: 8-12 heads in practice                                        │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ TRANSFORMER ARCHITECTURE                                                   │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Encoder Layer:                                                             │
│   Input                                                                    │
│     ↓                                                                      │
│   Multi-Head Attention                                                     │
│     ↓                                                                      │
│   Add & Normalize                                                          │
│     ↓                                                                      │
│   Feed-Forward Network                                                     │
│     ↓                                                                      │
│   Add & Normalize                                                          │
│     ↓                                                                      │
│   Output                                                                   │
│                                                                            │
│ Decoder Layer: (Similar but with extra masked attention)                   │
│   Input                                                                    │
│     ↓                                                                      │
│   Masked Multi-Head Attention                                              │
│     ↓                                                                      │
│   Add & Normalize                                                          │
│     ↓                                                                      │
│   Cross-Attention (to encoder output)                                      │
│     ↓                                                                      │
│   Add & Normalize                                                          │
│     ↓                                                                      │
│   Feed-Forward Network                                                     │
│     ↓                                                                      │
│   Add & Normalize                                                          │
│     ↓                                                                      │
│   Output                                                                   │
│                                                                            │
│ Key Components:                                                            │
│   • Positional Encoding: Add position information                          │
│   • Residual Connections: Add & Normalize                                  │
│   • Layer Normalization: Stabilize training                                │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
    """)


def demonstrate_bert():
    """
    Demonstrate BERT usage.
    """
    print("\n\n" + "=" * 80)
    print("BERT (Bidirectional Encoder Representations from Transformers)")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ BERT OVERVIEW                                                              │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Architecture: Encoder-only Transformer (bidirectional)                     │
│                                                                            │
│ Pre-training Tasks:                                                        │
│   1. Masked Language Modeling (MLM)                                        │
│      - Randomly mask 15% of words                                          │
│      - Predict masked words using context                                  │
│      - Example: "The [MASK] sat on the mat" → "cat"                        │
│                                                                            │
│   2. Next Sentence Prediction (NSP)                                        │
│      - Predict if sentence B follows sentence A                            │
│      - Helps understand sentence relationships                             │
│                                                                            │
│ Model Variants:                                                            │
│   • BERT-Base: 110M parameters, 12 layers, 768 hidden size                 │
│   • BERT-Large: 340M parameters, 24 layers, 1024 hidden size               │
│                                                                            │
│ Key Features:                                                              │
│   ✓ Bidirectional context (sees both left and right)                       │
│   ✓ Contextual embeddings (same word, different vectors)                   │
│   ✓ Pre-trained on huge corpus (books, Wikipedia)                          │
│   ✓ Fine-tunable for downstream tasks                                      │
│                                                                            │
│ Applications:                                                              │
│   • Text Classification                                                    │
│   • Named Entity Recognition                                               │
│   • Question Answering                                                     │
│   • Sentence Similarity                                                    │
│                                                                            │
│ Limitations:                                                               │
│   ⚠ Not designed for text generation                                       │
│   ⚠ Fixed maximum sequence length (512 tokens)                             │
│   ⚠ Large model size (memory intensive)                                    │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
    """)

    print("\nPractical Examples:\n")
    print("-" * 80)

    try:
        # 1. Feature extraction
        print("\n1. BERT FOR FEATURE EXTRACTION")
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        model = BertModel.from_pretrained('bert-base-uncased')

        text = "Natural language processing with BERT is amazing!"
        inputs = tokenizer(text, return_tensors='pt')

        with torch.no_grad():
            outputs = model(**inputs)

        last_hidden_states = outputs.last_hidden_state
        print(f"Text: {text}")
        # (batch, seq_len, hidden_size)
        print(f"Output shape: {last_hidden_states.shape}")
        print(f"Hidden size: {last_hidden_states.shape[-1]}")

        # 2. Sentiment analysis
        print("\n2. BERT FOR SENTIMENT ANALYSIS")
        classifier = pipeline(
            "sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

        texts = [
            "I love this product! It's amazing!",
            "This is terrible. Waste of money.",
            "It's okay, not great but not bad either."
        ]

        results = classifier(texts)
        for text, result in zip(texts, results):
            print(f"\nText: {text}")
            print(
                f"Sentiment: {result['label']} (confidence: {result['score']:.2%})")

        # 3. Fill mask
        print("\n3. BERT FOR FILL-MASK")
        fill_mask = pipeline("fill-mask", model="bert-base-uncased")

        sentence = "The capital of France is [MASK]."
        results = fill_mask(sentence)

        print(f"\nSentence: {sentence}")
        print("Top predictions:")
        for result in results[:5]:
            print(
                f"  {result['token_str']:<15} (score: {result['score']:.4f})")

    except Exception as e:
        print(f"\nError loading models: {e}")
        print("Models require internet connection for first-time download")


def demonstrate_gpt():
    """
    Demonstrate GPT concepts and usage.
    """
    print("\n\n" + "=" * 80)
    print("GPT (Generative Pre-trained Transformer)")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ GPT OVERVIEW                                                               │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Architecture: Decoder-only Transformer (autoregressive)                    │
│                                                                            │
│ Pre-training Task:                                                         │
│   • Language Modeling: Predict next word given previous words              │
│   • Example: "The cat sat" → "on"                                          │
│   • Left-to-right generation (can't see future)                            │
│                                                                            │
│ Model Evolution:                                                           │
│   • GPT-1: 117M parameters                                                 │
│   • GPT-2: 1.5B parameters                                                 │
│   • GPT-3: 175B parameters                                                 │
│   • GPT-4: ~1.7T parameters (estimated)                                    │
│                                                                            │
│ Key Features:                                                              │
│   ✓ Excellent at text generation                                           │
│   ✓ Few-shot/zero-shot learning                                            │
│   ✓ Handles various tasks with prompting                                   │
│   ✓ More natural for generation than BERT                                  │
│                                                                            │
│ Applications:                                                              │
│   • Text Generation                                                        │
│   • Chatbots and Dialogue                                                  │
│   • Code Generation                                                        │
│   • Creative Writing                                                       │
│   • Question Answering (with prompts)                                      │
│                                                                            │
│ Limitations:                                                               │
│   ⚠ Only sees left context (unidirectional)                                │
│   ⚠ Can generate incorrect information                                     │
│   ⚠ Expensive to run (especially GPT-3/4)                                  │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
    """)

    print("\nPractical Example:\n")
    print("-" * 80)

    try:
        print("\nGPT-2 TEXT GENERATION")
        tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        model = GPT2LMHeadModel.from_pretrained('gpt2')

        prompt = "Natural language processing is"
        inputs = tokenizer(prompt, return_tensors='pt')

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                inputs['input_ids'],
                max_length=50,
                num_return_sequences=3,
                temperature=0.8,
                do_sample=True,
                top_k=50
            )

        print(f"Prompt: '{prompt}'")
        print("\nGenerated continuations:")
        for i, output in enumerate(outputs, 1):
            text = tokenizer.decode(output, skip_special_tokens=True)
            print(f"\n{i}. {text}")

    except Exception as e:
        print(f"\nError loading model: {e}")


def demonstrate_other_models():
    """
    Showcase other important transformer models.
    """
    print("\n\n" + "=" * 80)
    print("OTHER IMPORTANT TRANSFORMER MODELS")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ T5 (Text-to-Text Transfer Transformer)                                     │
├────────────────────────────────────────────────────────────────────────────┤
│ • Treats every NLP task as text-to-text                                    │
│ • Input: "translate English to German: Hello"                              │
│ • Output: "Hallo"                                                          │
│ • Unified framework for all tasks                                          │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ RoBERTa (Robustly Optimized BERT)                                          │
├────────────────────────────────────────────────────────────────────────────┤
│ • BERT with better training                                                │
│ • Removes NSP task                                                         │
│ • Larger batches, more data                                                │
│ • Generally better than BERT                                               │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ ALBERT (A Lite BERT)                                                       │
├────────────────────────────────────────────────────────────────────────────┤
│ • Parameter sharing across layers                                          │
│ • Much smaller than BERT                                                   │
│ • Similar performance with fewer parameters                                │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ XLNet                                                                      │
├────────────────────────────────────────────────────────────────────────────┤
│ • Autoregressive pre-training (like GPT)                                   │
│ • Permutation language modeling                                            │
│ • Outperforms BERT on many tasks                                           │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ ELECTRA                                                                    │
├────────────────────────────────────────────────────────────────────────────┤
│ • More efficient pre-training                                              │
│ • Replaced token detection instead of masking                              │
│ • Faster and more sample-efficient                                         │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ Longformer, BigBird                                                        │
├────────────────────────────────────────────────────────────────────────────┤
│ • Handle longer sequences (4096+ tokens)                                   │
│ • Sparse attention mechanisms                                              │
│ • Good for documents, papers                                               │
└────────────────────────────────────────────────────────────────────────────┘
    """)


def main():
    """
    Run all transformer demonstrations.
    """
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + " " * 25 + "TRANSFORMERS IN NLP" + " " * 35 + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)

    demonstrate_attention()
    demonstrate_bert()
    demonstrate_gpt()
    demonstrate_other_models()

    print("\n\n" + "=" * 80)
    print("SUMMARY: BERT VS GPT")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ COMPARISON                                                                 │
├───────────────────┬────────────────────────────┬───────────────────────────┤
│ Feature           │ BERT                       │ GPT                       │
├───────────────────┼────────────────────────────┼───────────────────────────┤
│ Architecture      │ Encoder-only               │ Decoder-only              │
│ Direction         │ Bidirectional              │ Left-to-right             │
│ Pre-training      │ Masked LM + NSP            │ Language Modeling         │
│ Best for          │ Understanding              │ Generation                │
│ Context           │ Full sentence              │ Previous words only       │
│ Applications      │ Classification, NER, QA    │ Text generation, chat     │
│ Fine-tuning       │ Task-specific head         │ Prompt engineering        │
└───────────────────┴────────────────────────────┴───────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ KEY TAKEAWAYS                                                              │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ ✓ Transformers revolutionized NLP with attention mechanism                 │
│ ✓ No sequential processing → faster training (parallelizable)              │
│ ✓ Better at capturing long-range dependencies                              │
│ ✓ Transfer learning: pre-train once, fine-tune for many tasks              │
│ ✓ State-of-the-art on virtually all NLP benchmarks                         │
│                                                                            │
│ Use BERT when:                                                             │
│   • Understanding/classification tasks                                     │
│   • Need bidirectional context                                             │
│   • Tasks: sentiment, NER, QA, similarity                                  │
│                                                                            │
│ Use GPT when:                                                              │
│   • Text generation needed                                                 │
│   • Few-shot learning                                                      │
│   • Tasks: completion, dialogue, creative writing                          │
│                                                                            │
│ Modern Trend:                                                              │
│   • Larger models (billions of parameters)                                 │
│   • Instruction tuning (ChatGPT, GPT-4)                                    │
│   • Multi-modal models (text + images)                                     │
│   • Efficient variants (DistilBERT, ALBERT)                                │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

→ Proceed to 07_advanced_topics for real-world applications
    """)


if __name__ == "__main__":
    main()
