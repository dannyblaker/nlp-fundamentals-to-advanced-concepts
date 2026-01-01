"""
Neural Methods for NLP: RNNs, LSTMs, GRUs, Seq2Seq

Deep learning architectures for sequential data.

Key Concepts:
- Recurrent Neural Networks (RNN)
- Long Short-Term Memory (LSTM)
- Gated Recurrent Units (GRU)
- Sequence-to-Sequence models
- Attention mechanism
"""

import torch
import torch.nn as nn
import numpy as np


class SimpleRNN(nn.Module):
    """
    Simple RNN for text classification.

    Architecture:
    - Embedding layer
    - RNN layer
    - Fully connected output layer

    Benefits:
    - Handles variable-length sequences
    - Shares parameters across time steps
    - Can learn temporal patterns

    Shortcomings:
    - Vanishing gradient problem
    - Difficulty learning long-range dependencies
    - Sequential processing (slow)
    """

    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super(SimpleRNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, text):
        embedded = self.embedding(text)
        output, hidden = self.rnn(embedded)
        # Use the last hidden state
        return self.fc(hidden.squeeze(0))


class LSTMClassifier(nn.Module):
    """
    LSTM for text classification.

    Benefits over RNN:
    - Solves vanishing gradient problem
    - Can learn long-range dependencies
    - Better performance in practice

    Architecture:
    - Cell state: Long-term memory
    - Hidden state: Short-term memory
    - Gates: Forget, Input, Output

    Shortcomings:
    - More complex than RNN
    - More parameters (slower training)
    - Still sequential (can't parallelize)
    """

    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers=1, bidirectional=False, dropout=0.5):
        super(LSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            bidirectional=bidirectional,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )
        self.fc = nn.Linear(
            hidden_dim * 2 if bidirectional else hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text):
        embedded = self.dropout(self.embedding(text))
        output, (hidden, cell) = self.lstm(embedded)

        # Concatenate final forward and backward hidden states
        if self.lstm.bidirectional:
            hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        else:
            hidden = hidden[-1, :, :]

        return self.fc(self.dropout(hidden))


class GRUClassifier(nn.Module):
    """
    GRU for text classification.

    Benefits:
    - Simpler than LSTM (fewer parameters)
    - Often performs similarly to LSTM
    - Faster training than LSTM

    Architecture:
    - Reset gate: Controls how much past info to forget
    - Update gate: Controls how much new info to add

    Differences from LSTM:
    - No separate cell state
    - Fewer parameters
    - Often preferred when computational resources are limited
    """

    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers=1, bidirectional=False, dropout=0.5):
        super(GRUClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            bidirectional=bidirectional,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )
        self.fc = nn.Linear(
            hidden_dim * 2 if bidirectional else hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text):
        embedded = self.dropout(self.embedding(text))
        output, hidden = self.gru(embedded)

        if self.gru.bidirectional:
            hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        else:
            hidden = hidden[-1, :, :]

        return self.fc(self.dropout(hidden))


def demonstrate_architectures():
    """
    Demonstrate neural architecture concepts.
    """
    print("=" * 80)
    print("NEURAL METHODS FOR NLP")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ RECURRENT NEURAL NETWORKS (RNN)                                            │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Architecture:                                                              │
│   Input → Embedding → RNN → Output                                         │
│                        ↑                                                   │
│                        └── (Hidden State loops back)                       │
│                                                                            │
│ Key Idea: Maintain hidden state that gets updated at each time step       │
│                                                                            │
│ Formula:                                                                   │
│   h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + b)                              │
│   output_t = W_ho * h_t                                                    │
│                                                                            │
│ Benefits:                                                                  │
│   ✓ Handles sequences of any length                                        │
│   ✓ Parameter sharing across time steps                                    │
│   ✓ Can theoretically learn long-range dependencies                        │
│                                                                            │
│ Shortcomings:                                                              │
│   ⚠ Vanishing/exploding gradients                                          │
│   ⚠ Difficulty with long sequences in practice                             │
│   ⚠ Sequential processing (can't parallelize)                              │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ LONG SHORT-TERM MEMORY (LSTM)                                              │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Architecture:                                                              │
│   Cell State (long-term memory)                                            │
│   Hidden State (short-term memory)                                         │
│   3 Gates: Forget, Input, Output                                           │
│                                                                            │
│ Key Idea: Use gates to control information flow                           │
│                                                                            │
│ Gates:                                                                     │
│   1. Forget Gate: Decides what to forget from cell state                   │
│      f_t = σ(W_f * [h_{t-1}, x_t] + b_f)                                   │
│                                                                            │
│   2. Input Gate: Decides what new information to store                     │
│      i_t = σ(W_i * [h_{t-1}, x_t] + b_i)                                   │
│      C̃_t = tanh(W_C * [h_{t-1}, x_t] + b_C)                                │
│                                                                            │
│   3. Output Gate: Decides what to output                                   │
│      o_t = σ(W_o * [h_{t-1}, x_t] + b_o)                                   │
│                                                                            │
│ Cell State Update:                                                         │
│   C_t = f_t * C_{t-1} + i_t * C̃_t                                          │
│   h_t = o_t * tanh(C_t)                                                    │
│                                                                            │
│ Benefits:                                                                  │
│   ✓ Solves vanishing gradient problem                                      │
│   ✓ Can learn very long-range dependencies                                 │
│   ✓ State-of-the-art for sequence tasks (before Transformers)              │
│                                                                            │
│ Shortcomings:                                                              │
│   ⚠ More complex than RNN (4x parameters)                                  │
│   ⚠ Slower training                                                        │
│   ⚠ Still sequential processing                                            │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ GATED RECURRENT UNIT (GRU)                                                 │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Architecture:                                                              │
│   Simplified LSTM with 2 gates instead of 3                                │
│   No separate cell state                                                   │
│                                                                            │
│ Gates:                                                                     │
│   1. Reset Gate: Controls how much past info to use                        │
│      r_t = σ(W_r * [h_{t-1}, x_t])                                         │
│                                                                            │
│   2. Update Gate: Controls how much to update hidden state                 │
│      z_t = σ(W_z * [h_{t-1}, x_t])                                         │
│                                                                            │
│ Hidden State Update:                                                       │
│   h̃_t = tanh(W * [r_t * h_{t-1}, x_t])                                     │
│   h_t = (1 - z_t) * h_{t-1} + z_t * h̃_t                                    │
│                                                                            │
│ Benefits:                                                                  │
│   ✓ Simpler than LSTM (fewer parameters)                                   │
│   ✓ Faster training than LSTM                                              │
│   ✓ Often performs similarly to LSTM                                       │
│   ✓ Good default choice                                                    │
│                                                                            │
│ When to Use GRU vs LSTM:                                                   │
│   • GRU: Smaller datasets, faster training needed                          │
│   • LSTM: Longer sequences, more data available                            │
│   • In practice: Try both!                                                 │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ BIDIRECTIONAL RNN/LSTM/GRU                                                 │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Architecture:                                                              │
│   Forward RNN:  →→→→→                                                      │
│   Backward RNN: ←←←←←                                                      │
│   Concatenate outputs from both directions                                 │
│                                                                            │
│ Benefits:                                                                  │
│   ✓ Access to future context                                               │
│   ✓ Better understanding of each word                                      │
│   ✓ Improved performance on most tasks                                     │
│                                                                            │
│ Shortcomings:                                                              │
│   ⚠ Can't use for online/streaming tasks                                   │
│   ⚠ Twice as many parameters                                               │
│   ⚠ Slower training                                                        │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────────────────────┐
│ SEQUENCE-TO-SEQUENCE (SEQ2SEQ)                                             │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ Architecture:                                                              │
│   Input Sequence → Encoder → Context Vector → Decoder → Output Sequence   │
│                                                                            │
│ Encoder: RNN/LSTM/GRU that processes input sequence                        │
│   - Reads input word by word                                               │
│   - Produces context vector (final hidden state)                           │
│                                                                            │
│ Decoder: RNN/LSTM/GRU that generates output sequence                       │
│   - Initialized with context vector                                        │
│   - Generates output word by word                                          │
│                                                                            │
│ Applications:                                                              │
│   • Machine Translation: English → French                                  │
│   • Text Summarization: Long text → Summary                                │
│   • Chatbots: Question → Answer                                            │
│   • Image Captioning: Image → Text                                         │
│                                                                            │
│ Improvements:                                                              │
│   • Attention Mechanism: Decoder attends to all encoder states             │
│   • Teacher Forcing: Use ground truth as decoder input during training     │
│   • Beam Search: Better decoding strategy                                  │
│                                                                            │
│ Shortcomings:                                                              │
│   ⚠ Information bottleneck (fixed context vector)                          │
│   ⚠ Difficult to learn very long sequences                                 │
│   → Solved by Attention and Transformers!                                  │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
    """)


def demonstrate_usage():
    """
    Demonstrate model usage with PyTorch.
    """
    print("\n" + "=" * 80)
    print("PYTORCH MODEL EXAMPLES")
    print("=" * 80)

    # Model parameters
    vocab_size = 10000
    embedding_dim = 100
    hidden_dim = 256
    output_dim = 2  # Binary classification

    print("\nModel Parameters:")
    print(f"  Vocabulary size: {vocab_size:,}")
    print(f"  Embedding dimension: {embedding_dim}")
    print(f"  Hidden dimension: {hidden_dim}")
    print(f"  Output dimension: {output_dim} (binary classification)")

    # Create models
    print("\n" + "-" * 80)
    print("1. SIMPLE RNN")
    print("-" * 80)
    rnn_model = SimpleRNN(vocab_size, embedding_dim, hidden_dim, output_dim)
    rnn_params = sum(p.numel() for p in rnn_model.parameters())
    print(f"Parameters: {rnn_params:,}")
    print(f"Model:\n{rnn_model}")

    print("\n" + "-" * 80)
    print("2. LSTM")
    print("-" * 80)
    lstm_model = LSTMClassifier(
        vocab_size, embedding_dim, hidden_dim, output_dim, bidirectional=False)
    lstm_params = sum(p.numel() for p in lstm_model.parameters())
    print(f"Parameters: {lstm_params:,}")
    print(
        f"Parameter increase vs RNN: {100 * (lstm_params / rnn_params - 1):.1f}%")

    print("\n" + "-" * 80)
    print("3. BIDIRECTIONAL LSTM")
    print("-" * 80)
    bilstm_model = LSTMClassifier(
        vocab_size, embedding_dim, hidden_dim, output_dim, bidirectional=True)
    bilstm_params = sum(p.numel() for p in bilstm_model.parameters())
    print(f"Parameters: {bilstm_params:,}")
    print(
        f"Parameter increase vs LSTM: {100 * (bilstm_params / lstm_params - 1):.1f}%")

    print("\n" + "-" * 80)
    print("4. GRU")
    print("-" * 80)
    gru_model = GRUClassifier(
        vocab_size, embedding_dim, hidden_dim, output_dim)
    gru_params = sum(p.numel() for p in gru_model.parameters())
    print(f"Parameters: {gru_params:,}")
    print(f"Ratio GRU/LSTM: {gru_params / lstm_params:.2f}x (GRU is smaller)")

    # Forward pass example
    print("\n" + "=" * 80)
    print("FORWARD PASS EXAMPLE")
    print("=" * 80)

    batch_size = 4
    seq_length = 20

    # Create dummy input
    dummy_input = torch.randint(0, vocab_size, (batch_size, seq_length))
    print(f"\nInput shape: {dummy_input.shape} (batch_size, seq_length)")

    # Forward pass
    with torch.no_grad():
        output = lstm_model(dummy_input)

    print(f"Output shape: {output.shape} (batch_size, output_dim)")
    print(f"\nExample output (logits):\n{output}")

    # Apply softmax to get probabilities
    probs = torch.softmax(output, dim=1)
    print(f"\nProbabilities:\n{probs}")


def main():
    """
    Run all neural methods demonstrations.
    """
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + " " * 20 + "NEURAL METHODS FOR NLP" + " " * 37 + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)

    demonstrate_architectures()
    demonstrate_usage()

    print("\n\n" + "=" * 80)
    print("KEY TAKEAWAYS")
    print("=" * 80)

    print("""
┌────────────────────────────────────────────────────────────────────────────┐
│ SUMMARY                                                                    │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│ RNN → LSTM → GRU → Bidirectional → Seq2Seq → Attention → Transformers     │
│                                                                            │
│ Evolution:                                                                 │
│   1. RNN: First sequential model (vanishing gradients)                     │
│   2. LSTM: Solved vanishing gradients (complex)                            │
│   3. GRU: Simplified LSTM (good trade-off)                                 │
│   4. Bidirectional: See future context (better performance)                │
│   5. Attention: Focus on relevant parts (breakthrough!)                    │
│   6. Transformers: Parallel processing (current SOTA)                      │
│                                                                            │
│ When to Use:                                                               │
│   • RNN: Educational purposes, very simple tasks                           │
│   • LSTM/GRU: Sequence modeling, time series, when data is limited         │
│   • Bidirectional: When full sequence is available                         │
│   • Transformers: When you have enough data and compute (preferred!)       │
│                                                                            │
│ Performance Expectations:                                                  │
│   • RNN: Baseline (70-75% on sentiment analysis)                           │
│   • LSTM/GRU: Good (80-85%)                                                │
│   • BiLSTM/BiGRU: Better (83-88%)                                          │
│   • Transformers: Best (90-95%+)                                           │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

✓ LSTMs and GRUs are still useful for:
  - Small datasets
  - Real-time/streaming applications
  - Resource-constrained environments
  - Time series prediction

✓ But for most NLP tasks, Transformers are now preferred!

→ Proceed to 06_transformers to learn about modern architectures
    """)


if __name__ == "__main__":
    main()
