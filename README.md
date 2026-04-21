# LLM Training & Validation Loss — From Scratch in PyTorch

A comprehensive, educational notebook that walks through building a GPT-style Large Language Model from the ground up, covering everything from raw text tokenization to computing training and validation loss.

---

## 📖 Overview

This notebook provides a step-by-step implementation of a GPT-2-scale language model (~124M parameters) using PyTorch. It is designed for learners who want to understand the internals of modern LLMs rather than treating them as black boxes. Each concept is explained with annotated code, diagrams, and inline notes.

---

## 🗂️ Notebook Structure

### 1. Tokenization
- Reading raw text (Edith Wharton's *The Verdict*)
- Building a simple regex-based tokenizer (`SimpleTokenizerV1`)
- Handling unknown words with `<|unk|>` and `<|endoftext|>` special tokens (`SimpleTokenizerV2`)
- **Byte Pair Encoding (BPE)** using OpenAI's `tiktoken` library (GPT-2 tokenizer)
- Vocabulary size comparison across GPT-2, GPT-3, and GPT-4

### 2. Creating Input–Target Pairs
- Sliding window approach for next-word prediction
- Building a custom PyTorch `Dataset` (`GPTDatasetV1`) and `DataLoader`

### 3. Token & Positional Embeddings
- Token embedding lookup layers
- Absolute positional embeddings
- Combining token + positional embeddings into the final input representation

### 4. Attention Mechanisms
- **Simple self-attention** (dot-product, softmax normalization)
- **Self-attention with trainable weights** — Query, Key, Value matrices
- Why attention scores are scaled by √(dimension)
- **Causal (masked) attention** — hiding future tokens
- Dropout regularization on attention weights
- **Multi-head attention** — both a wrapper class and an efficient weight-split implementation

### 5. GPT Model Architecture (built part by part)
| Part | Component |
|------|-----------|
| 1 | Dummy GPT model skeleton |
| 2 | Layer Normalization |
| 3 | GELU activation & FeedForward network |
| 4 | Shortcut (residual) connections |
| 5 | Full Transformer Block |
| 6 | Complete `GPTModel` class |
| 7 | Text generation (`generate_text_simple`) |

### 6. Evaluating the Model
- Cross-entropy loss calculation
- Perplexity metric
- Train/validation split of the dataset
- `calc_loss_batch` and `calc_loss_loader` utility functions
- GPU/CPU device-agnostic training setup

---

## ⚙️ Configuration

The model is configured with a dictionary matching the GPT-2 124M architecture (with a reduced context length for educational use):

```python
GPT_CONFIG_124M = {
    "vocab_size": 50257,     # BPE vocabulary size
    "context_length": 256,   # Shortened from original 1024
    "emb_dim": 768,          # Embedding dimension
    "n_heads": 12,           # Number of attention heads
    "n_layers": 12,          # Number of transformer layers
    "drop_rate": 0.1,        # Dropout rate
    "qkv_bias": False        # No bias in QKV projections
}
```

> The context length is reduced to 256 (from GPT-2's original 1024) so the notebook runs comfortably on consumer hardware, including laptops without a GPU.

---

## 🔑 Key Classes Implemented

| Class | Description |
|---|---|
| `SimpleTokenizerV1` | Basic regex tokenizer with encode/decode |
| `SimpleTokenizerV2` | Extends V1 with `<\|unk\|>` and `<\|endoftext\|>` support |
| `GPTDatasetV1` | PyTorch `Dataset` with sliding window chunking |
| `SelfAttention_v1/v2` | Self-attention with trainable weight matrices |
| `CausalAttention` | Self-attention with causal masking and dropout |
| `MultiHeadAttentionWrapper` | Multi-head via stacked `CausalAttention` heads |
| `MultiHeadAttention` | Efficient single-pass multi-head implementation |
| `LayerNorm` | Custom layer normalization with learnable scale/shift |
| `GELU` | GELU activation function (GPT-2 approximation) |
| `FeedForward` | Two-layer MLP with 4× expansion + GELU |
| `TransformerBlock` | Full transformer block with pre-LayerNorm and residual connections |
| `GPTModel` | Complete GPT-2 style model |

---

## 📦 Requirements

```bash
pip install torch tiktoken
```

| Package | Purpose |
|---|---|
| `torch` | Neural network framework |
| `tiktoken` | OpenAI's BPE tokenizer |
| `matplotlib` | Visualizations (embeddings, activation functions) |
| `numpy` | Variance analysis utilities |

---

## 🚀 Getting Started

1. Clone this repository and open the notebook:
   ```bash
   jupyter notebook LLM_Training_Validation_Loss.ipynb
   ```

2. The notebook will automatically download the training text (*The Verdict* by Edith Wharton) if not already present.

3. Run cells sequentially — each section builds on the previous one.

---

## 📊 What You'll See at the End

After running the full notebook, you'll compute training and validation cross-entropy loss for an untrained GPT model, establishing the baseline before training begins:

```
Training loss:   ~10.98
Validation loss: ~10.98
```

Both losses start high (near `ln(vocab_size) ≈ 10.82`) since the model weights are randomly initialized — exactly as expected before any training.

---

## 📝 Notes

- **Weight tying**: The original GPT-2 shares token embedding weights with the output projection layer, reducing the effective parameter count from ~163M to ~124M. This notebook uses separate layers for better training performance.
- **Dataset size**: Only ~5,145 tokens are used for training. This is intentional for educational speed; real LLMs train on billions of tokens.
- **GPU support**: The code is device-agnostic. If a CUDA GPU is available, it will be used automatically.
