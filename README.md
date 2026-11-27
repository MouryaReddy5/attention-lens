# Attention Lens

**Live demo: https://mouryareddy5.github.io/attention-lens/**

See how multi-head self-attention distributes weight over your own sentence, and how the choice of positional encoding reshapes it.

![Attention Lens screenshot](docs/screenshot.jpg)

## What it does

- Type any sentence and see the attention matrix for each of 4 heads, plus their average.
- Switch positional encoding between **none**, **sinusoidal** (original Transformer), **RoPE** (rotary) and **ALiBi** (linear distance bias).
- Toggle the **causal mask**, adjust **temperature** and the strength of the **content** signal.
- Click any token to see which tokens it attends to most.

## How it works

| Piece | Implementation |
|---|---|
| Token embeddings | Hashed character trigrams (d = 32), so repeated or similar words get similar vectors |
| Projections | Per-head fixed random matrices, d_head = 8, with W_Q = W_K so heads measure similarity |
| Attention | softmax(QKᵀ / √d_head) with optional causal mask and temperature |
| Sinusoidal | Fixed sin/cos position vector added to embeddings before projection |
| RoPE | Queries and keys rotated by position × θᵢ; each head uses a different base (10, 40, 160, 640) |
| ALiBi | Score bias −m·\|i − j\| with per-head slopes 1, ½, ¼, ⅛ |

The heads are untrained on purpose: with content held fixed, every difference you see between modes comes from the positional scheme alone.

## Tech

Plain HTML, CSS and JavaScript. No dependencies, no build step, no server. Hosted on GitHub Pages.

## Run locally

```bash
python3 -m http.server
```

Then open http://localhost:8000.

## References

- Vaswani et al., *Attention Is All You Need* (2017)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)
- Press et al., *Train Short, Test Long: Attention with Linear Biases* (2021)

Part of [Mourya Reddy's portfolio](https://mouryareddy5.github.io/).
