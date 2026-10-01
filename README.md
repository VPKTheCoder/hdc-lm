# HDC-LM — Hyperdimensional Computing Language Model (research prototype)

We are testing whether an HDC-based language model can learn language and
demonstrate competitive capability-per-parameter versus a conventional
Transformer at matched parameter budgets. No outcome is assumed; experiments decide.

## 1. What is HDC?

Hyperdimensional Computing (a.k.a. Vector Symbolic Architectures) represents
concepts as long, distributed vectors ("hypervectors") `H ∈ R^D` (here `D`
is configurable, default 1024) and composes them with a small algebra:

| Op | Meaning | v0 implementation |
|----|---------|-------------------|
| **Binding** `⊗` | associate two items (e.g. token × position) | `bind(a,b) = a * b` (element-wise, differentiable) |
| **Bundling** `⊕` | superpose a set into a memory trace | `bundle(...) = Σ(...)` with optional L2 norm (differentiable) |
| **Permutation** `P` | encode order/position | `permute(x) = roll(x, shift)` — deterministic, invertible, differentiable |
| **Similarity** | query memory | cosine similarity / normalized dot product |

Classical HDC uses binary/bipolar vectors with `sign()`; we deliberately use
**continuous-valued hypervectors** in v0 because `sign()` blocks gradients.
Quantization is deferred to later experiments.

## 2. Why this project exists

To run fast, fair, small-scale experiments on the hypothesis:

> "Can an HDC-based LM learn language and eventually demonstrate competitive
> or superior reasoning/capability at the same parameter budget as a Transformer?"

First milestone: a small, fully trainable HDC LM with short iteration cycles —
not a large model, not AGI.

## 3. What makes this model HDC-based?

Pipeline per position `t`:

```
token id → trainable token hypervector H(x_t)      [nn.Embedding]
         → absolute position P^t(H(x_t))            [roll by t]
         → causal discounted bundling s_t = Σ γ^(t-i)·(p_i ⊗ step_code)
         → associative memory MLP (D → memory_size → D)
         → residual + LayerNorm, stacked × num_layers
         → logits = Linear(norm(h_t))
```

Math per `HDCBlock`: with `p_t = P^t(LN(x_t))`, trace
`s_t = γ·s_{t−1} + (p_t ⊗ c)` (causal recurrence, `γ = σ(θ) ∈ (0,1)`
learned per layer, `c` a learned step hypervector), normalized to
`√D` scale, then `h = x + s + MLP(LN(x + s))`. `logit_t` predicts token `t+1`
with cross-entropy `L = −Σ log P(x[t+1] | x[≤t])`.

**Architectural decision:** we do *not* collapse the context into one vector
(that would make next-token prediction nearly impossible). Each position keeps
its own contextualized hypervector `s_t` built only from `i ≤ t`, preserving
sequence information while remaining binding/bundling/permutation-based.

`reasoning_steps=1` is the baseline (single memory pass). Values > 1 are
reserved and currently rejected.

## 4. Install

```powershell
cd hdc-lm
pip install -r requirements.txt
```

CPU works now; CUDA/XPU are used automatically if the installed PyTorch
build supports them. No cloud, no API keys.

## 5. Smoke test

```powershell
python train.py --config configs/hdc_v0.yaml
```

This trains the tiny config (~a few hundred K params, 300 steps) on a small
built-in demo corpus (auto-written to `data.txt` if `--data` is absent),
printing step / train loss / val loss / tokens-sec / params / device /
peak memory, and saving checkpoints to `experiments/checkpoints/`.
With your own text:

```powershell
python train.py --config configs/hdc_v0.yaml --data path\to\file.txt --device auto
```

`--device` accepts `auto | cpu | cuda | xpu` (`auto`: CUDA → XPU → CPU).

## 6. Changing model parameters

Edit `config.yaml` (full defaults) or `configs/hdc_v0.yaml` (tiny smoke).
Every key under `model:` (`dimension`, `context_length`, `num_layers`,
`memory_size`, `reasoning_steps`, `binding`, `bundling`,
`positional_encoding`) is read at runtime — nothing architectural is hardcoded.

```powershell
python evaluate.py --checkpoint experiments/checkpoints/step_300.pt --data data.txt
python benchmark.py --config configs/hdc_v0.yaml
python -m pytest
```

## 7. Future fair comparison (not implemented yet)

Planned layout `models/hdc.py` + `models/transformer.py`, comparing e.g.
~1M vs ~1M, ~5M vs ~5M params with the **same** tokenizer, dataset, token
count, context length, eval data, hardware, and metrics. Neither family will
be deliberately advantaged.

## 8. Limitations

- Character tokenizer (small vocab, longer sequences) — subword later.
- `O(T)` Python-loop recurrence per layer (fine at T ≤ 128; vectorize later).
- Single discounted trace per layer is a simple memory; multi-scale / resonator
  memories are future experiments.
- No Transformer baseline yet by design (this milestone is the HDC baseline).
