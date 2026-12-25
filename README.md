# HDC-LM - Hyperdimensional Computing Language Model (research prototype)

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
| **Permutation** `P` | encode order/position | `permute(x) = roll(x, shift)` - deterministic, invertible, differentiable |
| **Similarity** | query memory | cosine similarity / normalized dot product |

Classical HDC uses binary/bipolar vectors with `sign()`; we deliberately use
**continuous-valued hypervectors** in v0 because `sign()` blocks gradients.
Quantization is deferred to later experiments.

## 2. Why this project exists

To run fast, fair, small-scale experiments on the hypothesis:

> "Can an HDC-based LM learn language and eventually demonstrate competitive
> or superior reasoning/capability at the same parameter budget as a Transformer?"

First milestone: a small, fully trainable HDC LM with short iteration cycles -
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
`positional_encoding`) is read at runtime - nothing architectural is hardcoded.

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

- Character tokenizer (small vocab, longer sequences) - subword later.
- `O(T)` Python-loop recurrence per layer (fine at T ≤ 128; vectorize later).
- Single discounted trace per layer is a simple memory; multi-scale / resonator
  memories are future experiments.
- No Transformer baseline yet by design (this milestone is the HDC baseline).

---

## HDC-LM v0.2: Experimental Evaluation

We are testing which HDC operations contribute to learning and whether the
architecture generalizes beyond memorization. Nothing below is evidence of
general intelligence; low loss on synthetic repetitive data must not be
interpreted as reasoning ability.

### Dataset generation (`synthetic_data.py`)

Seeded, reproducible (`random.Random(seed)` only; regression-tested across
`PYTHONHASHSEED` values). Five task families under `data/synthetic/`:

| Family | Form | Tests |
|---|---|---|
| relational | `X is connected to Y.` | fact retrieval |
| compositional | `E verbs. The noun is adj.` → complete `E verbs the _` | novel combos of familiar parts |
| sequence | `A follows B.` (+ reversed pairs) → `Who follows B?` | order sensitivity |
| multihop | chains `N0 links to N1…` → k-hop target, depths 1-4 | combining relations |
| generalization | held-out combos + novel entities (never in train) | pure pattern application |

Split methodology: `seen=True` items test combinations already present in
train text (retrieval control); `seen=False` items test combinations absent
from train, answerable only by composing in-context premises given at eval
time. `check_leakage()` enforces that no unseen premise paragraph occurs in
train text. Candidates always include same-context distractors, so answer
frequency alone cannot score highly.

```powershell
python synthetic_data.py --out data/synthetic --seed 42
```

### Evaluation (`reason_eval.py`; `evaluate.py` unchanged)

Closed candidate scoring: prompt (premises + query) is encoded once, each
candidate completion is scored by teacher-forced NLL, prediction = argmin
(exact match). Metrics are reported separately, never fused: val loss /
perplexity; accuracy overall, by task, by depth (1-4), seen vs unseen.

### Ablations (`model.py`, all default-off = full HDC)

`no_binding` (identity for `⊗`), `no_permutation` (skip `P^t`),
`no_recurrence` (per-position `s_t`, still causal), `fixed_decay` (constant
γ ∈ {0.5, 0.9, 0.99}), `frozen_embeddings`, `randomized_positions` (fixed
seed-0 random codes instead of rolls). Selected via `model.ablations` in YAML;
9 configs in `configs/ablations/`, all run (27 runs: 9 variants × 3 seeds).
Param differences are reported, not hidden
(fixed decay: −2 trainable total, one/​layer; frozen embeddings: −7040
trainable = 55×128 embedding matrix; randomized positions: buffers, no
param change).

### Fairness

Suite runs share one generated dataset, one tokenizer (trained once on
`train.txt`), one training budget, identical eval items; only init seeds vary
(3 seeds, mean ± std reported, no significance claims).

```powershell
python experiments/run_ablation.py --config configs/ablations/full.yaml
python experiments/run_ablation.py --suite all
python experiments/visualize.py   # -> experiments/results/plots/
```

Results layout: `experiments/results/<exp>_seed<seed>/{config.yaml,
metrics.json, evaluation.json, checkpoint.pt, history.json}` plus
`summary.csv`.

### Measured findings (147K-param configs, 400 steps, 819K tokens, 3 seeds, chance ≈ 0.167)

| variant | val loss | accuracy | seen / unseen |
|---|---|---|---|
| full | 0.618 ± 0.004 | 0.155 ± 0.009 | 0.181 / 0.140 |
| no_binding | 1.168 ± 0.015 | 0.158 ± 0.015 | 0.206 / 0.130 |
| no_permutation | 0.346 ± 0.003 | 0.135 ± 0.006 | 0.172 / 0.113 |
| no_recurrence | 1.832 ± 0.001 | 0.187 ± 0.004 | 0.175 / 0.193 |
| fixed_decay_0.5 | 0.688 ± 0.002 | 0.141 ± 0.011 | 0.193 / 0.110 |
| fixed_decay_0.9 | 0.862 ± 0.027 | 0.157 ± 0.026 | 0.200 / 0.131 |
| fixed_decay_0.99 | 1.995 ± 0.046 | 0.164 ± 0.020 | 0.172 / 0.158 |
| frozen_embeddings | 1.091 ± 0.042 | 0.186 ± 0.021 | 0.176 / 0.193 |
| randomized_positions | 0.381 ± 0.002 | 0.130 ± 0.025 | 0.163 / 0.111 |

SDs are population SDs over 3 seeds - descriptive only, no significance claims.
Full per-seed numbers: `experiments/results/ablation_report_v02_complete.md`
(per-run details in each `<exp>_seed<seed>/{config.yaml, metrics.json,
evaluation.json, checkpoint.pt, history.json}`); plots in
`experiments/results/plots/`; aggregates in `summary.csv` (27 rows).

Demonstrated functionality: the full pipeline (generation → training →
structured eval → ablations → plots) works; binding and recurrence strongly
affect language-model fit (val loss 0.62 → 1.17 / 1.83 without them).

Measured (with uncertainty): reasoning accuracy sits at chance for all
nine variants with no depth degradation pattern - i.e. **no evidence of multi-hop
or compositional reasoning at this scale**; seen > unseen shows a
memorization signal only (exceptions: frozen-embedding and no_recurrence
variants, where unseen ≥ seen - single-suite observations at n=3, not
interpreted further). The `no_permutation` val-loss win extends to
`randomized_positions` (0.38), while learned decay beats every fixed value
(0.62 vs 0.69 / 0.86 / 1.99) and freezing embeddings hurts fit (1.09);
none of these fit differences move reasoning accuracy off chance.
The `no_recurrence` sequence-task bump (0.425) and the frozen-embedding
seed-43 spike (sequence 0.51, accuracy 0.216) are single-seed observations
and hypotheses for follow-up, not conclusions.

Complete: the 9-variant × 3-seed matrix (27 runs) is finished; no missing
ablations remain. Untested: any Transformer comparison; larger scales.

## License

This project is licensed under the [Apache License 2.0](LICENSE).

