# HDC-LM v0.4 — Temporal Memory Restoration Report

## 1. Hypothesis

The precise hypothesis under test:

> The HDC trace's learned short decay (γ ≈ 0.686 / 0.643, so γ²⁰ ≈
> 0.0005/0.0001) buries premise content under the query suffix before
> associative retrieval, and **extending the effective temporal memory
> horizon will preserve and recover the information required for
> compositional and multihop reasoning** (order, relation, intermediate
> entity/relation identity).

Success is defined on **representation restoration first** (v0.3 flip
cosines, probes, retention curves, interventions). Reasoning accuracy is
secondary. Validation loss must NOT select the winner.

## 2. Baseline (v0.3 behavior, verified before changing anything)

- Reference: full HDC, 147,458 params, 400 steps, 819,200 tokens, seeds
  42/43/44, CPU, val loss `0.6175 ± 0.0041`, reasoning `0.1552 ± 0.0087`
  (chance ≈ 0.167), 640 eval items, 27/27 v0.2 runs complete.
- Order flips: cosine ≈ 0.999999–1.000000 at every stage, all seeds.
- Same-length relation flips (above↔below): cosine ≈ 0.999999, probe 0.500
  at all stages.
- Joint entity|role: 0.000 at late stages. Compositional/multihop probes:
  chance. Donor swaps at residual/final: switch rate 0.000, ΔNLL 0.000.
- v0.4 machinery check: re-running the v0.3 cells through the reused
  helpers (`run_diagnostics.probe_task`, `stage_vectors`,
  `collect_suite`) on the untouched v0.2 checkpoints reproduces v0.3
  exactly (C-pair final cosine 0.999999; E same-length probe 0.5).
  The v0.3 report needed no correction, except two numerical refinements
  used below: 0.686²⁰ ≈ 0.00053 (not 0.0007) and 0.643²⁰ ≈ 0.00014.

### Recurrence implementation (documented from `model.py`)

- Equation (per layer, causal, forward direction):
  `s_t = γ·s_{t-1} + bind(p_t, step_code)`, `p = pos_encode(norm1(x))`.
- γ is a **scalar per layer** (2 parameters total):
  `γ = sigmoid(logit_decay)`, init `logit = 0 → γ = 0.5`, constrained to
  (0, 1) by the sigmoid. Learned values: γ ≈ 0.686 ± 0.002 (block 0),
  γ ≈ 0.643 ± 0.007 (block 1).
- Positions enter via `norm1 → permute_by_position` roll (`P^t`), then
  binding with a learned step code (128-D per layer).
- The trace is consumed as `h = x + normalize(s)·√D`, then
  `h + memory(norm2(h))` (MLP 128→256→128 per layer). Precision: fp32.
- Recurrence-attributable parameters: **2 scalars** (0.0014% of budget).

## 3. Variants (only the temporal retention mechanism changes)

| variant | mechanism | total / trainable | Δ vs baseline |
|---|---|---|---|
| `baseline_full` (A, control) | learned γ, unchanged code path | 147458 / 147458 | — |
| `fixed_09` (B) | fixed γ = 0.90 (reused v0.2 ckpts, **no retraining**) | 147458 / 147456 | −2 (frozen `logit_decay`) |
| `fixed_099` (B) | fixed γ = 0.99 (reused v0.2 ckpts, **no retraining**) | 147458 / 147456 | −2 |
| `constrained_long` (C) | trainable γ ∈ [0.90, 0.999] via `0.90 + 0.099·sigmoid(logit)` | 147458 / 147458 | **+0** |
| `adaptive_decay` (D) | `γ_t = sigmoid(logit + slope·(u−0.5))`, u = t/(T−1); one slope/layer | 147460 / 147460 | **+2 (+0.0014%)** |
| `context_path` (E) | causal uniform-mean context `c_t = mean_{i≤t} bnd_i` (no decay, no params) mixed as `h = x + s_n + σ(mix)·c_n`; one mix scalar/layer | 147460 / 147460 | **+2 (+0.0014%)** |

- E is NOT attention: no token-to-token weights, no retrieval, no queries/
  keys; a parameter-free prefix average plus a scalar gate.
- D has no neural controller: a single scalar slope per layer (zero-init
  reproduces baseline exactly).
- Default (all flags off) forward path verified **byte-identical** to the
  pre-v0.4 code on fixed weights; old checkpoints load strictly.
- New training (established protocol: 400 steps, 819,200 tokens, same
  data/tokenizer/optimizer lr 0.002/wd 0.01/CPU, seeds 42/43/44): **9 runs**
  (C/D/E × 3). New diagnostics: **18 runs** (6 variants × 3 seeds) reusing
  the v0.3 suite (seed 7, 280 items) plus new distance sweeps.
- v0.2 `experiments/results/` and v0.3 `diagnostics/` artifacts were only
  read, never written. v0.4 artifacts live in `experiments/results_v04/`
  (checkpoints, per-seed diagnostics, `v04_summary.json`, `plots/`).

### Learned horizons (per-seed → mean ± SD)

- C converged to γ ≈ 0.9339 ± 0.0004 / 0.9341 ± 0.0014 — the optimizer
  drove decay to the **floor** of the allowed range on all 3 seeds.
- D learned slopes ≈ −0.015 ± 0.011 (b0) / +0.006 ± 0.002 (b1), i.e.
  γ_first vs γ_last differ by ≤ 0.004. The optimizer used none of the
  positional freedom.
- E learned mix weights σ(mix) ≈ 0.351 ± 0.005 / 0.370 ± 0.003
  (down from 0.5 init); its γ ≈ 0.678 / 0.644 ≈ baseline.

## 4. Information retention

Means ± population SD over seeds 42/43/44 (n=3, descriptive only).

### Order preservation (C pairs; baseline cosine 1.0000, probe 0.5000)

Flipped cosine @ `final_normed` (lower = more separation):
baseline 1.0000 ± 0.0000; adaptive 1.0000 ± 0.0000; fixed_09 0.9910 ±
0.0024; context 0.9792 ± 0.0035; constrained 0.9777 ± 0.0085; fixed_099
0.8650 ± 0.0228. Triple flips agree: baseline/adaptive 1.0000; fixed_099
0.8613 ± 0.0463. Separation is present at **every** stage including both
traces (fixed_099 b1.trace 0.7323 ± 0.0336 vs baseline 1.0000).
Flip-label linear probes @ final stay at chance for every variant at every
stage (0.33–0.70 cells, all seed-inconsistent, n=20–24): geometry separates,
linear decodability does not follow.

### Relation preservation (same-length above↔below; baseline probe 0.500)

Same-length probe @ final: baseline/adaptive/context/fixed_099 all
0.5000 (fixed_099 per-seed 0.25/0.50/0.75 — unstable); fixed_09
0.6667 ± 0.1179 (0.50/0.75/0.75); constrained_long 0.7500 ± 0.2041
(0.50/0.75/1.00). n=8 items: elevated but explicitly **uncertain**
(small-n observation, not evidence of recovery). Flip-label probes at all
stages: chance for all variants.

### Intermediate / compositional / multihop

- F 2-hop final @ final: baseline 0.0909 ± 0.0742 (chance ≈ 0.06–0.09);
  **fixed_099 0.3030 ± 0.0429, per-seed 0.27/0.36/0.27 — the only
  cross-seed-consistent restoration signal.** F intermediate: baseline
  0.0333; fixed_099 0.2000 ± 0.0000 (all seeds); constrained 0.1667;
  context 0.1667.
- G depth cells are unreliable as designed: G_d2_final reads 1.0000 for
  fixed_09/fixed_099/constrained, but n_test = **1** (12 items, 11
  classes) — the same single-test-item artifact behind the v0.3 d2 blips.
  No stage or depth claim is supported by the G cells in any variant.
- B joint entity|role @ final: baseline/adaptive/constrained 0.0000;
  fixed_099 0.1111 ± 0.0000; context 0.0370 ± 0.0524 (chance ≈ 0.056).
  Binding composition is not restored.

### Distance-dependent retention (gaps 0/13/26/52/78 chars; new controlled sweep)

Order-flip cosine @ final, mean over seeds (baseline = 1.0000 at **all**
gaps, i.e. collapse even for adjacent premises):
fixed_09 0.9900→1.0000 (separation only at gap 0); constrained
0.9748→1.0000; context 0.9763→0.9944 (flattest, retains most at 78 chars);
**fixed_099 0.8342→0.9786** (monotone decay of separation with distance —
a genuine retention curve). @ b1.trace the ordering is identical with
larger margins (fixed_099 0.6517→0.9506). Relation-flip sweep agrees
(fixed_099 0.9109→0.9882; baseline 1.0000 everywhere). Flip-label probes
vs gap remain ≈ 0.5 for all variants/gaps (relation-gap probes for
fixed_099 0.58–0.72 and context 0.56–0.72 are elevated but seed-unstable,
SD ≈ 0.10, n=24 — uncertain).

## 5. Intervention results (recoverability vs sensitivity)

v0.3 cells (entity-swap, n=6 pairs) plus new order-flip donor swaps
(premise-replacement utilization test), switch rates mean ± SD:

- Residual/final donor swaps: **0.000 ± 0.000 for every variant, both donor
  types** — late stages remain query-suffix-dominated; donor ≈ base holds
  even at γ = 0.99.
- Order-flip donor swaps (the utilization test for restored information):
  baseline/adaptive 0.000 everywhere; fixed_099 0.2222 ± 0.2079 @ b1.trace
  (1–2/18 switches — uncertain); constrained 0.0556; **context_path
  0.2222 ± 0.1571 @ b1.trace and 0.2222 ± 0.0785 @ b1.memory_output** —
  the only variant where premise-donor content moves both trace and memory
  predictions, though small-n (n=6) and uncertain.
- Zero-trace dependence falls with horizon length: baseline 0.7778 /
  adaptive 0.7778 → context 0.5556 → fixed_099 0.2778 → constrained
  0.1667. Zero-memory: baseline 0.6667 → fixed_099 0.3333, constrained
  0.3889. Long-horizon predictions are less dominated by erasing one
  pathway (consistent with saturated, distributed traces — an observation,
  not a virtue claim).
- Entity-swap @ b1.memory_output stays causally live in all variants
  (0.28–0.83).

Reading: information is **geometrically present** in long-horizon traces
but the model **does not use it** for prediction — utilization failure is
confirmed, not resolved (Q5 = no, with the context-path donor cells as an
uncertain exception worth retesting at larger n).

## 6. Reasoning results (secondary)

Overall accuracy, mean ± SD (chance ≈ 0.167; per-seed task/depth tables in
`results_v04/*/evaluation.json`):

| variant | overall | seen / unseen | d1 / d2 / d3 / d4 |
|---|---|---|---|
| baseline_full | 0.1552 ± 0.0087 | 0.1806 / 0.1400 | 0.1575/0.1467/0.1154/0.1837 |
| fixed_09 | 0.1568 ± 0.0262 | 0.2000 / 0.1308 | 0.1459/0.2667/0.1090/0.2041 |
| fixed_099 | 0.1635 ± 0.0198 | 0.1722 / 0.1583 | 0.1656/0.1733/0.1218/0.1769 |
| constrained_long | 0.1609 ± 0.0111 | 0.2125 / 0.1300 | 0.1479/0.2600/0.1154/0.2381 |
| adaptive_decay | 0.1536 ± 0.0083 | 0.1806 / 0.1375 | 0.1547/0.1467/0.1218/0.1837 |
| context_path | 0.1672 ± 0.0354 | 0.1806 / 0.1592 | 0.1691/0.1600/0.1538/0.1701 |

No variant reasons above chance on any seed aggregate; no depth slope
appears or disappears; seen>unseen holds for 5/6 (fixed_099 inverts
slightly: 0.1722/0.1583). Context-path sequence-task spikes (s42 0.3875,
s43 0.4250, s44 0.1000) repeat the v0.2 single-seed-blip pattern and are
not a consistent gain.

## 7. Language-model results (secondary only)

Val loss mean ± SD: baseline 0.6175 ± 0.0041; adaptive 0.6176 ± 0.0041
(identical fit — adaptation unused); context 0.7353 ± 0.0372; fixed_09
0.8620 ± 0.0272; constrained_long 1.0586 ± 0.0196; fixed_099 1.9947 ±
0.0459. Longer memory monotonically hurts fit on this synthetic
distribution. Per §13 this selects nothing — but combined with §3 it
reveals an **optimization-vs-representation conflict**: the LM objective
actively rewards forgetting (C flees to the range floor; D learns zero
slope; E down-weights its context gate).

## 8. Cross-seed robustness

Robust (all 3 seeds, both fresh and v0.3-suite pairs): order-cosine
ordering fixed_099 < constrained ≈ context < fixed_09 < baseline =
adaptive; retention-curve monotonicity for fixed_099; adaptive ≡ baseline
on every cell (slopes ≈ 0); residual/final donor-swap nulls; F-final/F-
intermediate elevation for fixed_099; reasoning-at-chance everywhere.
Uncertain (small-n and/or seed-inconsistent): same-length relation probe
elevations (n=8); all G depth cells (n_test = 1 artifacts); order-flip
donor-switch rates (n=6); context sequence-task spikes (1–2 seeds);
relation-gap flip probes (SD ≈ 0.10).

## 9. Bottleneck update

- **Temporal forgetting as the primary bottleneck: weakened as a
  sufficient cause, confirmed as a real cause.** The horizon extension
  measurably changes the representation (cosine collapse 1.0 → 0.83,
  retention curves, F-probe restoration) — v0.3's forgetting mechanism is
  real and manipulable. But removing it does not restore reasoning, so it
  cannot be the only bottleneck.
- **Binding/composition is now the leading bottleneck hypothesis.**
  Even where premise content geometrically survives (fixed_099), joint
  entity|role stays ≈ 0, order/relation labels are not linearly decodable,
  and the output layer provably ignores premise donors. The failure moved
  one stage downstream: from "information absent" (representation failure)
  to "information present but unstructured/unused" (representation +
  utilization failure).
- **Optimization failure is ruled out as the explanation for the
  reasoning null:** long-horizon information is demonstrably available in
  the trace (probes/geometry), yet training does not convert it into
  predictions — while the LM objective simultaneously punishes retention.
- No meaningful improvement from extending memory **for reasoning
  accuracy**; meaningful improvement **for information retention**. The
  experiment is informative precisely because Q1–Q4 partially pass while
  Q5–Q6 fail — that split is the diagnostic result.

## 10. Next experiment recommendation (single highest-value; NOT implemented)

**Binding-interference experiment: test whether discounted-sum bundling
destroys the bound products it is asked to carry.** Concretely, measure
bound-pair retrieval accuracy (which role↔entity product is in the bundle)
from `bound_hv` (pre-bundling) vs `trace` (post-bundling) across the six
v0.4 checkpoints: if retrieval is high pre-bundling and collapses
post-bundling even at γ = 0.99 (where content provably survives per §4),
the bottleneck is superposition interference in the sum, and the minimal
fix to test next is a binding-faithful bundling (e.g. normalized/rotation-
separated or dual role/filler channels) — still no attention, no
iteration, no new memory. Rationale: v0.4 exhausted the temporal axis
(content survives; predictions ignore it; joint probes stay ≈ 0), so the
remaining suspect is the binding⊗bundling interaction, which no v0.2–v0.4
run isolates.

---

## Appendix — reproducibility and integrity

- Code: `model.py` (v0.4 flags default off; default path byte-identical to
  `6046943`, verified on fixed weights), `experiments/run_v04.py`
  (reuses `run_diagnostics`/`probes`/`preservation`/`interventions`/
  `reason_eval` helpers), `experiments/aggregate_v04.py`,
  `experiments/plot_v04.py`, `configs/ablations/v04_*.yaml` (3),
  `tests/test_memory_horizon.py` (8 tests).
- New checkpoints/diagnostics: `experiments/results_v04/` (9 trained run
  dirs + 18 diagnostic JSONs, `v04_summary.json`, `plots/` × 5).
  Per repo policy (`*.pt` in `.gitignore`, same as v0.2/v0.3), checkpoint
  binaries live on disk, load-verified, but are not tracked by git; all
  metrics/evaluation/diagnostics JSONs are committed.
- Report: this file. Plots: `experiments/results_v04/diagnostics/plots/`
  (`v04_retention_vs_distance`, `v04_separability_by_stage`,
  `v04_probe_vs_distance`, `v04_multihop_retention`,
  `v04_intervention_sensitivity`).
- Statistics: every major metric reported per-seed (42/43/44) + mean +
  population SD; no significance claims (n=3); small-n cells flagged.
- Full test suite: 79/79 green (71 v0.3 + 8 v0.4). v0.2 results, v0.3
  diagnostics, and baseline checkpoints verified unchanged; default
  behavior reproducible; diagnostic mode non-mutating (logit-exact).
