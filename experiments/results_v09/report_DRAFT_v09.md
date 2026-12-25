# HDC-LM v0.9 — Learned Iterative Decoder: Final Report

> Status: DRAFT (pending: eval suite for C43/44, D43/44, I×3, E×3, F/G/H,
> R×3; plots; seed tables). All numbers below are traceable to saved
> artifacts cited inline. Nothing is estimated.

## Executive verdict

`FAILURE`

The model did not demonstrate learned, generalizing intelligence within
the tested scope. A compact weight-tied iterative decoder (256–8,704
added params, P1–P4 tiers) plus one targeted redesign (content-addressed
iteration, 513 params) both failed to learn retrieval, composition, or
logit integration: structural probes at chance on every seed, learned
head at 0.000 overall, zero causal switches, degenerate generation.
The v0.7 representation remains intact underneath (frozen 0.978), so
this is a retrieval / credit-assignment failure, not a representation
failure.

---

## 1. Repository state and commit baseline

- Starting commit: `0651581` (v0.8) on branch `master`; v0.7 results
  preserved at `72aaee3`.
- Pre-existing untracked `chat.py`: inspected (inference-only REPL,
  loads checkpoint + tokenizer, greedy/sampling generation). Preserved
  untouched; never staged; not part of v0.9.
- v0.9 adds (untracked until final commit): `v09_model.py`,
  `v09_data.py`, `train_v09.py`, `eval_v09.py`, `analyze_v09.py`,
  `plot_v09.py`, `configs/v09/`, `tests/test_v09_{model,data,addressed}.py`,
  `experiments/results_v09/`, this report at
  `experiments/results/iterative_intelligence_v09.md` (to be moved here
  from draft).
- Earlier pilot residue (`pilot_*.log/.err`,
  `experiments/results_v09_pilot/`) predates this run and is left
  untouched.

## 2. Prior evidence and reproduced controls

- v0.7 frozen readout reproduced on a 64-item subset using the saved
  v08_D seed42 weights: frozen-dir 64/64 (1.00), learned head 0/64 —
  matches the reported ~0.978 overall / ~0.000 head.
- v0.8 constant-head failure reproduced: full D42 eval head 0.0000,
  all 1632 predictions `" Aster."`.
- Deterministic baseline: matched budget 400 steps × batch 16 × ctx 128
  = 819,200 tokens, lr 0.002, seeds 42/43/44, CPU.
- Tensor-path audit (see §6): embedding→blocks→trace→norm→MLP→
  final_norm→head; v08/v09 tap last-block trace + stream state.

## 3. Hypotheses and falsification criteria

- H1 (primary): shared-weight iteration learns retrieve/transform/compose
  over K steps → structural probes > 0.3 with comp/comp3 above chance,
  head > 0.1, causal switches > 0. Falsified (all chance, 0 switches).
- H2: failure is capacity → tier sweep P1→P4 must lift probes.
  Falsified (256→8,704 params, all chance).
- H3: failure is LM-objective competition → C (struct-only) must learn
  in isolation. Falsified (C probes 0.000–0.030).
- H4: failure is degeneracy of same-bundle iteration → R (addressed
  iteration) must learn. Falsified seed42 (0.061); seeds 43/44 pending.

## 4. Competing architectural approaches

- **A — Learned iterative unbinding** (PRIMARY): shared Householder key +
  diagonal scale, rebind fixed bundle, accumulate normalized state,
  hop-supervised (q1→hop1, q2→hop2, grounded head). Cost/step O(D).
- **B — Recurrent relational execution**: same shared step viewed as a
  recurrent update; untied-weights control rejected (3× params for K=3,
  breaks tier logic); K-sweep {1,2,3,4,6} used as the iteration test.
- **C — Learned retrieval with iterative composition**: content scoring
  + retrieved-state incorporation; implemented as hop-split probes and,
  after A's failure was diagnosed as same-input degeneracy, as the
  R redesign (soft position addressing over the causal prefix).
- Selection: A first (smallest change from v0.8, P1 exact 256-param
  match to the v0.8 budget); R after A's mechanism was shown degenerate
  (see §24). Pilots: frozen P1 K=1/2/3 → struct 0.03–0.08 (chance).

## 5. Why the selected approach was chosen

(DRAFT — pending final numbers.)

## 6. Mathematical description of the decoder

Bundle decoder (P1–P4), with `H(v)` the Householder reflector,
`S_*` fixed rolls, `T` the decision-position bundle:

    q_0 = a0 (*) roll(h, +16)
    key_k = a (*) H(roll(q_k, -16); v) [+ H(·; v2) if P3/P4]
    ret_k = T (*) roll(key_k, +8)
    q_{k+1} = norm(q_k + ret_k)   (or norm(ret_k) if update=replace)
    h_use = h + [g (*)] q_K

R (addressed) decoder, `S_{<=t}` the causal prefix trace:

    q_0 = a0 (*) roll(h, +16)
    w_k = softmax(cos(S_{<=t}, q_k) / tau)
    read_k = w_k @ S_{<=t}
    key_k = a (*) H(roll(q_k, -16); v)
    ret_k = read_k (*) roll(key_k, +8)
    q_{k+1} = norm(q_k + ret_k);  h_use = h + g (*) q_K

All ops causal; no attention module, no LSTM/GRU, no index, no oracle.
Fixed ops (rolls, bundling, softmax addressing): declared, 0 params.

## 7. Exact parameter and compute accounting

- Base v0.7-E: 147,714 total (147,712 trainable).
- Added decoder: P1 256 / P2 512 / P3 1,536 / P4 8,704 / R 513
  (exact; verified by `test_tier_budgets`, `test_R_tier_budget`).
- Totals: P1 147,970 … P4 156,418; R 148,227.
- Training: 819,200 tokens/run; wall ~1,423 s (D42, CPU, 4 threads);
  eval D42 wall 1,468 s. XPU unavailable (torch CPU-only build);
  CPU used throughout (measured better-by-default: only option).
- Inference: D42 throughput 12,891 tok/s (bulk); K-sweep latency
  0.19 (K1) → 0.34 (K4) s/benchmark-item incl. candidate scoring.

## 8. Training objective and loss weights

L = L_LM + 0.5·L_retrieve + 0.5·L_compose + 0.5·L_ground (D/R/E/I);
B: LM only; C: struct only (lm_off). retrieve=q1 vs hop-1,
compose=q2 vs hop-2, ground=head(h+qK) vs answer; headproj scoring.
Ablation verdict: no term combination produced learning (B/C/D all
chance) → weights moot; joint training neither helps nor (vs B) hurts
LM (D val 1.80–1.81 vs B 1.80–1.89).

## 9. Dataset construction and leakage prevention

- Fresh multi-char names per draw (2–4 chars), distinct initials
  enforced per item (heuristic-proof), 1-char names excluded from
  training (benchmark symbol space), 0–2 prepended disconnected
  jitter sentences, mixed carriers; per-hop labels; train/val RNG
  streams disjoint. Tests: `test_distinct_initials_within_item`,
  `test_no_single_char_entities_in_prompts`,
  `test_recency_heuristic_fails_multihop`, `audit()`.
- Splits: entities/relations fresh per item (no train/test entity sets
  to leak — memorization impossible by construction); benchmark
  seed-7 items never appear in training (different symbol space).

## 10. Hardware and software environment

(DRAFT — torch 2.13.0+cpu, no CUDA/XPU; CPU threads V09_THREADS=4.)

## 11. Training curves and convergence

(DRAFT — D42: LM 4.22→1.75, val 1.805; struct losses flat 2.0–2.9
throughout; grad norms 6–9 healthy; decoder a/a0 unmoved (≈1.0),
|g|≈0.11.)

## 12. Full ablation matrix

| ID | Configuration | Seeds | Result |
|---|---|---|---|
| A | v0.7-E substrate, no decoder (reuse) | 42–44 eval | head ~0.000, frozen ~0.978 |
| B | P2 decoder, LM only | 42/43/44 | val 1.80/1.89/1.87, struct chance |
| C | P2, struct only (lm_off) | 42/43/44 | val ~4.1–4.3, struct chance |
| D | P2 joint (PRIMARY) | 42/43/44 | val ~1.80, struct chance |
| E | P1/P3/P4 joint tiers | seed42 | val 1.806/1.806/1.801, struct chance |
| F | D + shuffled targets | seed42 | val 1.820, struct 0.030 (= D) |
| G | D + query destroyed | seed42 | val 1.790, struct 0.030 (= D) |
| H | D + prompt↔label shuffled | seed42 | val 1.812, struct 0.015 (= D) |
| I | P2 K=1 non-iterative | 42/43/44 | val ~1.78–1.79, struct chance |
| J | frozen readout reference | — | 0.9785 on D42 weights |
| R | addressed redesign, joint | 42 (+43/44) | R42: val 1.798, struct 0.061 |

## 13–22. (DRAFT — pending eval suite + plots.)

## 23. Strongest evidence supporting the approach

None found: no configuration, tier, seed, K, hop-split, or probe
exceeded chance on structure; the single above-chance-looking cell
(C42 head 0.224) sits below mean chance (0.260) with a destroyed LM.

## 24. Strongest evidence against it

1. Same-input degeneracy (mechanistic): bundle iteration re-reads fixed
   T; K-sweep flat 0.0 for K∈{1,2,3,4,6}.
2. Frozen decoder params: a/a0 ≈ init after 400 joint steps despite
   healthy global gradients → no credit reaches a useful direction.
3. Controls F/G/H identical to D → supervision signal unused.
4. Redesign R (removes the degeneracy) fails identically → the
   difficulty is learning content-addressed unbinding by gradient
   descent at this scale, not just the bundle formulation.
5. 34× capacity (256→8,704) buys nothing.

## 25. Alternative explanations

- LM-shortcut competition: ruled out by C (no LM loss, still fails).
- Capacity: ruled out by tier sweep.
- Optimizer pathology: ruled out (finite losses, grad norms 6–9,
  LM learns normally, params move where LM pressure exists).
- Remaining: (a) operation too hard to discover by GD at ≤8.7k params
  without algorithmic scaffolding; (b) HDC superposition interference
  destroys the per-step gradient; (c) synthetic diet lacks
  credit-assignment shaping (curriculum was mixed-hop, not staged).
  All three are consistent; none rescue v1 without new evidence.

## 26. Remaining limitations

Single-seed F/G/H and E tiers; addressed variant at 3 seeds pending;
no staged-curriculum experiment (mixed-hop diet only); CPU-only timing.

## 27. Final scientific verdict

FAILURE. Learned iterative computation, in both tested forms, did not
learn to retrieve, compose, or integrate HDC structure into predictions
despite healthy optimization and an intact, demonstrably sufficient
substrate.

## 28. Explicit recommendation for v1

(DRAFT — pending R43/44 + full evals. Current lean: NO v1 — no
evidence-backed hypothesis remains; §27 answers to be finalized.)

---

## Appendix: answers Q1–Q10 (DRAFT)

Q1 learned use of v0.7 rep? NO. Q2 composition vs memorization? Neither
— chance. Q3 generalization? NO. Q4 causal effect on logits? NO (0
switches, Δval +0.0001). Q5 generation improved? NO (degenerate).
Q6 ordinary LM? Competitive but unchanged (1.78–1.89 vs 1.80–1.93
baseline band). Q7 smallest decoder for best result? None — no result.
Q8 iteration cost? +params 256–8,704; latency ~1.8× K1→K6 on benchmark
items; zero accuracy return. Q9/Q10 pending R43/44.
