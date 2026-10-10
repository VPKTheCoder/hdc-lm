# HDC-LM v0.8 — Learned Utilization of the Directional Representation

## Executive verdict

**FAILURE.** v0.8 did not produce a genuinely smarter AI. Three
successive ≤256-parameter utilization mechanisms (diagonal gating,
Householder rotation, position-shared rotation+bundling), trained with
joint LM + structural objectives under clean train/test separation,
leave the model exactly where v0.7 left it: the head predicts the
constant `" Aster."` on ~1630/1632 benchmark items, interventions on
the utilization pathway change **zero** predictions, and every
structural probe sits at chance. The v0.7 representation is therefore
**not learnably usable by this training paradigm at this scale**
(§23). Default recommendation: **no v0.9** under the single-shot
feedforward-utilization paradigm; §24 names the only concrete
alternative worth considering.

## 1. Hypothesis

> A very small trainable mechanism (≤256 params) can learn to extract,
> manipulate, and use the compositional structure already present in
> the v0.7 HDC state, causally improving actual LM predictions.

The mechanism must be learned (no frozen oracle), HDC-native (binding,
bundling, permutation only), causal, and integrated into the logits.

## 2. v0.7 baseline (established facts used)

- Directional binding works: `bind(A,X)` vs `bind(X,A)` cosine
  0.02–0.08 on trained codebooks; unbinding exact.
- Frozen edge-path readout: 1.000 on all answerable L1–L12 items,
  seen≡unseen (0.945/0.950), distractors 1.000 to k=8.
- Learned head: 0.000–0.002 everywhere (`" Aster."` on ~1630/1632).
- E-full LM: val 1.86, token acc 0.44, 147,714 params.
- Reproduced before any v0.8 change (frozen spot-check 12/12).

## 3. Architecture

Base: v0.7-E full (directional + slots + resonance), γ=0.99, D=128,
unchanged. Added utilization module U (three designs tried in
sequence; only the final U3 is in the reported matrix):

```text
q_t = a (*) H(roll(h_t, +k); v)   # shared rotation (v) + scale (a)
r_t = s_t (*) roll(q_t, -k)        # per-position rebind (algebraic)
R_t = 0.99*R_{t-1} + r_t           # causal prefix bundle (fixed)
h'_t = h_t + R_t                   # unit-gate merge (integrate flag)
logits = head(norm(h'))            # D integrates; C/B compute r only
```

Design history (each step driven by a diagnosed failure, §6):
- **U1** (diagonal `a` + learned gate `g`, last position only):
  frozen-substrate struct accuracy stayed at chance for 400 steps;
  unfrozen, the 147k base absorbed the loss while U idled (|g|~0.03
  although its `r` scored struct_val=1.0 under a cosine loss that never
  touched the head). Diagnosis: unbinding needs BASIS ALIGNMENT
  (rotation), and the loss must flow through the head.
- **U2** (Householder rotation + scale, last position): learned
  position-locked extraction only (see §20: the pre-fix numbers are
  disowned; the robust finding is 1-char transfer at chance 0.062 and
  jitter unlearnable). Diagnosis: single-shot addressing from one
  bundled vector memorizes absolute positions.
- **U3** (U2 shared across positions + causal bundling, +0 params):
  the reported architecture. Translation invariance via
  weight-sharing, the convolution argument, HDC-native.

Interventions (§13): zero_r / no_query / rand_ab / swap_r, plus
integrate on/off. `a` init: filler-view pivot of carrier word "to"
(init only; ones-init ablation retained via `--no-pivot`).

## 4. Parameter accounting

Base E: 147,714 total. U adds `v` (128) + `a` (128) = **256**
(+0.17% over E; +0.35% over the v0.2 147,458 baseline). Total
**147,970**; trainable 147,968 (2 frozen decay scalars, as before).
No other capacities changed. A conventional decoder was never
introduced (a 128×55 head-projection control was considered and
rejected as over-budget thinking, not built).

## 5. Training objective

`L_total = L_LM + λ·L_struct`, λ=0.5 (mid-range, pre-registered in
config; the U1-era λ grid {0.2,1.0} belongs to the superseded cosine
loss and is not claimed as selection).

`L_struct`: head-projected filler/composition extraction on FRESH
micro-items (names never repeat across steps ⇒ memorization useless):
- ext: `"X links to Y."` → Y[0] (present-filler sanity kind);
- ret: `"X links to Y. … X links to"` → Y[0] (in-context retrieval,
  benchmark-analogous: answer determined by prompt, one hop);
- comp: `"X links to Y. Z links to X. Z links to"` → Y[0] (unstated
  two-hop successor; only composition solves it).
Scores: logits of `head(norm(h+R))` over in-batch first-chars (the
exact logit path; a cosine-on-`r` version provably left the head
untouched and was discarded). Position jitter (0–2 prepended
disconnected fresh sentences) + mixed name lengths (2–4 chars) force
invariance. 1-char names are EXCLUDED from training (benchmark symbol
space = leakage boundary).

## 6. Data

LM: fixed synthetic corpus/tokenizer/budget (400 steps, batch 16, ctx
128, 819,200 tokens, lr 0.002, CPU). Structural: fresh-name streams
(train/val RNG non-overlapping; templates native to LM text).
Benchmark: v0.7 1632 items unchanged (v0.7 answerability corrections
kept; L5-unanswerable and L6-k8-OOC reported as such, never scored as
model failures).

Why ordinary LM optimization failed (brief §6, measured not guessed):
gradients are HEALTHY (per-item NLL grad norms ~15, pairwise cosine
~0.58 — neither vanishing nor conflicting); the failure is
architectural expressivity + information placement: the head sees only
a query-dominated final vector (same/diff-answer cosine gap 0.007 at
block0.trace-last, 0.000 downstream), and no multiplicative
query–trace interaction exists in the trainable path. U was designed
to supply exactly that interaction.

## 7. Leakage controls

- Audit (`v08_data`): zero single-char benchmark sentences in train;
  structural labels use disjoint multi-char/train-fresh symbols only.
- Fresh protocol: no name repeats ⇒ pair memorization impossible by
  construction (this killed the U1-corpus struct_val=1.0 mirage, which
  is disowned as memorization, not mechanism).
- Shuffled-target control (D-shufstruct): sval 0.030 (chance) — the
  loss is not vacuous and labels matter.
- Forced no-query control: sval 0.030 — the query path is necessary
  where any learning occurs.
- Frozen-representation controls (base frozen, warm-started from E42):
  U1/U2 struct accuracy at chance for 400 steps — the mechanism alone
  cannot steer a fixed substrate/head.
- No-query/rand/swap TEST-time interventions: 0 prediction switches.
- 1-char transfer probes: chance — the sharpest anti-memorization
  evidence (training never sees 1-char names, and the model never
  acquires them).

## 8. Ablations (seed-means, n=3; per-seed tables in v08_summary.json)

| | A (v0.7E) | B (util, λ=0) | C (+struct, no integ) | D (full) |
|---|---|---|---|---|
| Head overall | 0.000 | 0.001 | 0.002 | 0.000 |
| Head seen/unseen | 0.000/0.000 | 0.000/0.001 | 0.004/0.001 | 0.000/0.000 |
| Frozen ceiling | 0.978 | 0.978 | 0.979 | 0.978 |
| Probe fresh/1-char | — | 0.025/0.020 | 0.040/0.056 | 0.051/0.066 |
| LM val / ppl | 1.862 | **1.671** | 1.756 | 1.723 |
| LM tok acc | 0.441 | **0.495** | 0.427 | 0.442 |

B (connectivity alone): best LM fit (1.67/0.50!) with zero structural
content — an architectural-regularization effect, not intelligence
(probes chance, head Aster). C vs D: identical probes — integration
adds nothing because there is nothing learned to integrate. D vs A:
nothing moves except fit noise.

## 9. Frozen-readout ceiling

0.978 overall for A/B/C/D alike (representation preserved under U in
all variants). Learned head: 0.000. Gap to ceiling: total. How much
accessible structure the model exploits: **none measurable**.

## 10. L1–L12

`task | v0.7 frozen | A | B | C | D`: head accuracy 0.000–0.005 in
EVERY cell (full table in scorecard_v08.md; L11 shows 0.002 twice =
2/1632 non-Aster guesses, both wrong-unit noise). The benchmark is
unmoved by every v0.8 component on every seed.

## 11. Generalization

Seen/unseen head: 0.000/0.000 (D). Nothing to compare — no capability
exists in either split. (Frozen parity 0.945/0.950 from v0.7 stands;
v0.8 adds no learned generalization.)

## 12. Multi-hop

Benchmark d2/d3/d4–6 head: 0.000. Fresh comp probe: 0.05–0.09
(chance 0.06). The §20 core test (A→B,B→C ⊢ A→C unseen) is passed only
by the frozen readout, exactly as in v0.7.

## 13. Distractors

L6 head by k: 0.000 at k=0/2/4 (k=8 OOC, as v0.7). The model has no
robustness to discuss because it has no capability to robustify;
frozen remains 1.000 at k≤4.

## 14. Direction reversal

L10 head: 0.000 (succ and pred). The Aster heuristic does not
distinguish directions; neither does anything else learned.

## 15. Structural recombination

L11 head: 0.000–0.002. Fresh comp probe (the trained analogue):
chance. No recombination learned.

## 16. Causal interventions

256-item L1/L3/L4 head subset: clean/zero_r/no_query/rand_ab/swap_r
accuracies all 0.000–0.010 with **0 prediction switches** in every
cell — the utilization pathway is perfectly inert on benchmark
decisions. LM-loss effect of zeroing r: +0.07 val (1.73→1.79) — the
pathway carries a small LM-relevant signal, nothing relational.
Per §13: an inert pathway is not success.

## 17. Language modeling

Matched budget (400 steps ×3 seeds): B 1.671±?, C 1.756, D 1.723 vs A
1.862 (means; SDs in summary). Token acc: B 0.495 > D 0.442 ≈ A
0.441 > C 0.427. Convergence healthy everywhere; seed variance small.
B's fit gain is real but non-structural (probes chance) — reported as
regularization, not intelligence. No catastrophic degradation; no
reasoning gain to trade off.

## 18. Generation

Raw samples (eval JSONs; failures kept): D generations degenerate
into pivot-echo loops (`to to to…`, `links to links to…`) — the
structural training's footprint on generation is a TIC, not a
capability. A/B/C show the usual char-level salad. No variant
maintains entity identity, direction, or multi-hop consistency. The
answer to §17's question (does the pathway affect generation at
all?): yes — adversely and trivially.

## 19. Efficiency

147,970 params (+256). Training ~35–40 min/run CPU (structural
micro-batches dominate; thread-capped to 4 via V08_THREADS).
Eval ~8 min/config. Inference throughput measured per config
(summary). Intelligence per parameter gained: zero.

## 20. Failure analysis

Three mechanisms failed in an informative sequence, plus one data bug
caught by audit (recency/initial-collision inflation from sorted
adjacent names — all pre-fix struct numbers are disowned; post-fix
data enforces distinct initials and the recency heuristic scores
0.0 on ret/comp):
- U1 (diagonal+gate): cannot steer a fixed substrate (frozen:
  chance/400 steps); unfrozen, the base absorbs the loss (|g|~0.03).
  Cause: rescaling ≠ basis alignment; loss bypassed the head.
- U2 (rotation, last position): learns absolute-position circuits
  only (1-char transfer 0.062; jitter unlearnable). Cause:
  single-shot content-addressing from one bundled vector.
- U3 (shared rotation + causal bundling): chance under jitter on all
  kinds (ext/ret/comp ≤0.09 large-n), frozen or not. Cause: the
  addressing computation the frozen readout performs with
  per-position key reconstruction + alignment search has no
  256-param feedforward equivalent discoverable by this signal;
  flat-at-chance curves (no trend over 400 steps) indicate a
  computational wall, not slow optimization.
First failed representation test: none. First failed reasoning level:
the head at L1. Failure class: computational (mechanism) +
utilization — the signal exists, the learner is healthy, the
operation class cannot implement content-addressable unbinding in one
feedforward shot at this scale.

## 21. Strongest evidence FOR intelligence

B's LM fit gain (val 1.67 vs 1.86, token acc 0.50 vs 0.44, replicated
across 3 seeds with probes at chance): the utilization path is not
dead tissue — joint training with an extra multiplicative recurrence
improves fit. (Interpretation kept minimal: regularization, §23.)

## 22. Strongest evidence AGAINST intelligence

Zero prediction switches under any intervention; head 0.000 on all
1632 items × 14 configs; all structural probes at chance with honest
data; 1-char transfer at chance; generation degrades into pivot
loops. The model demonstrably ignores everything v0.8 taught.

## 23. Alternative explanations (addressed)

- Memorization: impossible by construction (fresh names; 1-char
  transfer chance; shuf control chance).
- Benchmark leakage: 1-char training exclusion + audits; benchmark
  numbers never moved at all (nothing to leak toward).
- Heuristic solutions: the only heuristic present is the pre-existing
  Aster one, unchanged.
- Seed effects: n=3 everywhere, SDs tiny, failure unanimous.
- Task artifacts: v0.7 corrections preserved; the mechanism probes
  are independent of benchmark quirks (recency audit included).
- Small-n noise: post-fix claims use n=64–66 probes and 1632-item
  battery; the mid-experiment "0.28–0.58" peaks are retracted as
  selection-biased small-n maxima (documented, not hidden).

## 24. Scientific conclusion

```text
FAILURE
```

The v0.7 representation is not learnably usable by single-shot
feedforward utilization at ≤256 params under joint LM+structural
training. Do not tune further within this paradigm (flat curves give
no gradient to climb, literally and figuratively).

Exactly one alternative is concrete enough to name: a LEARNED
ITERATIVE decoder — per-position unbinding with a learned halting
/ accumulation loop over the frozen trace (the learned analogue of
the v0.7 alignment search), budgeted and benchmarked as its own
experiment. It breaks the single-shot constraint deliberately, which
is why it is not v0.8-bis but a different hypothesis. Absent
commitment to that experiment, the project should be TERMINATED:
v0.7's representation results stand as the durable contribution, and
further small-module stacking is unwarranted.

---

## Appendix — reproducibility

- New files (additive; all prior code/reports/results untouched):
  `v08_model.py` (U1→U2→U3 with history), `v08_data.py`,
  `train_v08.py` (LM + fresh structural loss, λ, controls,
  warm-start, pivot init/ablation), `eval_v08.py` (head + frozen +
  probes + causal + LM + generation), `analyze_v08.py`,
  `plot_v08.py`, `configs/v08/v08_{B,C,D}.yaml`,
  `tests/test_v08_{model,data,train}.py` (36 tests).
- Runners: matched-budget matrix B/C/D × 42/43/44 (11 runs incl.
  D-shufstruct/D-noquery controls) + frozen-substrate mechanism
  controls (`results_v08_mech/`, U1/U2 negative evidence kept) + A
  reference evals; `eval_v08.py --suite`; analyze + plots.
- Artifacts: `experiments/results_v08/` (run dirs with
  config/history/evaluation/metrics/checkpoint; 14 eval JSONs;
  v08_summary.json; scorecard_v08.md; plots_v08/ × 8).
- Statistics: per-seed + mean + SD; n=3 descriptive; battery n=1632;
  probes n=66/kind-split; causal n=256.
- Full test suite: 207/207 green (171 preserved + 36 new).
- Compute: all local CPU; V08_THREADS=4 cap (RAM footprint
  optimization, behavior-preserving).
