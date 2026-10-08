# HDC-LM v0.7 — Directional Compositional Binding Experiments

## 1. Executive summary

**Verdict: representation hypothesis CONFIRMED decisively; end-to-end
compositional language modeling NOT achieved. v0.7 is a partial success
that moves the bottleneck exactly one stage downstream.**

The directional-binding architecture (role/filler subspace separation
before binding, §4) fixes precisely the failure v0.6 localized:

- `bind(A, X)` vs `bind(X, A)` cosine goes from **1.0 (commutative,
  identical) to 0.02–0.08** on trained codebooks. The representation is
  genuinely non-commutative with zero added parameters.
- The frozen edge-path readout (§9) scores **1.000 on every answerable
  item of L1, L2, L3, L4, L5, L7, L8, L9, L10, L11, L12** (all seeds,
  all directional variants), including 2-hop, 3-hop, depth 4–6
  extrapolation, recombination of unstated compositions, distractors,
  relation swaps, and fully unseen symbols — where the v0.6 symmetric
  representation scored chance (L3–L5) and the A-control still scores
  chance (0.17–0.56) under the identical readout.
- Seen vs unseen frozen parity is exact (**0.945 vs 0.950**): the
  structure is algebraic, not memorized.
- Same-carrier disconnected distractor scaling (§12): frozen stays at
  **1.000 for k = 0, 2, 4, 8**. Superposition interference is
  unmeasurable.
- Language modeling stays viable — and the slot-position component
  (C/E) **improves** it: val loss **1.86 vs 2.00 (A) / 2.11 (B)**,
  token accuracy **0.44 vs 0.43 (A) / 0.39 (B)**.
- Parameter overhead: **+0 (B/C), +256 params +0.17% (D/E)**.

But the model does not USE the structure it preserves:

- The learned LM head scores **0.000–0.002 on all 1632 benchmark items
  in every variant and seed**, predicting the premise-absent
  `" Aster."` candidate on ~1630/1632 items — the same constant
  heuristic v0.6 found. Next-token training never rewards relational
  discrimination, so optimization settles on premise-absent guessing
  even though the trace contains the full directional structure.
- The ablation matrix attributes everything to component B
  (directional binding): C adds LM quality but no reasoning, D
  (resonance memory) is learned-but-inert (weights move, metrics don't).

Per §27/§30 this is reported as what it is: **the binding-format
bottleneck is removed (proven necessity, now satisfied); the bottleneck
is now utilization — converting preserved directional structure into
next-token decisions.** Exactly one next experiment is recommended
(§19): a small trainable unbinding-query head optimized jointly with the
LM loss, since the frozen battery proves the signal it needs exists.

## 2. Prior diagnosis (why v0.6 failed)

v0.5 proved binding healthy (48/48 retrieval, unbinding 1.0) and
bundling at theory rate (64/64 cross-config discrimination) — additive
bundling is not pathological. v0.6 proved the dissociation: frozen
exact-geometry keys retrieve single facts (L1 0.87, L2 0.93–0.95, seen
and unseen) but assignment (L3) and chains (L4/L5) stay at chance under
7 algebraic readouts × 6 stages, and a +129-parameter trilinear learner
memorizes train (0.94–1.00) while its no-query ablation matches or beats
it. The localized cause: the trace bundles **commutative** products
`roll(LN(x)) ⊙ step`, so `A ⊙ X = X ⊙ A` — "A and X co-occur" with no
role–filler direction. No candidate projection, algebraic or learned,
can address assignment that was never written.

## 3. New hypothesis

> If role and filler occupy explicitly different representation
> subspaces before binding, a tiny HDC model preserves directional
> relational structure and makes it algebraically accessible for
> compositional computation — while remaining a trainable language model.

Acceptance was pre-registered as the v0.6 battery itself (L3/L8/L9 above
chance with a FROZEN readout, no new learner) plus directional LM
viability. The frozen half passed completely; the head half failed
completely. Both are reported.

## 4. Mathematical formulation

Content vectors: `c ∈ R^D`, token HVs `token_hv(id)·√D`, `D = 128`.

Fixed invertible transforms (permutations = circular rolls, zero
parameters, exact inverses, gradient-transparent reindexing):

- role view `R(x) = roll(x, +D/4)`, filler view `F(x) = roll(x, −D/4)`,
  with `R(x) ≠ F(x)`;
- structural slots `S_{t mod 3}(x) = roll(x, {0, +D/6, −D/6})`;
- resonance magnitude `k = D/8` (memory term only).

Binding: `bind(role, filler) = R(role) ⊙ F(filler)`, hence
`bind(A,X) ≠ bind(X,A)` although `⊙` commutes.

Sequence edge code (causal, no parsing): `e_t = R(p'_t) ⊙ F(p'_{t-1})`,
`e_0 = R(p'_0)` (all-ones filler predecessor is the `⊙`-identity),
`p'_t = S_{t mod 3}(p_t)` iff slot-position is on, else `p'_t = p_t`,
`p_t` = the standard `P^t(LN(x_t))` position code.

Unbinding: `unbind_role(b, r) = b ⊘ R(r) ≈ F(filler)` (guarded division);
`unbind_filler` symmetric. Verified: correct-role recovery cosine 1.0,
wrong-role recovery noise (<0.5).

Temporal bundling: `s_t = 0.99·s_{t-1} + e_t` (γ = 0.99 fixed, v0.4
long-memory condition), consumed as `h = x + normalize(s)·√D`, then the
associative memory (MLP, optionally + resonance term
`w ⊙ (roll(h,+k) ⊙ roll(h,−k))`, `w` learned, zero-init).

Decoding (frozen battery): edges are recovered EXACTLY from frozen
traces (`e_0 = T_0`, `e_t = T_t − γT_{t-1}`); hypothesis strings are
rebuilt through the frozen LN/roll/slot/R/F pipeline at absolute
positions and aligned by joint-offset sequence matching
(`max_o mean_i cos(rec[o+i], key_i(o+i))`); multi-hop = Viterbi max-path
over ordered link scores. Zero learned parameters.

## 5. Architecture

```text
token id → content HV → LayerNorm → P^t position roll → [slot S_{t mod 3}]
  → directional edge bind with previous position (R/F split)
  → causal γ=0.99 bundling → residual + norm
  → associative memory MLP [+ learned resonance term]
  → (×2 layers) → LayerNorm → linear head → logits over vocab (55)
```

Information flow is unchanged in shape from v0.2; only the bound
vector's algebra (B), its positional framing (C), and one additive
memory term (D) differ. No attention, no recurrence beyond the trace, no
retrieval index, no LSTM/Transformer machinery. `model.py` untouched.

## 6. Parameter budget

| variant | flags | total | Δ vs 147,458 baseline |
|---|---|---|---|
| A (v0.4 reuse) | — | 147,458 | +0 |
| B dirbind | directional | 147,458 | **+0 (+0.00%)** |
| C +slotpos | directional + slots | 147,458 | **+0 (+0.00%)** |
| D +resmem | directional + resonance | 147,714 | +256 (+0.17%) |
| E full | all three | 147,714 | +256 (+0.17%) |

R/F/slot transforms are fixed permutations (0 params). The only learned
addition is `res_w ∈ R^128` per layer (D/E). Trainable counts:
B/C 147,456 (2 frozen decay scalars, as in fixed_099), D/E 147,712.
All ≤ 2× budget; B/C add literally nothing.

## 7. Ablations (A–E)

Training protocol (identical for B–E; A reuses
`fixed_decay_099_exp_seed{42,43,44}` with no retraining): D=128, ctx
128, 2 layers, mem 256, batch 16, lr 0.002, wd 0.01, 400 steps =
819,200 tokens, synthetic corpus + tokenizer fixed, seeds 42/43/44, CPU
(~3 min/run). Configs: `configs/v07/v07_{B,C,D,E}.yaml`.

Result: **B explains 100% of the frozen gain** (B=C=D=E=0.978 overall,
A=0.33). C improves LM fit (val 1.86 vs 2.11) with no reasoning change.
D's weights move during training (|res_w| mean 0.05, max 0.25) but
D≡B and E≡C on every metric — the resonance term is learned-but-inert
at this budget. No stacked-mechanism ambiguity: the matrix isolates the
single active ingredient (directional edges) cleanly.

## 8. Representation diagnostics (§17 + §7)

On trained codebooks (E42/B42; random-HV test values in parentheses):

- Directionality `bind(A,X)` vs `bind(X,A)`: **0.02–0.08** (0.18) —
  training sharpened the R/F separation beyond init.
- Role swap / entity swap / assignment swap: all < 0.5, assignment
  −0.05…−0.31 (orthogonal/negative: swaps are anti-aligned, not merely
  distinct).
- `unbind_role` correct → 1.0; wrong role → noise.
- Two-hop `A→B,B→C` bundle: close to true edges, far from reversed.
- Edge causality, slot distinctness/invertibility, bundle-decay
  equivalence, differentiability: all pinned by
  `tests/test_directional_binding.py` (22 tests).
- Sym-control keys on directional traces: ~0.03–0.39 (≈ chance) —
  the readout is not vacuous.

## 9. Frozen readout (the gate)

Battery: `v07_readouts.py` (joint-offset edge-path alignment +
Viterbi composition, `dir` keys; `sym` commutative control), prefix
`block0.trace`, premise-span only, 1632 items (v0.6's 864 identical +
L10/L11/L12/NL), 15 model configs. Per-seed SDs are 0.000–0.010:
the geometry is deterministic, not seed-lucky.

Answerable-item accuracy, seed-mean (chance 0.25):

| level | A | B | C | D | E |
|---|---|---|---|---|---|
| L1/L2/L3/L4 | 0.24–0.52 | **1.00** | **1.00** | **1.00** | **1.00** |
| L5 (answerable 70/96) | 0.33 | **1.00** | **1.00** | **1.00** | **1.00** |
| L6 k≤4 / k=8 | 0.17–0.27 / OOC | **1.00** / OOC | same | same | same |
| L7/L8/L9 | 0.37–0.56 | **1.00** | **1.00** | **1.00** | **1.00** |
| L10 succ/pred | 0.27–0.31 | **1.00** | **1.00** | **1.00** | **1.00** |
| L11 recomb. | 0.33 | **1.00** | **1.00** | **1.00** | **1.00** |
| L12 d4/d5/d6 | 0.30–0.36 | **1.00** | **1.00** | **1.00** | **1.00** |
| NL transfer | 0.30 | 0.81 | 0.81 | 0.82 | 0.82 |

Gate verdict: **PASS.** L3 (assignment), L4 (2-hop), L8/L9 (unseen
transfer) go from chance to 1.000 with a zero-parameter readout. The
v0.6 failure is repaired at the representation level.

Two honest qualifications found during analysis and fixed in reporting
(not in data): (1) v0.6's L5 has **26/96 items (27%) whose answer is
missing from the candidate set** (`sorted(out)[:4]` amputation in
`_cand_entity`) — those items are unanswerable by ANY candidate scorer
including v0.6's head; all v0.7 levels guarantee inclusion via
`_cand4`. (2) L6 k=8 prompts (~140 chars) exceed the 128 context, so
k=8 is out-of-context for every variant, not a reasoning cell.

## 10. Reasoning (L1–L12, head vs frozen)

The learned head (identical NLL candidate scoring for all variants):
**0.000–0.002 everywhere** — 1632 items, 5 variants, 3 seeds. The
prediction distribution is a delta on `" Aster."` (~1630/1632; v0.6
found 864/864 on fixed_099). The head is a constant premise-absent
guesser: next-token cross-entropy never rewards relational
discrimination, so optimization converges to the same heuristic with or
without directional structure underneath.

The §20 core test (`A→B,B→C ⊢ A→C`, unseen symbols `X→Y→Z`, depth 4–6
`P→Q→R→S`): **passed by the frozen representation** (L4/L11/L12 = 1.00
incl. unseen splits), **failed by the head** (0.00). The mechanism is
learned-then-readable but not learned-then-used.

## 11. Generalization (unseen symbols and structures)

Frozen seed-means: seen **0.945±0.001**, unseen **0.950±0.000** —
parity within noise on all 12 directional runs. L9 (fully unseen
entities AND roles) = 1.00; L8 (mixed) = 1.00; NL paraphrases = 0.81.
Randomization test (§21): identities are re-randomized per episode and
accuracy does not move — **no memorization signature anywhere**.
The one gradient: NL < symbolic (0.81 vs 1.00), i.e. surface variation
costs ~0.19 even with multi-carrier matching — composition is robust,
paraphrase is partial.

## 12. Distractors

- Inherited L6 (different-carrier distractors): 1.00 at k = 0/2/4;
  k = 8 out-of-context (see §9).
- Adversarial same-carrier DISCONNECTED probe (new, seed 42, 48/k):
  frozen = **1.000 at k = 0, 2, 4, 8** for B/C/D/E; A ≈ 0.2 throughout.
  Superposition interference from 8 same-carrier facts: unmeasurable.
- Methodological note (kept as evidence, first run discarded for the
  right reason): the initial adversarial version used distractors
  touching the chain (`B links to A`, `A links to C`), which create
  GENUINELY VALID alternative 2-hop endpoints (A→B→A, A→C→B) — accuracy
  collapsed to 0.54/0.31/0.21 as task ambiguity, not interference.
  Distractor design must preserve answer uniqueness; the disconnected
  rerun does.

## 13. Language modeling

Seed-means (synthetic val):

| | A | B | C | D | E |
|---|---|---|---|---|---|
| val loss | 2.00±0.05 | 2.11±0.07 | **1.86±0.05** | 2.12±0.07 | **1.86±0.06** |
| perplexity | 7.4 | 8.3 | **6.4** | 8.3 | **6.5** |
| token acc | 0.43 | 0.39 | **0.44** | 0.39 | **0.44** |

Directional edges alone cost a little fit (B/D worse than A);
slot-position more than repays it (C/E best overall). The v0.2 640-item
head eval at train time: 0.15–0.23 (chance ~0.17) — consistent with the
extended-benchmark head null (the v0.2 eval has no Aster candidate to
exploit). No catastrophic LM degradation anywhere; C/E strictly dominate
the baseline on fit.

## 14. Generation

Representative (greedy + t=0.7, fixed prompts, saved verbatim in
`experiments/results_v07/generations.txt`, failures included by policy):
all variants produce locally word-like but incoherent continuations
with heavy repetition (`links to` / `is is` loops, entity-name salad).
E shows marginally more relational vocabulary reuse; neither model
maintains a relationship across its own continuation. Generation
quality is weak for every variant and does not differentiate them —
consistent with token accuracies ~0.4 at char level.

## 15. Efficiency

Training ~3 min/run CPU (819,200 tokens, ~4.8k tok/s); full eval
(head + frozen × 2 modes + LM + gens) ~4–7 min/config CPU; frozen
scoring overhead after one forward pass is sub-second per item
(vectorized alignment, 70× optimized during the experiment).
Throughput at inference: 26k–46k tok/s CPU. Peak memory:
unmeasurable/n/a (tiny model, CPU). Total experiment wall: ~40 min
training + ~90 min eval + analysis, all local CPU (Intel Arc iGPU
unused; CPU path required and used).

## 16. Statistical robustness

Per-seed values (frozen overall): B 0.977/0.979/0.977,
C 0.979/0.977/0.978, D 0.978/0.979/0.978, E 0.979/0.977/0.979,
A 0.330/0.313/0.336. SDs ≤ 0.01 on every headline cell (n=3,
descriptive). LM per-seed spreads ±0.05 val. No seed-dependence in any
conclusion. **Robust**: directionality, frozen 1.00s, head 0.00s,
seen/unseen parity, distractor 1.00s, LM ordering C/E<A<B/D.
**Uncertain**: exact NL ceiling (0.81±0.03, carrier-coverage
dependent). **Confounded-and-controlled**: L5-unanswerable (v0.6
artifact, excluded), L6-k8-OOC (context, excluded), first adversarial
probe (ambiguity, replaced — both versions archived in
`distractor_adv_v07.json`).

## 17. Failure analysis

First failed representation test: NONE — all §17 diagnostics pass on
trained codebooks, sharper than at init. First failed reasoning level:
the HEAD at L1 (0.000) — the earliest, most basic level. Failure class:
**utilization/computation, not representation or optimization**: the
signal is present (frozen 1.00), the optimizer is healthy (loss falls,
gradients finite, resonance weights move), but the linear head over the
final vector cannot convert preserved directional structure into
candidate-discriminating NLLs, and nothing in cross-entropy training
pushes it to. This is v0.5's Case 4 one level up: structure preserved
AND algebraically addressable, but not used by the learned decoder.

## 18. Scientific conclusion

Do not exaggerate: v0.7 did NOT build a genuinely compositional small
language model — the model (head) generalizes nothing relationally.
But v0.7 DID prove the precise representational claim it set out to
test: explicit directional binding (`R(role) ⊙ F(filler)`, +0 params)
writes ordered role–filler structure into the HDC trace so faithfully
that a zero-parameter readout composes 1-hop facts into 2/3/4/5/6-hop
answers for seen AND unseen symbols under distractors. The v0.3→v0.6
chain (forgetting → bundling-cleared → commutative-binding) gains its
final link: commutativity was load-bearing, and removing it works. What
remains is the decoder: a 147k-param model whose head ignores
everything except premise absence. The project is one subsystem (a
trainable structure-consuming readout) away from the real test, with
the frozen battery as its acceptance metric.

## 19. Next step

**Exactly one: add a small trainable unbinding-query head — score each
candidate E by `cos(T ⊘ R(q), F(k(E)))`-style role-conditioned match
with ≤256 learned parameters, optimized JOINTLY with the LM loss (plus
an auxiliary in-context relational loss on the synthetic chains) —
and require it to beat the Aster heuristic on held-out L3/L4 without
moving LM loss.** Rationale: the frozen battery proves the trace
already contains the directional signal in exactly this addressable
form; v0.6's trilinear failure and v0.7's head null together show the
missing piece was never more trace structure but a decoder that
queries it. If a 256-param joint head still collapses to the heuristic,
the diagnosis moves to the training objective itself.

---

## Appendix — reproducibility

- New files (additive; `model.py`, all prior code/reports/results
  untouched): `directional_binding.py`, `v07_model.py`, `v07_data.py`,
  `v07_readouts.py`, `run_v07.py`, `eval_v07.py`, `analyze_v07.py`,
  `probe_v07_distractors.py`, `configs/v07/v07_{B,C,D,E}.yaml`,
  `tests/test_directional_binding.py` (22),
  `tests/test_v07_model.py` (15), `tests/test_v07_readouts.py` (11).
- Runners: `python run_v07.py --suite --seeds 42,43,44` (~40 min CPU);
  `python eval_v07.py` (~90 min CPU, skips completed);
  `python analyze_v07.py` (summary + 10 plots + scorecard + generations);
  `python probe_v07_distractors.py` (~20 min CPU).
- Artifacts: `experiments/results_v07/` — 12 train dirs
  (config/history/evaluation/metrics/checkpoint), 15 eval JSONs,
  `v07_summary.json`, `distractor_adv_v07.json`, `scorecard.md`,
  `generations.txt`, `plots/` × 10. Checkpoint binaries on disk per
  policy (`*.pt` git-ignored); all metric JSONs committed.
- Statistics: per-seed + mean + population SD; n=3 descriptive;
  benchmark n=1632 (864 v0.6-identical + 768 new); distractor probe
  n=48/cell.
- Full test suite: 171/171 green (127 preserved + 44 new).
- v0.6 note for future readers: 26/96 L5 items lack their answer in
  the candidate set (unanswerable by construction); L6 k-scaling in
  v0.6/v0.7 inherits it unchanged.
