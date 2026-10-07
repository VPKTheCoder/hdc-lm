# HDC-LM v0.6 — Structured Reasoning Experiments

## 1. Executive summary

v0.6 asked whether the relational information v0.5 proved *preserved* can
be *computed with*: first via frozen zero-parameter algebraic readouts
(Stage 1, mandatory), then — only if justified — via a minimal learned
reasoning mechanism (Stage 2).

Stage 1 (864-item benchmark, 9 levels, seen/unseen splits, 7 readouts ×
6 stages, 3 seeds × 2 checkpoint families): candidate-scoring readouts
built from raw codebook keys fail everywhere that matters
(L1–L9 ≈ chance; margins centered at zero; L3 assignment 0.25–0.41,
seed-noisy). The learned head is worse still (0.000 on all 864 items —
the constant `" Aster."` heuristic). A mandated Case-C investigation
(query construction, binding orientation, stages, geometry) then showed
the failure is partly key mismatch: with **exact-geometry keys**
(bit-replicated `bound_hv` incl. LayerNorm/roll/step), single-fact
retrieval succeeds — L1 0.868, L2 0.931–0.951, seen AND unseen — while
assignment (L3) and chains (L4–L6) stay at chance. The baseline
checkpoints replicate the dissociation cleanly (L2 0.94–1.00 where the
target is last, L1 chance where it is oldest: forgetting, not reasoning).

Stage-1 gate: **CASE B** — storage and single-fact retrieval work;
compositional computation does not. Stage 2 was therefore triggered.

Stage 2 (one-step trilinear readout, **129 parameters, +0.088%**,
frozen base, Adam/full-batch/400 steps on 192 fresh L1+L3 items):
memorizes train (0.94–1.00) but does not generalize relationally —
held L1 0.31–0.50, held L3 0.31–0.43, L8 0.38–0.47, L9 0.05–0.31, no
distractor scaling. Critically, the **no-query ablation meets or beats
the structured module** (held L1 0.61–0.64 vs 0.31–0.50; L3 0.44–0.48
vs 0.31–0.43): the learned weights implement presence/salience matching,
and the query-rebinding component contributes nothing. Randomized-query
training collapses L1 (0.18–0.22); test-time query shuffling drops
ckpt42 to chance but not ckpt44 — the mechanism is not a relational
computer.

Overall diagnosis: the block is now the **representation format for
binding** — commutative single-char products with no role–filler
structure written into the trace — not decoder capacity. A 129-parameter
HDC-grounded learner cannot extract assignment that no candidate
projection addresses. The single recommended next experiment (§19)
changes the binding algebra, not the decoder.

## 2. Research question

> Can the relational information already preserved by the HDC
> representation be algebraically decoded and used for reasoning —
> and if not by zero-parameter means, by the smallest structured
> computation?

Answer in stages: representation vs computation/decoding, with the
depth curve (one operation first) treated as evidence, never skipped.

## 3. Prior evidence

v0.3: temporal forgetting (γ ≈ 0.64–0.69, flip cosines ≈ 1.0, probes at
chance). v0.4: fixed γ = 0.99 restores retention curves and the F-final
probe (0.303) but reasoning stays at chance and LM loss worsens (1.99);
optimizer prefers forgetting. v0.5: binding healthy (48/48 retrieval,
unbind 1.0); bundling at theory rate (learned ≈ random-HV control);
cross-config `bundle(A-X,B-Y)` vs `bundle(A-Y,B-X)` cosine ≈ 0 with
64/64 self-match; no memory-stage collapse; yet swap accuracy 0/48
(constant heuristic), relational donors causally weightless, linear
probes ≈ chance. Classification: Case 4 (preservation everywhere,
computation missing). v0.5 also corrected the record: v0.3/v0.4
residual/final donor nulls were silent no-ops (override keys never
re-injected); v0.6 uses verified paths only (regression-tested).

## 4. Stage 1 methodology

Frozen v0.4 fixed-γ=0.99 checkpoints (seeds 42/43/44; baselines for
comparison). No training, no architecture change, no new parameters.
New benchmark `reason_data.py` (864 items, gen seed 7): L1 retrieval,
L2 binding, L3 swap, L4 two-hop, L5 three-hop, L6 distractors
(k = 0/2/4/8), L7 contrast (above/below, same length), L8 reassign
(seen roles × unseen entities), L9 generalization (fully unseen
symbols); seen/unseen splits throughout. Oracle hygiene: readouts
receive ONLY (trace vector, query-string parse, closed candidates,
codebook HVs) — never premises/answers/metadata (AST + signature tests
plus a behavioral no-premise-path test). Seven readouts (direct raw/step,
resonance raw/step, unbind raw/step, chained prototype scoring) × 4
stages (b0/b1 trace, b1 memory, final), plus identical-candidate head
baseline and premise-aware heuristic controls (recency/first/absent,
labeled as controls, not readouts).

## 5. Algebraic readout results

All 7 readouts × all stages ≈ chance on every level (fixed_099
seed-means, n = 48/cell, chance 0.25): L1 0.18–0.35, L2 0.14–0.31,
L3 0.25–0.41 (SDs 0.16–0.26 — seed noise; best cells inconsistent
across seeds, e.g. L8 0.48/0.63/0.13), L4 0.10–0.35, L5 0.10–0.27,
L6 0.08–0.37, L7 0.23–0.43, L8 0.27–0.41, L9 0.28–0.44. Margins center
at zero (L3/direct/step: mean −0.009, 48% positive — no signal).
No stage rescues any readout; `final_normed` is worst (L4: 0.00 —
systematically wrong). Baseline checkpoints: identical chance-level
picture. The learned head scores 0.000–0.010 on all 864 items.

## 6. Retrieval results

Raw-codebook retrieval fails even single-fact items — so the mandated
Case-C investigation ran: (a) **query construction**: prefix-trace
battery (trace at last-premise position; position uses token counts,
never content) — L4/L7 elevate to 0.33–0.42 but exactly on
recency-solvable items (answer = last-mentioned; heuristics match or
exceed readouts everywhere), L3/L6/L8/L9 stay at chance; (b) **binding
orientation/permutation**: raw vs step-keyed vs pos-variants — no
difference; (c) **stages/normalization**: 6 stage-variants — no rescue;
(d) **geometry**: margins ~0 — the separation direction in T-space is
not addressed by any codebook key; (e) **candidate scoring**: 7
readouts, closed sets — consistent null. Then the discriminator:
**exact-geometry keys** (replication verified cos = 1.000000 against
the true `bound_hv`) recover single facts — fixed_099 L1 b0
**0.868** (0.83/0.92/0.85), L2 b0 **0.931–0.951**, seen and unseen —
while the baseline dissociates (L2 0.94–1.00 where the role is last,
L1 chance where the entity is oldest). Retrieval is accessible; the
earlier null was key mismatch, not absent information.

## 7. Composition results

1-hop assignment (L3) and 2/3-hop chains (L4/L5) fail under every
readout, frozen or (Stage 2) learned: L3 0.25–0.43, L4 0.10–0.35
(recency-confounded cells excepted), L5 0.06–0.27, chain-prototype
scoring worst of all (0.08–0.13 — expected: elementwise binding
**commutes**, so pair prototypes cannot encode link direction;
pinned by a dedicated test). No readout beats the best applicable
premise-aware heuristic on any level.

## 8. Generalization

Unseen symbols behave like seen symbols throughout (L1/L3/L9 unseen ≈
seen within noise) — where readouts work (exactkey: unseen L1 0.868,
L2 0.931) they work for arbitrary symbols, i.e. structurally, not by
memorization. Where they fail, they fail equally. Stage-2 transfer:
L8 0.38–0.47, L9 0.05–0.31 (ckpt42 L9 0.05 — systematic inversion,
uncertain). No evidence of learned relational computation surviving
symbol change.

## 9. Stage-1 decision

**CASE B** — zero-parameter readout solves single-fact retrieval
(exact-geometry: L1 0.87, L2 0.95) but not assignment or composition
(L3–L5 ≈ chance): the representation supports storage and retrieval
but lacks a mechanism for compositional computation. Not A (nothing
broadly solved), not C (retrieval IS accessible with correct geometry),
not D (readouts are not strong). This is the primary Stage-2 trigger.

## 10. Stage-2 architecture

One-step trilinear readout (`reason_block.py`; `model.py` untouched,
base frozen, 129 params): `r0 = T (*) q` (rebind query role into the
prefix b1 trace — algebraic), `score(E) = Σ_d w_d·r0_d·k(E)_d/τ`
(learned three-way match). Every operation is HDC-grounded; the only
learned objects are per-dimension weights and a temperature. Ablation
matrix: A head (0.0), B frozen exactkey/direct (L1 0.87/L2 0.95,
L3 chance), C trilinear, D no-query (rebinding removed),
F rand-query training + shuffled-query test (negative/causal controls).

## 11. Parameter budget

Base 147,458 (frozen) + module 129 = 147,587 (+0.088%). No architecture
change: existing checkpoints load unchanged; default forward path
bit-identical (tested). Scoring cost 53 µs/example (CPU); Stage-2 wall
time 1021 s total (feature extraction dominates; module training is
seconds).

## 12. Ablations

The decisive comparison: **no-query meets or beats trilinear**
everywhere (held L1 0.61–0.64 vs 0.31–0.50; L3 0.44–0.48 vs 0.31–0.43;
L8 0.42–0.51 vs 0.38–0.47). The weights learn presence/salience
matching; query rebinding adds nothing. Rand-query training collapses
L1 to 0.18–0.22 (below chance — needs the role, can't use noise);
test-time query shuffling drops ckpt42 L3 to chance (0.24) but leaves
ckpt44 unchanged (0.41 vs 0.43 — presence-only solution). The
"structured" component is causally inert: the module is a slightly
worse salience matcher, not a relational computer.

## 13. Reasoning depth

Not implemented beyond the frozen chain-prototype scorer (L4 0.11,
L5 0.06–0.10): per §21/§35, depth is skipped because one-step
relational computation itself failed. The depth curve's absence IS the
finding — there is no one-step operation to iterate. L4's only
elevations are recency artifacts (answer = last entity; heuristic =
1.00), which distractors (L6) remove.

## 14. Distractor scaling

Stage-1 L6 (chain + k distractors): readouts 0.08–0.37, tracking the
recency heuristic (0.25–0.35), never exceeding it. Stage-2 L3+k:
0.02–0.56 scattered with no monotone slope (e.g. ckpt44 unseen
0.27→0.02→0.13→0.08; ckpt43 0.22→0.11→0.40→0.33) — noise around a
non-reasoning floor, not tolerance. No depth × distractor matrix is
claimed: the capability it would measure does not exist.

## 15. LM performance

Separated as required. Stage 1: no training (nothing to report beyond
v0.4 references: fixed_099 val loss 1.99 vs baseline 0.62). Stage 2:
base frozen, side scorer — LM loss and token predictions are unchanged
by construction. The trilinear module improves reasoning slightly on
held L3 for one checkpoint (0.43 vs 0.25 chance) while LM stays
identical — a clean dissociation in the other direction from v0.4,
and equally honest: a reasoning-side tweak need not move LM, and here
it barely moves reasoning either.

## 16. Efficiency

147,458 frozen + 129 learned params; +53 µs/example scoring overhead
(forward-pass dominated: ~17 ms/item CPU for feature extraction);
Stage-1 wall ≈ 8 min for 864 items × 6 checkpoints (head NLL scoring
dominates); Stage-2 wall 1021 s. Peak memory: CPU, tiny model, no
concern (n/a measurable). Intelligence-per-parameter verdict: the
+0.088% bought no relational capability.

## 17. Robustness

**Robust** (3 seeds, both checkpoint families, seen+unseen): head at
0.000 (864 items); all raw-key readouts ≈ chance with zero-centered
margins; exactkey L1/L2 high with tight seeds (b0; b1 noisier);
no-query ≥ trilinear on all three checkpoints; train memorization
(0.94–1.00) with held collapse. **Uncertain**: exactkey b1 variance
(seed 44 b1 L2-unseen 0.31–0.38 vs others 0.77–0.96 — layer-1 readout
instability); ckpt42-L9 systematic inversion (0.05); L9/L8 raw-key
blips (SDs 0.15–0.27). **Exploratory**: prefix-trace elevations
(recency account favored); per-k distractor scatter. **Confounded
(controlled)**: L4/L7 recency-solvable items (heuristics = 1.00 —
readouts must beat them, none do); train memorization with 129 params
on 192 items (capacity, not understanding).

## 18. Diagnosis

Current bottleneck: **the representation format for binding, not
decoder capacity.** The trace bundles commutative single-character
products (`roll(LN(x))⊙step`); role–filler products are never written,
so assignment lives only in implicit superposition geometry that no
candidate projection — algebraic (7 readouts × 6 stages) or learned
(trilinear, query-ablated to irrelevance) — can address. v0.5 ruled out
bundling pathology; v0.6 rules out decoder-side rescue at this budget:
presence is retrievable (exactkey), assignment/composition is not
computable from this trace by any tested means. The constant-heuristic
head (0/864) is a symptom: with no decodable training signal for
assignment, optimization settles on premise-absent guessing.

## 19. Next experiment

**Exactly one: change the binding algebra so role–filler products exist
in the trace.** E.g. write `bind(role_HV, filler_HV)` pairs (with
non-commutative position separation) into `bound_hv` alongside the
step code, keeping D, γ = 0.99, budget, and data fixed; acceptance is
the v0.6 battery itself (L3 swap and L8/L9 above chance with FROZEN
exactkey-style readout, no new learner). Rationale: v0.5 proved
superposition preserves explicit products (64/64); v0.6 proved the
current trace contains no explicit products to preserve — so construct
them. If explicit products still don't decode, the diagnosis moves to
superposition capacity itself, and that will be a proven necessity.

---

## Appendix — reproducibility

- New files (additive only; `model.py`, all prior code/reports/results
  untouched): `reason_data.py`, `readouts.py`, `run_readouts.py`,
  `run_prefix_readouts.py`, `run_exactkey_probe.py`, `reason_block.py`,
  `train_reason.py`, `analyze_v06.py`, `analyze_prefix.py`,
  `analyze_prefix3.py`, `analyze_stage2.py`, `probe_v06_stage.py`,
  `probe_v06_margins.py`, `dump` n/a, `plot_v06.py`,
  `tests/test_readouts_v06.py` (12), `tests/test_reason_block.py` (7).
- Runners: `python run_readouts.py --seeds 42,43,44
  --variants fixed_099,baseline_full` (~8 min CPU);
  `python run_prefix_readouts.py` (same grid); `python train_reason.py`
  (~17 min CPU, Adam/lr 0.05/400 steps/full-batch, train seeds 101/102,
  w inits 42/43/44).
- Artifacts: `experiments/results_v06/readout_v06_*.json` (6),
  `prefix_v06_*.json` (6), `exactkey_v06.json`, `stage2_v06.json`,
  `plots/` × 6. Checkpoint binaries on disk per policy (`*.pt`
  git-ignored); all metric JSONs committed.
- Statistics: per-seed + mean + population SD; n = 3 descriptive only;
  benchmark n = 48/cell (L6: 24/k), interventions n/a (Stage 1 uses
  verified paths only), train n = 192, held n = 96/level.
- Full test suite: 127/127 green (108 preserved + 19 new).
- Oracle audit: `readouts.py`/`reason_block.py` import neither data nor
  model modules; no function takes premises/answers/metadata (AST +
  signature + behavioral tests).
