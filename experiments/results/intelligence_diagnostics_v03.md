# HDC-LM v0.3 — Intelligence Diagnostics Report

## 1. Research question

What information can the current HDC architecture preserve and use?

Concretely: when the v0.2 full-HDC model (147,458 params, val loss
`0.6175 ± 0.0041`, reasoning accuracy `0.1552 ± 0.0087` ≈ chance 0.167)
fails a reasoning task, is the required information (a) absent from the
representation, (b) destroyed by binding/bundling, (c) inaccessible to the
associative memory, or (d) present but not retrieved/used by the output
layer? This report diagnoses the current architecture only. No
architecture changes were made in v0.3.

## 2. Experimental design

**Model under test.** The three trained v0.2 full-HDC checkpoints
(`experiments/results/full_hdc_baseline_seed{42,43,44}/checkpoint.pt`),
unchanged. Learned decays read γ ≈ 0.686 ± 0.002 (block 0) and
γ ≈ 0.643 ± 0.006 (block 1), consistent across seeds.

**Stage instrumentation** (`model.py`, no new parameters, default path
byte-identical to v0.2, old checkpoints load unchanged). Per prompt, the
last prompt position is extracted at 8 stages: `token_hv`,
`block0.position_hv / bound_hv / trace`, `block1.trace / memory_output /
residual`, `final_normed`. The last prompt position is the exact vector
that scores the next token, so a probe there measures what the output
layer could use. Diagnostic mode returns bit-identical logits
(`test_diagnostics_preserve_logits_exactly`).

**Diagnostic suite** (`diagnostics_data.py`, seed 7, 280 items, schema in
`experiments/results/diagnostics/diagnostic_suite.json`). Latent metadata
(entities, relations, intermediates, depth, seen/novel) is used only to
label probes after the fact — never fed to the model:
- A `token_identity` (n=40): varied carriers ("X is here." / "X arrived."
  / "We saw X."), fixed query; half held-out (novel) entities.
- B `binding` (n=40): two ENTITY+ROLE facts, query one role.
- C `order` (n=40): consecutive minimal pairs, pair (`X follows Y.` vs
  `Y follows X.`) and triple (`A then B then C.` vs `A then C then B.`)
  variants sharing one fixed query per variant.
- D `recency` (n=48): last / first / second / repeated-entity queries over
  3–4-sentence contexts, with premise→query distances 0–3.
- E `relation` (n=32): consecutive same-entity pairs with different
  relations (above/below/left of/right of), fixed query.
- F `compositional` (n=32): `A→B, B→C`, query `A` in two hops.
- G `multihop` (n=48, 12/depth): chains of depth 1–4 with hop-1/final labels.

**Probes** (`probes.py`): nearest-centroid cosine and closed-form
linear-ridge classifiers (no hidden layers, no gradient training), plus
a pairwise same-vs-different discrimination score (AUC-style, chance 0.5)
that stays valid when test classes never appear in train. Splits are
stratified per class (a naive even/odd split was caught assigning
disjoint label sets to train/test when generation order cycled with the
label — fixed before the final runs). Held-out probes train on seen
entities and test on novel entities.

**Preservation** (`preservation.py`): pairwise cosine/Euclidean,
same-index retrieval accuracy, across/within separability ratio.

**Interventions** (`interventions.py`): replace one stage (zero, donor
swap with per-candidate length adaptation, trace←bound no-recurrence
control), re-score closed candidates, record prediction switch, NLL
deltas, correctness before/after. Donor swaps use a minimally different
prompt (entity- or order-flipped partner).

**Reasoning contrast** (Phase 7–8): 240 v0.2 synthetic eval items
(all 160 multihop + 80 others) per seed, reusing saved v0.2 correctness
(35/36/26 successes); compares final-state geometry of successes vs
failures. No rescoring, no leakage of metadata into the model.

**Statistics.** Per-seed values + mean + population SD, n=3, no
significance claims. Small-n cells (G: 12/depth; E same-length: 8 items;
interventions: n=6 pairs) are flagged uncertain.

## 3. Representation results (centroid probe, mean ± SD over seeds)

Chance = 1/n_classes (train/test class union). `final` = `final_normed`.

| probe | chance | best stage (acc) | final (acc) | reading |
|---|---|---|---|---|
| A entity identity (n=40) | 0.0625 | b0.pos 0.250 ± 0.000 | 0.146 ± 0.030 | weakly present, attenuates downstream |
| A held-out novel-pair AUC (n=20) | 0.5 | mem 0.77/0.62/0.74 | 0.75/0.63/0.74 | novel entities separable pairwise, not classifiable |
| B entity (n=40) | ~0.067 | 0.111 ± 0.031 | 0.111 ± 0.031 | at chance: with 2 entities in context, target lost |
| B role (n=40) | 0.25 | 0.561 ± 0.025 | 0.561 ± 0.025 | above chance BUT role word is in the query (recency confound, §5) |
| B joint entity\|role | ~0.056 | 0.111 (early only) | 0.000 ± 0.000 | joint binding not recoverable |
| C order answer (n=40) | ~0.118 | 0.118 all stages/seeds | 0.118 | at chance everywhere |
| D target (n=48) | ~0.067 | 0.159 ± 0.022 (final) | 0.159 ± 0.022 | weakly above chance |
| E relation, all pairs (n=32) | 0.25 | 0.563 ± 0.102 | 0.563 ± 0.102 | LENGTH-CONFOUNDED (see below) |
| E relation, same-length only (n=8) | 0.5 | 0.500 ± 0.000 every stage, all seeds | 0.500 | relation identity absent |
| F 2-hop final (n=32) | ~0.06–0.09 | 0.182 (tok, seed42 only) | 0.091 ± 0.074 | at chance |
| F intermediate (n=32) | ~0.07 | ≤0.133 | 0.033 ± 0.047 | at chance |
| G depths 1–4 (n=12 each) | ~0.10 | scattered seed-driven blips (d2 final 0.667 ± 0.471) | mostly 0.0–0.17 | at chance; too small-n for stage claims |

Per-seed finals (centroid): A 0.125/0.1875/0.125; B-ent
0.1333/0.1333/0.0667; B-role 0.5263/0.5789/0.5789; B-joint 0/0/0;
C 0.1176×3; D 0.1429/0.1905/0.1429; E-samelen 0.5×3; F-fin
0.1818/0.0909/0.0; F-int 0.1/0.0/0.0.

**Controlled-pair similarities at the decision point** (same prompt
length, so no length confound; means over pairs, all seeds):
- C order flips (n=10 pairs): cosine 0.999999–1.000000 at EVERY stage
  including both traces and `final_normed`, on all 3 seeds (42:
  0.999999; 43: 1.0; 44: 1.0).
- C triple flips (n=10): 0.999989–0.999997 at final, all seeds.
- E same-length relation flips, above-vs-below (n=4 pairs): 0.999999 at
  final, all seeds; same-item E probe exactly 0.5 at every stage.
- Entity separation (16 token-identity items): separability ratio
  (across/within distance) at final 4.20/3.61/4.01 — distinct entities do
  separate geometrically, but per-item classification stays weak (many
  classes, few examples) and pairwise same-cosine (0.83) vs diff-cosine
  (0.72) leaves a narrow margin.

Mechanism check: with learned γ ≈ 0.64–0.69, a premise token ~20
characters upstream of the decision point is discounted by γ^20 ≈
0.0007–0.001. The trace at the query end is therefore numerically
dominated by the (identical-across-pair) query suffix — which is exactly
what cosine ≈ 1.000000 shows. This is measured, not hypothesized.

## 4. Reasoning results

- v0.2 reference (carried over, not re-run): overall 0.1552 ± 0.0087,
  seen 0.1806/unseen 0.1400, depths d1–d4
  0.1575/0.1467/0.1154/0.1837 — chance-level everywhere, no depth slope.
- F/G probes above: neither final answers nor intermediates (hop-1,
  2-hop middle) are linearly recoverable at any stage, at any depth, on
  any seed — except seed-inconsistent d2 blips at n=12 that do not
  replicate (uncertain, not evidence).
- Success-vs-failure geometry (240 items/seed, final state): mean cosine
  within-success 0.363/0.526/0.459, within-failure 0.354/0.489/0.446,
  success-vs-failure 0.346/0.494/0.446. No separation on any seed:
  correctly answered items are representationally indistinguishable from
  failures. No memorization cluster and no "retrieval worked here"
  cluster were found — consistent with chance-level behavior throughout.

## 5. Intervention results (n=6 entity-swap pairs per cell)

| intervention | switch rate (mean ± SD) | per-seed | mean \|ΔNLL\| on answer |
|---|---|---|---|
| donor swap @ b0.trace | 0.333 ± 0.360 | 0.167/0.000/0.833 | 1.62/1.96/2.69 |
| donor swap @ b1.trace | 0.500 ± 0.360 | 0.333/0.167/1.000 | 1.79/2.29/1.23 |
| donor swap @ b1.memory_output | 0.833 ± 0.136 | 1.000/0.667/0.833 | 1.54/2.97/2.68 |
| donor swap @ b1.residual | 0.000 ± 0.000 | 0/0/0 | 0.000 ×3 |
| donor swap @ final_normed | 0.000 ± 0.000 | 0/0/0 | 0.000 ×3 |
| zero b1.memory_output | 0.667 ± 0.000 | 0.667 ×3 | 0.59/0.61/0.61 |
| zero b1.trace | 0.778 ± 0.208 | 1.000/0.500/0.833 | 2.61/1.42/1.30 |
| no-recurrence b0 (trace←bound) | 0.667 ± 0.236 | 0.333/0.833/0.833 | 0.25/0.72/0.82 |
| no-recurrence b1 | 0.333 ± 0.136 | 0.500/0.167/0.333 | 0.42/0.50/0.73 |

Reading (existence vs control): the trace and memory pathways are
causally live — zeroing them reliably flips predictions (0.667 with
SD 0.0; 0.778). But donor content swapped in at `residual`/`final_normed`
changes literally nothing (ΔNLL = 0.000 on all seeds): donor and base
vectors there are near-identical because both are query-suffix-dominated
(the §3 cosine ≈ 1.0 result). The memory-output swap flips predictions
most consistently (0.833) — the output is sensitive to the memory
pathway's transformation of a nearly identical input, i.e. the head
listens to memory, but memory is fed forgotten content. Trace-swap
effects are large when they occur but seed-inconsistent (SD 0.36) —
uncertain, needs larger-n follow-up, not a basis for architecture claims.

## 6. Bottleneck diagnosis

- **Temporal/recurrence bottleneck — STRONGEST EVIDENCE.** Order flips
  and same-length relation flips are cosine-identical (≥0.999989) at
  every downstream stage on all seeds; γ^20 ≈ 0.001 buries premise content
  under the query suffix. Anything the task needs from >~10 chars back
  is numerically gone at decision time.
- **Binding bottleneck — EVIDENCE.** Joint entity|role recovery is 0.0 at
  late stages; single-entity recovery collapses from 0.25 (block 0) to
  chance-level downstream and to 0.11 with two entities in context;
  above/below is exactly undecodable (0.5 at all stages, AUC 0.375 with
  same-relation pairs FARTHER apart than different-relation pairs).
- **Representation bottleneck (partial) — EVIDENCE.** Entity identity is
  only weakly present even in the best case (A: 0.146 vs 0.0625 chance;
  narrow 0.83/0.72 same/diff margin); compositional finals and all
  multihop intermediates/finals are at chance.
- **Associative-memory / retrieval bottleneck — MIXED.** Memory output is
  the most causally potent stage (swap switch 0.833), and zeroing it
  flips 2/3 of predictions — so the pathway matters. But since its input
  is already query-dominated, memory has nothing to retrieve; no evidence
  isolates memory as THE bottleneck vs its impoverished input.
- **Output bottleneck — EVIDENCE AGAINST as primary.** The head provably
  follows memory/trace perturbations (large ΔNLL); it is not ignoring
  its inputs. Success/failure items are geometrically identical, so there
  is no "retrieved but unused" cluster either.
- **Insufficient iterative reasoning — INCONCLUSIVE.** Nothing here tests
  iteration (reasoning_steps=1 fixed); iteration might help, but the
  measurements show the content it would iterate ON is already destroyed,
  so iteration is not the first intervention the evidence supports.
- **Inconclusive / uncertain:** D distance ordering (small-n,
  seed-inconsistent direction); G depth trends (n=12/depth); trace-swap
  causal magnitude (SD 0.36 at n=6); B-role decodability (query-wording
  confound — must use query-masked probes before claiming role binding
  works).

## 7. What the evidence does NOT establish

- Not general intelligence, nor any claim about HDC vs Transformers (no
  baseline was built — explicitly out of scope).
- Not that HDC cannot reason, nor that any future architecture will work.
- Not that larger models, more steps, or more data would fail (147K
  params / 400 steps / synthetic char-level text only).
- Probe accuracy is not reasoning: the B-role and full-E numbers show how
  query wording and sequence length inflate decodability without any
  reasoning occurring. The clean same-length controls (0.5 exact, cosine
  0.999999) are the results to trust.
- n=3 seeds: spreads are descriptive; nothing is significant.

## 8. Recommended architectural direction (NOT implemented in v0.3)

**Highest-value next experiment: extend the trace's effective memory
horizon so premise content survives to the decision point — e.g. a
slower / length-adaptive decay or a verbatim-preserving context pathway
— and re-run ONLY the C-flip/E-flip cosine and F/G probe cells as the
acceptance test.** Rationale: every downstream failure (order
indistinguishability, relation erasure, intermediate loss, donor≈base at
late stages) traces to §3's measured forgetting (γ^20 ≈ 0.001,
cosine ≈ 1.0), while the pathways themselves are causally live (§5). Do
not add iteration, attention, memory slots, or parameters first: if the
input to those mechanisms remains query-suffix-dominated, they cannot
help, and the v0.2 ablation already showed long fixed memory (γ=0.99)
hurts LM fit — so the horizon fix must preserve local-fit quality, which
is why the flip-cosine + probe cells (not LM loss) are the acceptance
metric. If longer-horizon traces recover flip discrimination but
reasoning stays at chance, the diagnosis moves to binding/memory next.

## Appendix — reproducibility

- Code: `model.py` (+hooks), `diagnostics_data.py`, `probes.py`,
  `preservation.py`, `interventions.py`, `run_diagnostics.py`.
- Runner: `python run_diagnostics.py --seeds 42,43,44 --results
  experiments/results/diagnostics` (CPU, ~minutes).
- Artifacts: `diagnostics_seed{42,43,44}.json`,
  `diagnostics_summary.json`, `diagnostic_suite.json`,
  `plots/{probe_by_stage,multihop_retention,retention_vs_distance,intervention_sensitivity,similarity_matrices}.png`.
- Tests: `tests/test_diagnostics.py` (16 tests); full suite 71/71 green.
- v0.2 baseline untouched: `git status` shows only additive files;
  default forward path and all 55 prior tests unchanged.
