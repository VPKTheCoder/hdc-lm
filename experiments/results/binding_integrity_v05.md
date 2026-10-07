# HDC-LM v0.5 — Binding Integrity & Associative Interference Diagnostics

## 1. Executive summary

v0.5 tested whether additive bundling of bound hypervectors destroys the
identity and relational structure of those representations, using the
v0.4 long-memory condition (fixed γ = 0.99) as the diagnostic environment.
The individual binding operation is healthy, and additive bundling is
**not** the bottleneck hypothesized: bundled traces preserve relational
assignments in a form that supports exact prototype matching, and the
learned representation bundles almost exactly like the synthetic
random-hypervector control.

Concretely, with D = 128 and γ = 0.99 across three seeds (42/43/44):

- Individual `bound_hv` analogues are perfectly distinguishable:
  48/48 pair self-retrieval top-1 = 1.0, algebraic unbinding roundtrip
  top-1 = 1.0 for entities and roles, guarded-division fraction = 0.0.
- Bundling degrades gracefully and **theoretically**: target retrieval
  1.00 → 1.00 → 0.94 → 0.90 → 0.73 → 0.44 at n = 1/2/4/8/16/32, vs
  1.00 → 1.00 → 0.94 → 0.81 → 0.69 → 0.31 for the matched-norm random-HV
  control. The trained codebook is at parity with, not worse than, theory.
- The critical cross-binding test passes at the trace level:
  `bundle(A-X, B-Y)` vs `bundle(A-Y, B-X)` have mean cosine ≈ −0.00, and
  the correct configuration wins self-match 64/64.
- The distance × bundling matrix separates the two failure axes:
  at γ = 0.99 retrieval falls gradually along **both** axes
  (n = 4: 0.94 → 0.69 → 0.44 → 0.42 → 0.38 over gaps 0–78 chars),
  while the learned-γ baseline collapses immediately along distance
  (n = 4: 0.72 → 0.10 at gap 13 — pure forgetting, as in v0.3).
- Prompt-level stage localization shows no memory-stage collapse:
  swap-pair cosine goes 1.000 (bound_hv, trivially — see §10) → 0.961
  (b0.trace) → 0.966 (b0.memory_output) → 0.941 (b1.trace) → 0.954
  (b1.memory_output) → 0.967 (final). Information is not lost downstream.
- Yet reasoning is at chance (100-item subset: 0.163 ± 0.033 fixed_099,
  0.143 ± 0.005 baseline; v0.4 full-eval reference 0.164/0.155),
  swap-item accuracy is 0/48 with a constant heuristic (both variants
  predict `" Aster."` — the candidate entity absent from the premises —
  on all 48 items), relational donor swaps move answer NLL by only
  ~0.15–0.32 and never flip a prediction (0/24, all stages, all seeds),
  and flip-label linear probes sit at 0.50–0.58 at every stage.

Decision-tree classification (§16): **Case 4 — information survives
everywhere measured, but reasoning still fails.** The next bottleneck is
structural computation, not representation preservation. Specifically,
the architecture contains **no role–filler binding operation at all**
(§3), so there is no native readout that can convert preserved
conjunctive structure into a relational decision; the linear head cannot
decode it (probes ≈ chance) and training settled on a constant heuristic.
**No Stage-2 bundling modification is justified** (§14 documents why).

Two methodological corrections made during the experiment are reported
honestly in §4: a filler-scale construction artifact (caught by
cross-checking the HV-level distance matrix against the prompt-level
gaps, then fixed and rerun) and four silent no-op intervention stages
(discovered in `model.forward_staged`; this also qualifies the v0.3/v0.4
residual/final donor-swap nulls, which used non-applied override keys).

## 2. Research question

When long-range information survives the recurrent trace (v0.4 fixed
γ = 0.99), does additive bundling of multiple bound hypervectors destroy
the identity and relational structure of those individual bound
representations? The pipeline under test:

```text
token/entity -> hypervector -> binding -> bound_hv
  -> additive recurrent bundling -> trace -> associative memory -> output
```

Four mutually exclusive localizations were pre-registered (§19 of the
brief): (A) binding/codebook weak, (B) bundling interference,
(C) associative-memory loss, (D) preservation everywhere but reasoning
fails. Only one may be claimed.

## 3. Prior evidence

v0.3 (intelligence diagnostics, `intelligence_diagnostics_v03.md`):
order flips cosine ≈ 1.0 at every stage; same-length relation flips ≈ 1.0;
relation/compositional/multihop probes at chance; joint entity|role
recovery 0.0 late; learned γ ≈ 0.64–0.69 so γ²⁰ ≈ 0.0001–0.0005;
zero-trace/zero-memory interventions flipped predictions; residual/final
donor swaps had no effect (see §7 below for a qualification);
memory-output swaps were the most potent (switch 0.833). Diagnosis:
query-suffix-dominated trace; temporal forgetting destroyed information
before memory could use it.

v0.4 (temporal-memory restoration, `memory_horizon_v04.md`): fixed
γ = 0.99 produced a genuine retention curve (order-flip cosine
0.834 → 0.979 over gaps), F-final probe 0.303 ± 0.043 (above chance, all
three seeds), but reasoning stayed at chance (0.164 ± 0.020), longer
memory worsened LM fit (val loss 1.99 vs 0.62), and the optimizer fled
constrained γ to the range floor. Conclusion: forgetting is real but
removing it is not sufficient; failure moved downstream. v0.4 explicitly
nominated the binding⊗bundling interaction as the next suspect — the
hypothesis v0.5 tests.

## 4. Experimental protocol

**Checkpoints.** Primary: v0.4 `fixed_099` condition, seeds 42/43/44
(`experiments/results/fixed_decay_099_exp_seed{42,43,44}/checkpoint.pt`;
lineage: trained in the v0.2 ablation matrix with `fixed_decay: 0.99`,
reused verbatim in v0.4 with no retraining — i.e. codebooks learned
*under* long-memory dynamics). Comparison: v0.2 full-HDC baselines,
seeds 42/43/44 (learned γ ≈ 0.685–0.689 / 0.640–0.651, D = 128,
2 layers, memory 256, vocab 55). Controls (labeled, never mixed):
`untrained_init` (fresh init, seed 0, fixed γ = 0.99) and
`synthetic-random` (N(0,1) HVs rescaled to learned mean norm 12.61,
random step vector rescaled to learned step norm 1.29).

**Binding decomposition.** Inspection of `model.py` showed `bound_hv`
is `roll(norm1(x_t), t) * step_code` — content ⊗ position ⊗ a fixed
layer code. There is no entity–role binding op in the architecture.
Three diagnostic modes isolate the components without touching the
model: `content` (E ⊗ R, pure relational binding), `stepbound`
((E ⊗ R) ⊗ step, + layer code), `pos_stepbound` (roll(E ⊗ R, pos) ⊗
step; target always at position 0 so target/distractor comparison is
position-matched). Symbols are single characters (8 entities A–H,
6 roles X–U–V–W–Y–Z), each exactly one token in the synthetic
tokenizer, so entity/role HVs are exact block-0 inputs (`token_hv × √D`).

**Grid.** Bundle sizes [1, 2, 4, 8, 16, 32]; gaps [0, 13, 26, 52, 78]
chars (v0.4 filler `"Dome waited. "`); distractor kinds
{random, entity_conflict, relation_conflict, cross}; 16 capacity trials
per (size, kind) cell; 24 swap configs (48 prompts); 24 intervention
pairs (exact n everywhere); 100-item reasoning subset (20/task × 5
tasks, seed 7). HV-level stages use the exact recurrence math
(`bundle_decay` verified bit-equal to `causal_bundle_trace` in tests).

**Corrections.** (1) The first distance-matrix build bundled *raw*
filler content HVs (norm ~11) against pair HVs (norm ~1.6), letting
filler energy dominate ~50× and collapsing gap-13 retrieval to 0.17.
The prompt-level gaps (real forward pass) showed graceful retention
instead (0.960 → 0.995), exposing the artifact. Fixed: fillers pass
through the same binding as members at absolute positions; batteries
rerun for all six checkpoints (`rerun_v05_corrections.py`). (2) Four
donor-swap stages (`memory_input` ×2, `block1.residual`, `final_normed`)
were found to be silent no-ops — `forward_staged` records but never
re-injects them. The battery was restricted to override-applied stages
(`token_hv`, `position_hv`, `bound_hv`, `trace`, `memory_output`) and
rerun. Both corrections are covered by new regression tests.

**Metrics.** Primary: cosine similarity, top-1/top-k retrieval,
correct-vs-distractor margin, unbind recovery rank, switch rate, ΔNLL.
Linear centroid flip probes are reported only as labeled secondary
evidence. No retraining; no architecture change; default forward path
verified bit-identical (`test_prompt_stage_keys_present`).

## 5. Codebook geometry

| variant | cos mean | cos SD | NN-max | eff. rank (/128) | norm mean |
|---|---|---|---|---|---|
| fixed_099 (γ=0.99-learned) | 0.002 ± 0.003 | 0.102 ± 0.002 | 0.386 ± 0.033 | 50.65 ± 0.04 | 12.61 ± 0.05 |
| baseline (γ≈0.66-learned) | −0.001 ± 0.002 | 0.153 ± 0.001 | 0.764 ± 0.020 | 46.97 ± 0.13 | 12.65 ± 0.22 |
| untrained init | 0.003 | 0.090 | 0.294 | 51.48 | ~11.3 |
| synthetic random | ~0 | ~0.088 (theory 1/√128) | — | ~51 | matched 12.61 |

Learned token HVs are approximately distinguishable — no global
collapse. But training *under short memory* correlates the codebook
(NN-max 0.76, SD 0.15, rank 47.0): forgetting dynamics pull HVs into
correlated directions. Training under γ = 0.99 preserves near-random
geometry (NN-max 0.39, rank 50.7). Step codes: norm ≈ 1.29 (b0) /
1.19 (b1), both variants; min |dim| ≈ 5×10⁻⁴, guarded-division fraction
0.0 at eps = 1e-6 (division is safe everywhere). Per-seed values are
tight (SD ≤ 0.03 on all headline stats): a **robust** finding.

## 6. Individual binding quality

48-pair pool (8 entities × 6 roles), all three modes, fixed_099:

- Pair self-retrieval (each pair vs other 47): **1.000** all modes/seeds.
- Single-pair unbinding roundtrip: entity top-1 **1.000**, role top-1
  **1.000**, guarded fraction 0.0 — the elementwise binding is exactly
  invertible here (divide by the raw constituent, match the step-keyed
  pool; the first test version that divided by the step-keyed
  constituent failed, which fixed the readout convention — §4).
- Competing-similarity structure is graded, not collapsed:
  AX–AY (same entity) ≈ AX–BX (same role) > AX–BY (both differ);
  full distributions in `binding_v05_*.json`.
- Baseline codebook gives identical 1.000s (binding quality is
  unaffected by the correlation in §5 at the single-pair level).

**Case 1 (binding/codebook) is ruled out**: `bound_hv` analogues are
highly recoverable before bundling, reproducibly.

## 7. Bundling capacity

Target = oldest member (position 0), retrieval vs target + 8
distractors, γ = model's own, `stepbound` mode, random distractors:

| n | fixed_099 | random-HV control | untrained_init | baseline (γ≈0.66) |
|---|---|---|---|---|
| 1 | 1.000 ± 0.000 | 1.000 | 1.000 | 1.000 ± 0.000 |
| 2 | 1.000 ± 0.000 | 1.000 | 0.938 | 0.979 ± 0.030 |
| 4 | 0.938 ± 0.051 | 0.938 | 1.000 | 0.417 ± 0.106 |
| 8 | 0.896 ± 0.078 | 0.813 | 0.625 | 0.125 ± 0.102 |
| 16 | 0.729 ± 0.078 | 0.688 | 0.375 | 0.083 ± 0.030 |
| 32 | 0.438 ± 0.051 | 0.313 | 0.125 | 0.083 ± 0.059 |

Margins tell the same story (fixed_099: +0.66/+0.42/+0.28/+0.16/+0.07/
−0.02 at n = 1…32; control tracks within ~0.05). Trace norms grow
2.0 → 2.4 → 3.3 → 4.9 → 7.1 → 10.0 (~√n, no explosion; the model
renormalizes anyway). `content` mode is marginally better than
`stepbound`/`pos_stepbound` (n = 8: 0.958 vs 0.896/0.896) — the step
code costs a little capacity, position roll costs nothing extra.

Reading: superposition degrades retrieval **gracefully and at the rate
HDC theory predicts for D = 128** — the learned curve is at parity with
(slightly above) the random control at every n. There is a genuine
capacity limit (n ≈ 16–32), but it is intrinsic to the dimensionality,
not a training pathology. The baseline column is *forgetting*, not
interference: the target is the oldest member and γ ≈ 0.66 buries it
by construction. **Robust.**

## 8. Distance × bundling results

`pos_stepbound`, fixed_099, seed-mean retrieval (chance = 1/9 ≈ 0.11):

| n \ gap | 0 | 13 | 26 | 52 | 78 |
|---|---|---|---|---|---|
| 1 | 1.00 | 0.83 | 0.53 | 0.33 | 0.19 |
| 4 | 0.94 | 0.69 | 0.44 | 0.42 | 0.38 |
| 16 | 0.61 | 0.58 | 0.38 | 0.33 | 0.21 |

Both axes degrade retrieval and they compound — but gradually, over
tens of chars, at γ = 0.99. Margins at n = 4 go +0.28 → +0.08 → −0.06,
consistent. The baseline at the same cells: n = 4 gives
0.72 → 0.10 → 0.13 → 0.10 → 0.14 — forgetting wipes the target within
one filler sentence. The prompt-level gaps (full forward pass, seed 42)
confirm the shape independently: swap cosine 0.960 → 0.969 → 0.984 →
0.993 → 0.995 (fixed_099; never recollapses), vs exactly 1.000 at every
gap for the baseline — replicating v0.3/v0.4. Forgetting and
interference are thus **separately measured, not confounded**: γ sets
the horizon, n sets the capacity slope. **Robust** (per-seed SD ≤ 0.17,
worst cell; ≤ 0.09 typical).

## 9. Swap/interference results

HV level (fixed_099 seed 42, 64 cross-binding trials):
`cos(bundle(A-X,B-Y), bundle(A-Y,B-X))` mean −0.0035 (range
−0.42…+0.29) — the two relational assignments are on average
orthogonal — and the correct configuration wins self-match **64/64**.
Bundled traces distinguish pure relational reassignment essentially
perfectly when the candidate structures are known.

Distractor-kind comparison (n = 8, `stepbound`, fixed_099 seed-mean):
random 0.896 ± 0.078, entity_conflict 0.813 ± 0.088, relation_conflict
0.833 ± 0.030, cross 0.792 ± 0.164. Structured distractors cost
~0.06–0.10 vs random — interference is slightly relational, not purely
generic, but the effect is small next to the n-slope (§7).
**Uncertain**: the cross-kind SD (0.164) is seed-driven (per-seed
0.56/0.88/0.94); needs larger trial counts to localize.

Prompt level (24 swap configs, full forward pass): flip cosine §10;
flip-label linear probes (secondary) 0.50–0.58 at every stage for both
variants — a linear readout cannot extract the assignment bit even
where cosine geometry separates it (cf. v0.4's identical split).

## 10. Stage-by-stage information preservation

Prompt swap-pair cosine, seed-mean (fixed_099; per-seed SD ≤ 0.017):

```text
bound_hv        1.0000  (trivially: last position is the shared query char)
trace (b0)      0.961 ± 0.005
memory_input    0.976 ± 0.004
memory_output   0.966 ± 0.008   <- no collapse across the MLP
trace (b1)      0.941 ± 0.017
memory_input    0.968 ± 0.002
memory_output   0.954 ± 0.004   <- no collapse across the MLP
residual        0.966 ± 0.003
final           0.967 ± 0.003
```

Baseline (learned γ): 1.000 at **every** stage including both traces —
full replication of the v0.3 collapse. The information-preservation
table therefore reads (retrieval/probe sense): bound-informative →
trace-informative (γ = 0.99) → memory-preserved → final-preserved.
No stage transition shows a collapse, so neither bundling (§7) nor
associative memory is the locus of loss. HV-level unbinding recovery
adds one nuance: recovering constituents by *division* from a bundle
(entity top-1 0.27 at n = 8 while direct retrieval is 0.90) — division
amplifies interference, so an unbinding readout would need clean
conditions; a retrieval-style readout is the viable format.

**Caveat on `bound_hv = 1.000`:** it does not mean binding failed; the
last prompt position holds an identical character at an identical
absolute position in both swap items, and `bound_hv` there is a pure
function of that single position (no history). History enters only at
`trace`. v0.3/v0.4 last-position stage comparisons share this property.

## 11. Random-HV control

The matched-norm synthetic control tracks the learned curves within
noise on every head-to-head cell: capacity within ±0.13 at all n
(learned slightly *above* control at n = 8/16/32), binding quality
1.000/1.000, geometry near-identical (SD 0.09 vs 0.10). The trained
representation therefore behaves **no worse than the capacity expected
from D = 128 and elementwise-mult binding**. The untrained-init control
is weaker at large n (0.625/0.375/0.125 at 8/16/32) — consistent with
random near-zero step dims crushing effective dimensions, and a
reminder that the step code's learned uniformity matters; labeled
exploratory, single init. Interpretation: the limitation is intrinsic
superposition capacity, already near its theoretical value — there is
no excess-interference pathology to fix. This control is what rules out
Case 2 rather than merely failing to confirm it.

## 12. Intervention results (n = 24 pairs, exact)

Relational donor swaps (swap assignment A-X,B-Y → A-Y,B-X) at applied
stages, fixed_099: switch rate **0.000 on all 9 stages × all 3 seeds**;
mean |ΔNLL| on the answer 0.15–0.32 (token_hv 0.23, b0 chain 0.25,
b1 chain 0.24–0.26, b1.memory_output 0.19). Baseline donor swaps:
|ΔNLL| ≈ 0.006–0.009 — the short-memory model is untouched by premise
donors because the premises are already forgotten. Erasure controls
prove the pathways are live: fixed_099 zero_trace |ΔNLL| 0.46–1.59,
zero_memory 0.62–1.81, no_recurrence 0.54–2.09; baseline zero_memory_b1
|ΔNLL| 4.27 ± 0.86 (short-memory predictions lean almost entirely on
the memory pathway). Yet **nothing flips**: switch 0.000 on all 16
cells × 3 seeds × both variants, because swap-item base accuracy is
0/48 — both variants predict `" Aster."` (the premise-absent
candidate) on all 48 items, confidently enough that even |ΔNLL| ≈ 4
does not cross the decision boundary.

Reading: pathways are causally live (large erase effects), but the
*relational assignment specifically* carries ~10× less causal weight
than the pathways themselves, and the decision rule is a constant
heuristic that ignores it. Utilization failure, measured — not inferred.

**Correction to prior reports:** v0.3/v0.4 residual/final donor-swap
nulls (switch 0.000, ΔNLL 0.000) used override keys that
`forward_staged` records but never re-injects (`trace_norm`,
`memory_input`, `residual`, `final_normed`, `logits`). Those cells were
silent no-ops, not evidence of query-suffix domination at late stages.
The trace/memory_output causal claims in v0.3/v0.4 used applied keys
and stand; the residual/final interpretation does not. A regression
test now pins the applied-key set.

## 13. Reasoning check

100-item subset (20/task, seed 7), closed-candidate scoring, no
retraining: fixed_099 0.163 ± 0.033 (per-seed 0.20/0.17/0.12),
baseline 0.143 ± 0.005 — both at chance, no task or depth slope (all
by_task cells 0.00–0.30, scattering around chance 0.17–0.25), matching
the v0.4 full-eval references (0.164/0.155, n = 640) without rerunning
them. Representation restoration (§7–§10) did not translate into
reasoning — as the causal chain requires, the check confirms the
dissociation rather than assuming it.

## 14. Stage-2 result

**Stage 2 was not triggered and no candidate variant was implemented.**
The brief permits a bundling modification only under strong evidence
for `bound_hv` informative BUT trace destroyed. The evidence shows the
opposite conjunction: bound informative (§6) AND trace informative
(§7–§10: graceful theory-matching capacity, 64/64 cross-config
discrimination, no memory-stage collapse). The capacity limit at
n ≈ 16–32 matches the random control, so no modification could beat
theory at D = 128 without changing the dimensionality or the binding
algebra itself — both explicitly out of scope (no larger models, no new
mechanisms). Modifying bundling to chase a non-pathology would be
optimizing for a positive result, against §30. The correct output of
Stage 1 is the Case-4 localization, not a variant.

## 15. Robustness assessment

**Robust** (all 3 seeds, both fresh and suite prompts, both HV and
prompt level): codebook near-orthogonality ordering
(untrained ≈ fixed099 > baseline-correlated); perfect single-pair
binding/unbinding; graceful capacity curves and their parity with the
random control; distance × size dual-degradation shape; no memory-stage
collapse; donor-swap nulls with live erase effects; constant-heuristic
predictions (48/48 both variants); chance reasoning.
**Uncertain** (seed-inconsistent or small-n): cross-distractor penalty
magnitude (SD 0.164); untrained-init large-n weakness (single init);
linear flip-probe exact values (0.50–0.58, n_test = 24).
**Exploratory**: unbind-by-division collapse under bundling (single
seed, HV level); step-code uniformity hypothesis for untrained gap.
**Confounded (fixed during the experiment)**: first-pass distance
matrix (filler-scale artifact — replaced, original values discarded,
correction rerun); first-pass memory_input/residual/final swaps
(silent no-ops — replaced with applied stages).

## 16. Diagnosis

Earliest reliable bottleneck: **none of the representation stages** —
the failure localizes to **Case 4: structural computation**.
Information path (fixed γ = 0.99): content HVs distinguishable →
elementwise binding exactly invertible → superposed traces preserve
relational assignments (theory-rate capacity, perfect cross-config
discrimination) → associative memory preserves them (no stage
collapse, live erase effects) → **linear readout cannot use them**
(flip probes ≈ chance, 0/48 swap accuracy, constant heuristic,
relational donors causally weightless). The architecture's binding op
binds content to a fixed layer code — never roles to fillers — so the
only relational structure available is conjunctive superposition, which
a linear head over a single final vector cannot decode into an
assignment decision. v0.4's "present but unstructured/unused" is
confirmed and mechanized: present, structured enough for prototype
match, but not linearly decidable, and no learned use-strategy exists.

## 17. Next experiment

**Exactly one: test an explicit unbinding readout.** Freeze a fixed_099
checkpoint entirely; at decision time, score each candidate answer by
`cos(trace ÷ role_HV, entity_HV)`-style unbind-match (and the symmetric
form) computed from the *existing* trace — no new parameters, no
attention, no iteration, no retraining. Acceptance: swap-item accuracy
0/48 → well above chance with the predicted stage signature (works
from `trace`, fails from `final_normed` if the head is the problem).
Rationale: §10 shows division-based recovery works for clean singles
but collapses in bundles (0.27 @ n = 8), so this experiment directly
tests whether the preserved-but-undecidable structure (§16) is
convertible to decisions by the algebraically correct readout — the
minimal mechanism the current architecture lacks. If it fails too, the
diagnosis moves to conjunctive capacity itself (dimension/binding
algebra), which is then a proven necessity rather than a guess.

---

## Appendix — reproducibility

- New files (all additive; no existing file modified except none —
  `model.py`, v0.2/v0.3/v0.4 code and reports untouched):
  `binding_data.py`, `binding_diagnostics.py`,
  `run_binding_diagnostics.py`, `rerun_v05_corrections.py`,
  `analyze_v05.py`, `analyze_v05b.py`, `dump_v05_numbers.py`,
  `probe_v05_followup.py`, `probe_v05_final.py`, `plot_v05.py`,
  `tests/test_binding_diagnostics.py`.
- Runner: `python run_binding_diagnostics.py
  --seeds 42,43,44 --variants fixed_099,baseline_full --trials 16
  --swaps 24 --results experiments/results_v05` (CPU, ~10 min;
  ~1.5 min/seed-checkpoint).
- Artifacts: `experiments/results_v05/binding_v05_<variant>_seed<seed>.json`
  (6), `v05_summary.json` (random control + untrained control),
  `plots/` × 7. Checkpoint binaries on disk per repo policy (`*.pt`
  git-ignored); all metrics JSONs committed.
- Statistics: per-seed + mean + population SD throughout; n = 3 seeds
  descriptive only; HV-trial n = 16/cell, swap n = 24, interventions
  n = 24, reasoning n = 100.
- Full test suite: 108/108 green (85 pre-existing preserved + 23 new
  in `tests/test_binding_diagnostics.py`, including filler-scale and
  applied-override-key regression tests).
- Plots: `v05_capacity_vs_size`, `v05_margin_vs_size`,
  `v05_distance_bundling_heatmap`, `v05_stage_preservation`,
  `v05_interference_kinds`, `v05_gap_retention`,
  `v05_learned_vs_random` — each answers one §28 research question.
