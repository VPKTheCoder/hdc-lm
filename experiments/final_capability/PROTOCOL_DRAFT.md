# PROTOCOL_DRAFT v1.0-draft — "Factor-Aligned Reader" (FAP) / Final Capability Challenge

> STATUS: draft for adversarial review (before any training or test-touch).
> Will be re-frozen as `PROTOCOL.md` v1.0 after review + reconciliation.
> No learned-model training exists yet. The only executed artifact in this
> directory is the read-only audit (`audit_random_encoder.{py,json}`).

Substrate (frozen, read-only):
`experiments/results_v07/v07_E_full_exp_seed42/checkpoint.pt`
SHA256 `5c5f40a0250f307f14d194adcb8b794622bcb487c1e75a68b57f51601d1184c6`,
config: directional_binding + structured_position + structured_memory,
fixed_decay 0.99, adaptive off, D=128, ctx=128, 2 blocks. Validity
conditions re-asserted at load (same asserts as ADP).

---

## 1. Research question (levels; one claim per level)

| Level | Question | Measurement |
|-------|----------|-------------|
| L1 info | Are ordered relational facts recoverable from frozen traces on a FRESH corpus? | frozen-readout battery (ceiling; already ≈1.0 historically) |
| L2 algorithm | Does a hand procedure extract them? | the same frozen readout IS the algorithm (oracle reference only) |
| L3 learned access | Can a TRAINED decoder acquire an extraction procedure? | primary arm's test accuracy vs pre-registered thresholds |
| L4 compositional | Does it transfer to unseen entities/pairs/inverse/multihop? | pre-registered held-out batteries B2/B3/B4(+B5/B7) |
| L5 end-to-end | Does the learned system answer with no oracle input? | arm definition: outputs candidate scores from declared inputs only |

## 2. Data (fresh; deterministic; audited)

Generator `fc_data.py` (new module; mirrors v0.7/v0.9 generator conventions):

- **Names:** 2–4 char, initial = distinct uppercase letter within each item;
  continuation chars from the lowercase in-vocab set. Global registry:
  every name is unique across train/val/test/B* (audit: zero overlap);
  B2 additionally uses initials from {J K L M N O P Q} which never appear
  in any train/val text (chars themselves processed fine by the frozen
  codebook — they are in the 54-token vocab).
- **Roles:** X U V W Y Z (train), + {R S T} reserved for an unseen-role cell.
- **Fact templates (train only):**
  - link fact: `N links to N.` (the ONLY link carrier in training);
  - role fact: `N is the X.` (only role carrier in training);
  - contrast pair: `N is above N.` / `N is below N.` (recency-safe,
    equal-length carriers);
  - 0–2 jitter role facts as distractor buffer (k ∈ {0,2,4} in B5).
- **Queries (train mix):** succ `Who does N link to?` (40%),
  pred `Who links to N?` (25%), role `Who is the X?` / `What is N?` (20%),
  2-hop `N reaches in two hops` (15%).
- **Prompt:** `premises + " " + query` (historical `build_prompt` order),
  tokens ≤ 128 (regenerate otherwise; regeneration rate reported).
- **Candidates:** closed 4-set, ALWAYS containing the answer
  (`_cand4`-inclusion asserted by unit test): answer + 2 distractors drawn
  from the item's own entities (for chains: intermediates) + premise-absent
  ` Aster.`
- **Split integrity:** train 6000 / val 1200 (gen_seed 90909);
  test batteries (gen_seed 90910, disjoint names):
  - B1 pool-match, n=200 (succ/pred/role/2-hop mixed as train);
  - B2 fresh-initials (J–Q everywhere: names in facts AND queries),
    n=160;
  - B3 recombination: premises `A→B, C→D, B→E, D→F` (all train-pool
    symbols at the item level, pair combinations novel), query unstated
    two-hop, n=120;
  - B4 inverse battery: for each fact pair, both succ and pred queries
    with matched candidates (direction parity), n=160;
  - B5 two-hop + k∈{0,2,4} same-carrier connected distractors (answer
    uniqueness preserved), 48 each, n=144;
  - B6 role battery (L1/L2/L3-style incl. swap), n=160;
  - B7 surface transfer: succ `N is connected to N.` /
    `N connects to N.` and pred `Who is linked from N?` — carrier strings
    NEVER seen in training, n=120.
  Total test = 1064 items (4-way closed candidate sets; chance = 0.25/item).
- **Anti-shortcut structuring (audited mechanically):** fact order shuffled
  per item; answer NOT systematically last (audit asserts P(answer-last)
  ∈ [0.2, 0.5] in train and each battery); recency heuristic measured as a
  baseline; distractors reuse carrier words; names never uppercase-shared
  within an item.

Manifest: `data/manifest.json` with per-battery SHA256, name registry hash,
audit counters (leaks must all be zero or the run aborts).

## 3. Frozen feature layer (shared by every arm; documented as substrate I/O)

Per item (precomputed once, fp16-on-disk, asserted finite):

1. `E ∈ R^{S×D}` — block0 differenced edges of the FULL prompt span,
   position 0 (unary) MASKED OUT (matches frozen readout convention),
   padding masked.
2. `base[c]` — LN¹(block0) codebook vector per unique char of the item
   (including candidate chars). The *mapped alphabet*
   `m_c(t) = roll^{t+slot(t)}(base[c])` is computed at batch time by the
   frozen function (rolls are cheap; exact same math as
   `v07_readouts._mapped`). This is substrate IO, not learned, and carries
   no content information beyond (char-id, position).
3. position index t, slot id (t mod 3) per position.

FORBIDDEN features (mechanically enforced, see §8): any similarity between
E and reconstructed pair keys; premises/answer metadata; oracle scores of
any kind; answer positions; anything computed from the answer or candidates
*beyond their own frozen code vectors and ids*.

## 4. Arms (compact ladder — each addresses a documented mechanism)

Selection rule: smallest informative set from the mathematical audit
(DESIGN_REVIEW §2–3); no arm is added later without a protocol bump +
review.

| Arm | Inputs | Purpose |
|-----|--------|---------|
| `tap` (PRIMARY) | E + mapped alphabet + pos/slot | the factor-aligned reader; L3–L5 test |
| `tap_nocd` (= DR-B control) | E + learned char embeddings + pos/slot | generic-reader control (no alphabet): separates "factor legibility" from "architecture" |
| `mlp_qa` (ADP-lineage meter) | E + pos one-hot only, 2-layer MLP head over candidates | generic non-multiplicative decoder meter — expected to show shortcut-level behavior; prevents over-claiming if `tap` merely matches it |
| `control_shuffle` (1 seed) | as tap; training labels permuted (fixed perm seed 1717) | negative control |
| `control_onehot` (1 seed) | candidate one-hot only (no trace inputs) | positive control for metric/label machinery |

### 4.1 `tap` architecture (fixed; param count asserted ≤ 200k before smoke)

- d_model = 64. Learned: edge/pos/slot embedding projections, 2
  transformer-style blocks (attention + MLP, RMS-norm or LayerNorm),
  candidate-side projection from `[learned candidate-char embedding;
  provided m_c(t) projections]`, an explicit multiplicative rebind channel
  `r_c(t) = E_t ⊙ (diag_scale(m_c(t)))` with ONE learned diagonal per side
  (the minimal multiplicative interaction — directly answers v0.8's
  documented gradient diagnosis: "no multiplicative interaction exists
  between a query-derived vector and the trace anywhere in the trainable
  path"), attention pooling over positions per candidate, scorer MLP → 4
  logits (closed set).
- Learned vs frozen boundary: rolls/LayerNorm/gamma/edges/alphabet/`slot` = frozen
  substrate IO (0 parameters); all attention/MLP/gates/scorer/embeddings =
  trained. No oracle computation anywhere.
- Multi-hop capacity: layer-2 attention can chain evidence (query
  entity-anchored attention → retrieve fact span anchors → final answer
  anchor). No auxiliary hop heads in v1.0 (if smoke shows the chain loss
  signal stalls, an auxiliary per-hop supervision arm re-enters as a
  documented deviation + re-review, NOT as silent addition).

### 4.2 Training

Adam lr 1e-3, weight decay 1e-4, batch 32, gradient clip 1.0; val-check
every 100 steps; early stop patience 12 stale val-CE checks; cap 8000
steps; model selection = best val candidate-CE (accuracy tiebreak);
threads=1, `python -B`, deterministic init seeds 42/43/44 (torch.manual_seed
+ python random for weight init only; data generation independent of arm
seeds). Eval-time: single forward pass per item, argmax over 4 candidates.
Test batteries touched exactly once per (arm, seed) at the end of all
training (test access policy §7.4).

## 5. Metrics (exact definitions)

- Exact closed-set accuracy per battery = mean(pred == answer).
- Micro = pooled exact over all test batteries; per-battery macro reported
  separately (never only micro).
- Secondary: answer-character accuracy (predicted char == answer char for
  single-char candidates; `" Aster."` handled as its own label), succ/pred
  parity gap, per-carrier acc, per-position-band acc (bands
  t<10 / 10–30 / 30–60 / ≥60), answer-is-last vs not (recency diagnostic),
  val-curve trajectories, parameter drift per seed.
- Uncertainty: Wilson 95% CI per battery/arm/seed; correlation caveat:
  items share templates; CIs are reported but no claim treats them as
  fully independent across items of the same battery.

Chance: every battery is a closed 4-candidate set → chance = 0.25 exactly;
recorded per battery in RESULTS.json with the count n.

## 6. Pre-registered thresholds and verdicts (FROZEN — set before any test touch)

| ID | Quantity (median across seeds 42/43/44; and per-seed minimums) | Threshold |
|----|----------------------------------------------------------------|-----------|
| T1 primary | micro exact over all batteries | ≥ 0.60, each seed ≥ 0.50 |
| T2a | B2 fresh-initials exact | ≥ 0.40 and (B1 − B2) ≤ 0.20 |
| T2b | B3 recombination | ≥ 0.40 |
| T2c | B4 inverse (succ and pred both reported) | each direction ≥ 0.40; gap ≤ 0.20 |
| T2d | B5 two-hop+distractors (k=0/2/4 all) | ≥ 0.40 |
| T2e | B6 role battery | ≥ 0.40 |
| T3a | `control_shuffle` micro | ≤ 0.30 |
| T3b | no-query intervention on `tap` | ≤ 0.30 |
| T3c | wrong-codebook intervention on `tap` | ≤ 0.30 |
| T3d | strongest shortcut baseline micro (last-entity / first-entity / position-majority, computed on val; form fixed here) | primary_micro − baseline_micro ≥ 0.10 |
| T3e | `tap_nocd` on batteries | reported; if `tap_nocd` ≥ `tap` − 0.05 on micro, success is ARCHITECTURE-attributable, not factor-attributable → verdict capped at PARTIAL |
| T4 | `mlp_qa` micro | reported (expected ≤ 0.40; no gate) |
| T5 | oracle ceiling (frozen readout batteries) | reported as ceiling; no gate |

Threshold justification:
- 0.60 micro = 2.4× chance; above every shortcut pathway observed anywhere
  in the repo's history (pos_majority 0.20–0.36 band; head 0.00; ADP
  balance meters 0.14–0.20) while well below the oracle ceiling ~1.0 —
  attainable if the hypothesis is true, not attainable by luck or
  known shortcuts.
- 0.40 on held-out batteries = 1.6× chance with CIs; "materially above
  chance" without demanding parity with in-pool (which a fully compositional
  procedure should roughly achieve, but the conservative margin protects
  against punishing realistic distribution shift).
- Failure line (for FAIL verdict): micro < 0.35 ≈ shortcut band.

Decision mapping (project-level; mechanical `fc_decision.py` evaluator):
- ALL of T1∪T2∪T3 pass → **GO evidence**, project verdict CONTINUE.
- T1 passes, ≥1 of T2/T3e fails → **REVISE** evidence, verdict ONE
  TARGETED FOLLOW-UP (the follow-up is the named failing battery's
  mechanism).
- T1 fails but controls all valid → verdict CLOSE HDC-native LM line
  (representation accessible in principle, inductively inaccessible —
  with the honest caveat clause from §10 of the mission).
- Control failure (T3a–c violated, or data audit nonzero) → invalid run;
  no verdict until diagnosed.

## 7. Compute, stopping, access policy

- CPU-only (verified: torch 2.13.0+cpu; no CUDA/XPU). threads=1,
  deterministic. RAM plan: features ≈ 0.5 GB; checkpoints < 100 MB.
- **Smoke (≤ 45 min):** train 600-item subset, 1 seed (42), steps ≤ 1500;
  gate = val micro ≥ 0.40 (on internal val slice) OR train acc ≥ 0.7 with
  val acc > 0.5 — if absent, HARD STOP, diagnose (no full-run spend).
- **Primary (≤ 3 h wall):** data gen ≈ ≤ 15 min; training arms
  (tap×3 seeds, tap_nocd×3, mlp_qa×3, controls 1 seed each) ≤ 2.5 h;
  battery eval + oracle ceiling ≈ ≤ 10 min.
- Test access policy: batteries touched once per (arm, seed) after ALL
  training/selection completes; no threshold/design changes after any test
  value is seen (protocol bump + review + DEVIATIONS.md if ever needed).
- Stop conditions: smoke fail; NaN/divergence; budget overrun > 25%
  (documented deviation); any data-audit nonzero (hard abort).

## 8. Input-integrity tests (unit tests, must pass before smoke)

1. `test_no_oracle_features`: static scan asserts no function of the
   feature layer computes cos/dot between recovered edges and
   reconstructible pair keys (name-level greps + arithmetic assertions on
   feature tensors: no feature column correlates with the matched-filter
   scalar beyond chance on a probe batch).
2. `test_alphabet_content_free`: m_c(t) identical across two items of the
   same length (diff = 0) — input construction, not content.
3. `test_candidate_inclusion`: for every generated item, answer ∈ candidates.
4. `test_registry_uniqueness` + `test_initial_distinct_within_item`.
5. `test_recency_not_fixed`: P(answer last) within [0.2, 0.5].
6. `test_context_fit`: 0 regenerated > threshold (2%) prompts.
7. `test_edges_match_frozen`: e_t recomputed two ways (trace recurrence vs
   edge_sequence) identical on a probe batch (exactness of differencing).
8. `test_chance_and_denominators`: every battery = 4 candidates; n recorded.

## 9. Deviation policy

Any implementation change (even import-only crashes before any metric, as
in ADP) is logged in `DEVIATIONS.md` with: what, why, protocol impact.
Changes affecting hypothesis/metrics/split/decision criteria → protocol
version bump + reviewer re-check BEFORE any further test touch.

## 10. Planned artifacts

`PROTOCOL.md` (v1.0 frozen), `RESULTS.json`, `REPORT.md`, `DEVIATIONS.md`,
`run_log.txt`, `fc_data.py`, `fc_features.py`, `fc_model.py`, `fc_train.py`,
`fc_eval.py`, `fc_decision.py`, `run_fc.py`, tests in `tests/test_fc_*.py`,
`data/manifest.json`, checkpoints under `results/ckpt_*.pt`.

## 11. Out of scope (explicit)

No claim about general intelligence, real corpora, transformer comparison,
LM throughput/product value, or substrate redesign. A positive result here
supports exactly one sentence: *with public factor inputs, gradient-trained
compact decoders can acquire compositional relational extraction over this
frozen HDC substrate (and the same experiment isolates what was missing in
v0.8/v0.9/ADP)*.
