# ADP Pre-Registered Evaluation Protocol (v1.2)

**Experiment:** Aligned-Input Decodability Probe (ADP) on the frozen HDC-LM v0.7-E seed-42 substrate.
**Status:** PRE-REGISTERED. This file was written **before any decoder arm was trained** and before any learned-arm metric on any pool was computed. It may not be edited after the full run starts; any deviation is logged in `DEVIATIONS.md` (currently: none). Changelog at the bottom (v1.0 → v1.1 is a data-construction fix found by unit tests before any training; decision rules unchanged).

## 0. What ran before this protocol (permitted pre-training work)

- Phase-0 repository inspection; checkpoint load/hash/determinism verification (SHA256 `5c5f40a0…84c6`, step 400).
- `--stage prep`: dataset generation (`splits.json`), feature extraction (`features_block0.pt`, `features_block1.pt`), train-only standardization.
- Label-statistics of all pools (data properties, not model results), and the matched-filter **diagnostic** on a 6-stream test sample (449/449 top-1) — a label-alignment validity check, not a decoder result.
- **No** learned decoder was trained; **no** accuracy of any edge-based arm was computed on any pool.

## 1. Frozen substrate

- Checkpoint: `experiments/results_v07/v07_E_full_exp_seed42/checkpoint.pt`
  SHA256 `5c5f40a0250f307f14d194adcb8b794622bcb487c1e75a68b57f51601d1184c6`, step 400.
- γ = 0.9900000095 (fixed_decay=0.99, adaptive_decay off); D=128; context 128.
- Feature path mirrors the repo forward pass exactly:
  `x = token_hv(ids)*sqrt(D); p = blk._position_encode(blk.norm1(x)); s = blk.causal_bundle_trace(p); e_t = s_t − γ·s_{t−1}` for `t ≥ 1` (t=0 unary edge excluded).
- Two traces: **block0** (primary; what the frozen readout consumes) and **block1** (secondary; what v0.9 decoders consumed). Both extracted; standardization per block from train only.

## 2. Data (built, immutable; hashes at time of protocol)

`splits.json` SHA256 `4e67b1ca77d9f61cf8feb5198e22162fc8f62001fea92fb3f1e36b6dbeab9165`;
`features_block0.pt` SHA256 `e35523f0687073725b07745ed542fe863189b9258125398c7f465d9364ff0ce0`;
`features_block1.pt` SHA256 `f1e4ef88a9491ac4fea81a08abef0b8c2c727da66d001d081421c3f7be100ac0`.

- Streams (repo's established micro-item machinery; fresh names 2–4 chars, roles 3 lowercase chars; 0–2 jitter sentences; templates links/connected/isthe; length ≤ 128; all letters in-vocab; names/roles corpus-unseen at word level and globally unique across all pools):
  - **train** 480 streams, 28 184 edges (mean len 59.7)
  - **val** 120 streams, 7 334 edges
  - **test** 480 streams, 29 896 edges
- **Compositional holdout H** = 40 ordered pairs, all of the form (uppercase initial `u`, lowercase second char `v`) — name-start bigrams. Rationale: uppercase letters occur only as name initials, so a (u,v)∈H pair can never occur across a word boundary; holding out the TYPE is airtight (lowercase-lowercase bigrams would occur at word boundaries, defeating a type-level holdout).
- H chosen from a 6000-stream pilot (count ≥ 20, ≤3 pairs per first char, ≤4 per second char, per-char alternative coverage ≥5 non-heldout types), lexicographic tie-break.
- **Leakage audit (all pass):** 0 text overlaps, 0 name overlaps (global name registry across all pools), 0 H-type edges in train, 0 in val, all 40 H pairs present in test.
- Test pool = forced quota: 12 streams per held-out pair (round-robin), each stream's first name constructed to contain one H bigram; remaining words random and fresh.
- Held-out test edges: **608** total (per-pair min 12, median 15, max 19).
- Label semantics: dense pair label per valid edge `t∈[1, len−1]`: `(c_{t−1}, c_t)`; pad region and UNK masked; t=0 excluded.
- Frequency context (train): most frequent pair share 5.01% (`s→' '`), most frequent char share 19.21% per slot.

## 3. Arms (all trained identically on the same train edges / val pool)

| arm | input | head | note |
|---|---|---|---|
| `linear_edge` | e_t (std) | 2×linear 128→50 | no position |
| `linear_edge_pos` | [e_t; one-hot(t)] (256) | 2×linear | |
| `mlp_edge_nopos` | e_t (128) | 128→128→128 trunk, two 50-way heads | no position |
| `mlp_edge_pos` | [e_t; one-hot(t)] (256) | same trunk | **PRIMARY** (~62k params) |
| `mlp_pos_only` | one-hot(t) only (edge block zeroed) | same trunk | shortcut meter |
| `control_onehot_pair` | [one-hot(prev); one-hot(cur); one-hot(t)] | same trunk | positive control |
| `control_shuffle` | as `mlp_edge_pos`, TRAIN labels permuted (seed+1); val/test labels true | same trunk | negative control |

Hyperparameters (fixed): Adam lr 1e-3 (default betas), batch 256, loss = CE(prev)+CE(cur), val check every 200 steps, early stop when val CE has not improved for 10 consecutive checks (independent of the positive control), hard cap 6000 steps, torch threads = 1, `python -B`, CPU only.
Init/sampling: `torch.manual_seed(seed)`; batch indices from a dedicated `torch.Generator(seed)`; label permutation seed = seed+1.

**Seeds:** {42, 43, 44}; every arm × seed combination is reported individually (no pooling, no cherry-picking).

**Model selection:** best val **exact-pair accuracy** (both heads argmax-correct). **Test discipline:** the test pool is evaluated exactly once per (arm, seed, block) with that frozen best-val state; a single additional eval-time edge-permutation pass runs for edge-input arms in the same final evaluation. No interactive re-inspection, no re-tuning, no metric added post hoc (additions require a `DEVIATIONS.md` entry before results are examined).

**Baselines (no learning; fit on train label counts only):** `majority_char`, `freq_pair`, `pos_majority_pair`, and the diagnostic `markov_from_truth` (uses the TRUE prev char; an entropy meter, not a decoder baseline). The frozen **matched-filter** diagnostic (codebook-based, uses ground truth alignment) is reported as the ceiling reference — it is never a feature of any learned arm.

## 4. Metrics (as implemented in `adp_eval.metrics`)

- `acc_prev`, `acc_cur`: per-head char accuracy.
- `acc_exact`: both heads correct (PRIMARY decision metric).
- `acc_exact_heldout`: `acc_exact` restricted to test edges whose pair type ∈ H (aggregated over 615 edges).
- `macro_pair_heldout`: mean per-pair-type exact accuracy over the 40 H types.
- `macro_pair`: same over all pair types present in the evaluated set.
- `ce`: mean head cross-entropy.

## 5. Pre-registered gates and decision rules

Let `T(a,s)` = `acc_exact` of arm `a` on the standard test pool, seed `s` (block0); `Hh(a,s)` = `acc_exact_heldout`; `med(a)` = median over seeds {42,43,44}; `spread(a)` = max−min over seeds.

### Validity gates (any failure ⇒ outcome INVALID; report everything, run nothing further)

- **G1 (data integrity):** leakage audit clean (§2); no UNK tokens (asserted in generation); features finite.
- **G2 (positive control):** `control_onehot_pair` best-val exact ≥ 0.99 in ≥2/3 seeds AND test `acc_exact` ≥ 0.95 in ≥2/3 seeds. (Smoke S1 subset gate: ≥0.90 val exact within 300 steps on a 2 000-edge subset — redefined in v1.2, see changelog §8.)
- **G3 (negative control):** `control_shuffle` test `acc_exact` ≤ `T(mlp_pos_only)` + 0.03 in ≥2/3 seeds.
- **G4 (edge reliance):** eval-time edge permutation drops `acc_exact` by ≥0.10 for `mlp_edge_pos` (and `linear_edge_pos`) in ≥2/3 seeds.
- **G5 (label alignment):** matched-filter diagnostic top-1 ≥ 95% on a fresh ≥20-stream test sample (verified 1416/1416 = 100% on 20 streams in prep).
- **G6 (determinism):** smoke S3 pass; one full arm re-run reproduces identical metrics.
- **G7 (data adequacy):** n_heldout ≥ 100 (measured 608).

### Decision rules (block0, primary arm `mlp_edge_pos`)

- **FAILURE** if `med(mlp_edge_pos) ≤ max(0.25, med(mlp_pos_only) + 0.05)`.
- **DEMONSTRATED** if `med(mlp_edge_pos) ≥ 0.90` AND `T(mlp_edge_pos, s) ≥ 0.90` in ≥2/3 seeds AND `med(mlp_edge_pos) ≥ med(mlp_pos_only) + 0.15` AND `spread(mlp_edge_pos) ≤ 0.15`.
- **AMBIGUOUS** otherwise → single pre-registered repeat: `mlp_edge_pos` with HIDDEN=256 (≈4× params), seeds {42,43,44}, identical protocol; rules re-applied to the repeat. If still neither DEMONSTRATED nor FAILURE → **INCONCLUSIVE**.

### Compositional sub-claim (only if not INVALID and not FAILURE; block0, `acc_exact_heldout` median)

| median Hh | compositional status |
|---|---|
| ≥ 0.90 (and ≥0.90 in ≥2/3 seeds) | TRANSFER-VERIFIED |
| ≥ 0.50 | TRANSFER-SUPPORTED |
| ≥ 0.25 | TRANSFER-HYPOTHESIS |
| < 0.25 | NO-TRANSFER |

### Report label mapping (Phase 5)

- Any validity gate failure → **INVALID**.
- FAILURE → probe outcome **FAILURE**; claim status: decodability claim **not supported (empirically refuted at this scale)**.
- DEMONSTRATED + TRANSFER-VERIFIED → **VERIFIED**.
- DEMONSTRATED + TRANSFER-SUPPORTED → **SUPPORTED INFERENCE** (standard decodability verified; compositional transfer supported).
- DEMONSTRATED + TRANSFER-HYPOTHESIS / NO-TRANSFER → standard-split claim **VERIFIED**, compositional sub-claim **HYPOTHESIS** (or no transfer, stated explicitly).
- AMBIGUOUS after the pre-registered repeat → **INCONCLUSIVE**.

## 6. Secondary trace (block1)

Arms `mlp_edge_pos`, `mlp_pos_only`, `control_onehot_pair`, `control_shuffle` + baselines, 3 seeds, same rules applied **descriptively**. Block1 results are secondary evidence; they cannot override block0 decisions. Expected outcome if both traces behave alike: qualitative agreement (both above failure band or both in it).

## 7. Budget and implementation constraints

- CPU only (`torch 2.13.0+cpu`); threads=1 for determinism; `python -B` (no bytecode); no CUDA/XPU.
- Wall-clock budget ≤ 1 CPU-hour for the full stage. A budget addendum may lower MAX_STEPS **before** `full()` starts, for wall-clock reasons only, recorded in `DEVIATIONS.md`.
- No modification of v0.2–v0.9 code, checkpoints, or artifacts; ADP is additive (`experiments/adp/`, `tests/test_adp_*.py`).
- All randomness pre-registered: dataset gen_seed 90210 (pool seeds recorded in splits.json), arm seeds {42,43,44}, permutation seed 777+seed, label-permutation seed seed+1.
- Results are written once to `results/adp_results.json` + `results/run_log.txt`; per-arm checkpoints under `results/` (gitignored `*.pt`).

## 8. Protocol changelog

- **v1.0** — initial pre-registration (written before any training).
- **v1.1** — data-construction fix found by unit tests BEFORE any training: the per-stream distinct-initials constraint consulted a word set with element-membership semantics (`'B' in {'Brr', …}` is False), so names within a stream could share initials; fixed in `adp_data._fresh_word`/`_forced_name`, plus a fresh per-stream constraint set on the length-retry path and a per-stream retry in pool generation. The dataset was regenerated (same gen_seed 90210 and pool seeds; hashes above updated; §2 numbers updated; audit re-run clean; matched-filter re-verified 1416/1416). **Decision rules, gates, thresholds, arms, seeds, and test-once discipline are unchanged.** This edit happened before smoke/full, so no model results existed at edit time.
- **v1.2** — smoke gate S1 redefinition, still before any full-run training. The v1.0 S1 gate ("one-hot positive control ≥0.90 val exact within 300 steps on a 2 000-edge train / 600-edge val subset") measured SUBSET COVERAGE, not machinery health: the 2000-edge train subset contains only ~450-500 distinct pair types while the 600-edge val subset contains ~400 types of which a large fraction never appear in the train subset, capping achievable val exact near 0.79 even with perfectly memorized train pairs (observed S1 subset result 0.7933 was exactly this ceiling; loss finite and decreasing, S3 determinism OK). **Redefinition:** S1 = train `control_onehot_pair` on the FULL train pool (28 184 edges) with the standard optimizer/selection loop at `max_steps = 3000` (no test contact, no early-stop dependence on the full budget); gate unchanged in spirit — S1 passes iff best val exact ≥ 0.90 (machinery drives a trivially learnable task). S3 (determinism) remains on the cheap 2 000/600 subset at 300 steps. G2 (≥0.99 on full-budget runs in the full stage) is unchanged.
