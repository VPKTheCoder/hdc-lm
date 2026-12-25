# ADP Final Report — Aligned-Input Decodability Probe (HDC-LM v0.9)

**Run date:** 2026-10-17 · **Protocol:** `experiments/adp/PROTOCOL.md` v1.2 (pre-registered before any training; changelog inside) · **Deviations:** `experiments/adp/DEVIATIONS.md` (two pre-metric launch crashes; no protocol change) · **Decision file:** `experiments/adp/results/decision.json` (mechanically evaluated by `experiments/adp/adp_decision.py`) · **Raw results:** `experiments/adp/results/adp_results.json` (+ complete `run_log.txt`)

---

## 1. Headline claim status

| # | Claim | Status | Basis |
|---|-------|--------|-------|
| C1 | The differenced edge vectors `e_t = s_t − γ·s_{t−1}` of the frozen v0.7-E seed-42 substrate **contain** the ordered pair label `(c_{t−1}, c_t)` in codebook-aligned form | **VERIFIED** | Frozen matched-filter diagnostic: **1416/1416 top-1 (100%)** on fresh test streams (and 449/449 + 3/3 streams in earlier checks); exact differencing validity enforced and unit-tested |
| C2 | A small learned decoder (≤ ~1.5×10⁵ params, ≤ 6000 steps) **recovers** ordered pairs from `e_t` at the pre-registered criterion (≥ 0.90 exact in ≥ 2/3 seeds) | **INCONCLUSIVE** (per pre-registered rules after the mandated 4× repeat) | `mlp_edge_pos` test exact **0.6635** (med, 128-hidden) → **0.7101** (med, 256-hidden repeat); both far above the failure line 0.25 and both short of 0.90 (spread ≤ 0.006) |
| C3 | Such a learned decoder **compositionally transfers** to held-out pair types (median `acc_exact_heldout`) | **REFUTED-AS-TESTED (NO-TRANSFER)** | Held-out exact = **0.000** on all 608 held-out edges, in **6 independent trainings** (3 seeds × {128, 256} hidden), on **both** traces; positive control proves the metric is live (0.924–0.972 held-out) |

The mapping C1→VERIFIED / C2→INCONCLUSIVE / C3→NO-TRANSFER is exactly the pre-registered mapping of §5 of the protocol (0.71 lies in the AMBIGUOUS band `max(0.25, pos_only+0.05) < acc < 0.90`; the protocol's single 4×-params repeat was executed; the repeat re-applied the same rules).

**One-sentence reading:** the pair content is demonstrably present and codebook-decodable in the frozen edges, a learned generic head can decode *some* of it (0.71 exact vs 0.14–0.20 shortcut baselines), but what it learns is **pair-type and template-position lookup, not factor recombination**: unseen `(uppercase, lowercase)` name-start pairs are decoded at exactly 0/608 while the frozen codebook still scores cos ≈ 1.0 on those very edges.

---

## 2. What was tested (probe definition)

- **Substrate (frozen, read-only):** `experiments/results_v07/v07_E_full_exp_seed42/checkpoint.pt`, SHA256 `5c5f40a0…84c6`, step 400, γ = 0.9900000095 (fixed_decay 0.99, adaptive_decay off), D = 128, context 128. Features mirror the repo forward pass exactly (`token_hv·√D → block._position_encode ∘ norm1 → causal_bundle_trace`; `e_t = s_t − γ·s_{t−1}` for t ≥ 1).
- **Two traces:** block0 (primary; what the frozen v0.7 readout consumes) and block1 (secondary; what the v0.9 decoders consumed). All 7 arms ran on block0; a 4-arm subset re-ran on block1.
- **Data** (deterministic, `gen_seed` 90210; `splits.json` SHA256 `4e67b1ca…9165`): repo's own micro-item machinery — fresh names (2–4 chars, corpus-unseen, globally unique), 3-char roles, 0–2 jitter sentences, templates `links/connected/isthe`, ≤ 128 chars. Edges: **train 28 184 / val 7 334 / test 29 896** (mean stream len ≈ 60).
- **Compositional holdout H:** 40 ordered name-start bigrams `(uppercase initial, lowercase 2nd char)` — airtight type-level holdout because uppercase letters only ever occur as name initials, so the type can never label a boundary edge (mechanically checked by unit tests). Train/val contain **0** held-out-type edges (audited). Test carries a forced quota: **608 held-out edges**, min/median/max 12/15/19 per pair.
- **Leakage audit (all zero):** text overlaps train/val/test = 0; name overlaps = 0 (global name registry); held-out types in train = [] ; in val = [] ; missing from test = [].

## 3. Arms and pre-registered training procedure (identical for every arm)

Adam lr 1e-3, batch 256, loss CE(prev)+CE(cur), val check every 200 steps, early stop at 10 stale val-CE checks, cap 6000 steps, model selection = best val **exact-pair**, test evaluated **once** per (arm, seed, trace) from the frozen best-val state (+ one eval-time edge-permutation pass for edge arms), threads = 1, `python -B`, CPU only. Seeds {42, 43, 44}, all reported.
Arms: `linear_edge`, `linear_edge_pos`, `mlp_edge_nopos`, `mlp_edge_pos` (primary, 128-hidden ≈ 58.7k params; repeat at 256-hidden), `mlp_pos_only` (shortcut meter), `control_onehot_pair` (positive control), `control_shuffle` (labels permuted in train). No-learning baselines: `majority_char`, `freq_pair`, `pos_majority_pair`; diagnostic `markov_from_truth` (true-prev bigram table; an entropy meter).

## 4. Results (block0 primary trace; exact numbers, per seed s42/s43/s44)

### 4.1 Learned arms (test `acc_exact` / held-out `acc_exact_heldout`)

| arm | test exact (med) | held-out exact | test perm. exact |
|---|---|---|---|
| `linear_edge` | 0.3870 | 0.000 | 0.016 |
| `linear_edge_pos` | 0.4460 | 0.000 | 0.036–0.039 |
| `mlp_edge_nopos` | 0.6557 | 0.000 | 0.019–0.020 |
| **`mlp_edge_pos`** | **0.6635** (0.6635/0.6659/0.6600) | **0.000** (all seeds) | 0.021–0.024 |
| `mlp_edge_pos` H=256 (mandated repeat) | 0.7101 (0.7112/0.7101/0.7097) | 0.000 (all seeds) | 0.019–0.021 |
| `mlp_pos_only` | 0.1397 | 0.000 | — |
| `control_onehot_pair` | 0.9985 | **0.924 / 0.926 / 0.972** | — |
| `control_shuffle` | 0.0124 | 0.000 | 0.009–0.011 |

### 4.2 Baselines and diagnostic (test)

| | exact | per-head prev / cur |
|---|---|---|
| `majority_char` | 0.0000 | 0.191 / 0.191 |
| `freq_pair` | 0.0495 | — |
| `pos_majority_pair` | 0.1996 | 0.259 / 0.234 |
| `markov_from_truth` (diagnostic) | 0.0477 | 0.191 / 0.385 |
| matched-filter codebook (diagnostic ceiling) | ≈ 1.0 | 1416/1416 top-1 |

### 4.3 Secondary trace (block1 — what v0.9 decoders consumed)

`mlp_edge_pos`: 0.6617/0.6655/0.6621, held-out 0.000; `mlp_pos_only`: 0.1452/0.1397/0.1322; `control_onehot_pair`: 0.9985/0.9983/0.9993 (held-out 0.924/0.926/0.972); `control_shuffle`: ≤ 0.017. **Block1 ≈ block0 qualitatively and quantitatively on every arm** — the conclusion does not depend on which trace the arm consumes.

## 5. Pre-registered gates — all PASS

| gate | result |
|---|---|
| G1 data integrity | leakage audits all zero; features finite; no UNK |
| G2 positive control | best val exact 1.0000×3 (smoke S1 ≥ 0.90 passed at 1.0); test exact ≥ 0.9983×3 |
| G3 negative control | shuffle 0.008–0.017 ≤ pos_only + 0.03 (0.17 max) |
| G4 edge reliance | permutation drop: mlp_edge_pos −0.632…−0.642; linear_edge_pos −0.406…−0.410 (≥ 0.10 required) |
| G5 label alignment | matched-filter 1416/1416 top-1 on a 20-stream test sample |
| G6 determinism | smoke S3 identical-histories re-run PASS; all training deterministic (threads=1, explicit generators) |
| G7 data adequacy | n_heldout = 608 ≥ 100 |

`decision.json` records: `verdict_no_repeat: AMBIGUOUS`, `verdict_final: INCONCLUSIVE`, `compositional: NO-TRANSFER (heldout per seed=[0.0, 0.0, 0.0])`.

## 6. Mechanistic reading (exploratory forensics, seed 42 primary checkpoint; NOT part of the decision rules)

- **The 0.66 is type-imbalanced lookup, not uniform decoding.** Per-pair-type macro accuracy over the 1097 non-held-out types is **0.092**, and the **median seen type scores 0.0**. Boundary-heavy types carry it (`' t'` 0.987, `'s '` 0.983, `'. '` 0.979, `' i'` 0.978, `'is'` 0.974, `'to'` 0.972, …); word-internal micro exact 0.536 vs boundary 0.833.
- **Template-deterministic positions are solved by position-keyed memorization** — with the 128-dim one-hot position feature, positions whose pair content is fixed by the template score **exactly 1.000** (t = 5, 9, 25: n = 480 each), unlike content-varying positions (documented position bands: t∈[1,10) 0.712, [10,30) 0.724, [30,61) 0.686, [61,129) 0.488).
- **t = 1 is 0.000 (0/480).** In the test pool every stream *starts* with the forced held-out name, so t = 1 is always a held-out-type pair — the single most "blanket-held-out" position; the decoder never decodes it.
- **On the held-out edges the arm emits scrambled pairs** (top predictions `'Nc'`, `'Hm'`, `'ct'`, … 12–24 of 608 each), while the frozen codebook scores **cos = 1.0, rank 1** on those very edges (sampled; consistent with the 1416/1416 audit). The information is in the edge; the learned head maps it to nothing factorially useful.
- **Held-out marginals are near-flat:** predicted `prev` spread ≈ 6–8% over uppercase letters (ground-truth uppercase prev-chars are held-out-specific), predicted `cur` concentrates weakly on frequent vowels (`'i'` 0.14). Per-head held-out accuracies: prev 0.02–0.06, cur 0.07–0.10 (chance ≈ 0.02) — i.e., not even single-char transfer, let alone joint transfer.
- **Contrast with `markov_from_truth`:** with the TRUE previous char, train bigram statistics predict the next char only 0.385 per-head (exact 0.048) — the decoder's 0.66–0.71 exact is therefore far beyond what train bigram or positional priors contain; it is real edge content — just consumed as pair-type lookup.

## 7. Interpretation (what this means for the review's ADP question)

1. **The substrate's code carries what the frozen readout needs (C1 VERIFIED).** On autonomously generated fresh streams (nothing from the v0.2–v0.9 corpus), the differenced v0.7-E edges align with the true ordered pairs at cos ≈ 1.0 rank-1 under the composed role·filler codebook — the directional binding code generalizes off-corpus.
2. **A small learned head does not get the factor structure for free (C2 inconclusive / C3 refuted).** Given the same edges — with the labels present in codebook-aligned form — an MLP trained to 0.71 exact on seen pairs (4× the pos-shortcut, 14× the frequency prior) still decodes **zero** unseen pair types, at both capacities, on both traces, with metric validity certified by the positive control. The learned solution is memorization partitioned by pair-type and template-position; it does not recombine the per-char factors that the codebook composes.
3. **Consequence for the "why did v0.9 readouts fail?" question.** The probe supports the reading that the information needed is *in the trace edges*, but exploiting it compositionally requires the *structured* readout (codebook keys), which the frozen v0.7 machinery has and generic learned decoders did not discover. This sharpens, but does not decide, the v0.9 architecture question (that judgement belongs to the v0.9 line of work, out of this probe's scope).

## 8. Limitations (stated, per pre-registration)

- H covers 40/572 ≈ 7% of the `(uppercase, lowercase)` name-start subspace; 12–19 occurrences per pair (aggregate held-out n = 608; a 0% observed rate bounds the true rate ≲ 0.5% at 95%).
- Decoder family: 2-layer MLPs (ReLU) at two widths + linear probes; no other head families were in budget.
- Standard-split ambiguity remains: 0.71 exact is a precise *mixture* of trivial template positions, frequent boundary types, and partial seen-type decoding; the pre-registered criterion (uniform ≥ 0.90) was deliberately strict and was not met.
- The matched-filter diagnostic consumes the codebook (frozen ground-truth roles/fillers views); it is a ceiling check, never an arm feature.
- Test streams start with a held-out name by forced-quota construction (documented); 2% of test edges are held-out-type.
- Two launch crashes occurred before any metric existed (import-only fixes; `DEVIATIONS.md`) — determinism makes re-runs identical; test metrics were produced exactly once per (arm, seed, trace) in the completed runs.

## 9. Budget and artifacts

- Wall clock: prep ≈ 60 s + smoke ≈ 40 s + full stage 576.3 s (block0) + 347.1 s (block1) + repeat 108.4 s ≈ **19 min CPU** (well inside the 1 CPU-hour budget), single-threaded.
- **Created files** (all additive; no v0.2–v0.9 file touched):
  - `experiments/adp/`: `adp_data.py`, `adp_features.py`, `adp_train.py`, `adp_eval.py`, `run_adp.py`, `run_repeat.py`, `adp_decision.py`, `DESIGN_REVIEW.md`, `PROTOCOL.md`, `DEVIATIONS.md`, `data/` (`splits.json`, `features_block0.pt`, `features_block1.pt`), `results/` (`run_log.txt`, `smoke.json`, `adp_results.json`, `decision.json`, `ckpt_*.pt`).
  - `tests/test_adp_data.py`, `tests/test_adp_features.py` (16 tests, all passing).
- **Repo integrity:** `git status` shows only pre-existing untracked v0.9 artifacts plus the new ADP files above; no tracked file modified (one pre-tracked `__pycache__/model.cpython-314.pyc` bytecode file that imports touched was restored to HEAD).

## 10. Reproduction

```
python -B -m pytest tests/test_adp_data.py tests/test_adp_features.py -q
python -B experiments/adp/run_adp.py --stage prep     # dataset + features (deterministic)
python -B experiments/adp/run_adp.py --stage smoke    # S1/S3 gates
python -B experiments/adp/run_adp.py --stage full     # all arms × 3 seeds × 2 traces
python -B experiments/adp/run_repeat.py               # mandated 4× repeat
python -B experiments/adp/adp_decision.py             # mechanical §5 evaluation
```
All randomness is recorded (`gen_seed` 90210; arm seeds 42/43/44; permutation seeds 777+seed; label-permutation seed+1); features/results are hashed in §2 of the protocol.
