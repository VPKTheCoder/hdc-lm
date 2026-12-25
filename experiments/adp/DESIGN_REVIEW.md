# ADP Design Review — Aligned-Input Decodability Probe (HDC-LM v0.9)

**Status:** design review completed 2026-10-17, before any training.
**Scope:** bounded ADP experiment only (per mission brief + GLM review §10).
**Repository state at review:** commit `0651581` ("Implement v0.8 learned HDC utilization"),
dirty working tree with pre-existing untracked v0.9 artifacts (train_v09.py, v09_*.py,
logs, results_v09/, tests/test_v09_*.py, configs/v09/ — all preserved, none modified).

## 0. What was inspected (Phase 0)

| Item | Finding |
|---|---|
| Git | HEAD `0651581`; v0.2–v0.8 history intact; working tree has 22 untracked v0.9 files (pre-existing, preserved) |
| `HDC-LM_Independent_Audit_v09.md` (DeepSeek audit) | **Not present in workspace** (referenced by the GLM review but absent). Its content is known via the GLM review's summary; noted as a provenance caveat |
| `HDC-LM_Adversarial_Review_v09.md` | Present at workspace root; ADP spec §10 read in full |
| `v07_model.py` | `causal_bundle_trace` (v0.7-E path): `e = edge_sequence(p, use_slots=slotted)`; `acc = γ·acc + e_t`; γ fixed 0.99 (E42 `fixed_decay=0.99`, `adaptive_decay=false`) |
| `v07_readouts.py` | `recover_edges`: `e_0 = T_0`, `e_t = T_t − γ·T_{t−1}` (exact inversion); `score_candidates` consumes frozen per-position `block0.trace` (raw, pre-norm) over the premise span; keys rebuilt per absolute position through LN → position roll → slot → R/F |
| `model.py` | `HDCBlock.forward`: `p = _position_encode(norm1(x))`, raw trace `s`, normalized `s_n = √D·unit(s)`, `h = x + s_n` |
| `v09_model.py` / `v09_data.py` | v0.9 decoder reads the **last block's** recomputed trace (`x_stream[-2]` = block0 output), i.e. **block1's** trace — different from the frozen readout's block0 trace; v09 diet = fresh multi-char names (2–4 chars), mixed carriers, 0–2 jitter sentences, distinct initials, 1-char names excluded |
| Checkpoint | `experiments/results_v07/v07_E_full_exp_seed42/checkpoint.pt` — SHA256 `5C5F40A0250F307F14D194ADCB8B794622BCB487C1E75A68B57F51601D1184C6`, step 400; loads into `build_v09_from_config` with **zero missing/unexpected keys**; γ = 0.9900000095 (both blocks); traces bit-identical on repeat inference (maxdiff 0.0) |
| Tokenizer | `data/synthetic/tokenizer.json` (SHA256 `33EF9DAC...3C`), 55 tokens: 4 specials + 50 single chars (26 uppercase, 22 lowercase, space, period). **Lowercase `j x y z` are out-of-vocab** (encode → `<unk>`) |
| Frozen readout reference | v0.7 summary: frozen-dir accuracy 0.9479–0.9504 across E-seeds (this is the recovered-information ceiling the ADP question is about); trained v0.9 arms ≈ 0 (K-sweep flat, chance probes) |
| Environment | torch 2.13.0+cpu, Python 3.14.6, CUDA/XPU unavailable → **CPU only**; 14 logical cores |

## 1. Critical issues and resolutions

### C1. Checkpoint provenance — VERIFIED, use it
v0.7-E seed-42 checkpoint located in the repo's own results tree, hash recorded,
loads cleanly, γ = 0.99 constant ⇒ edge differencing is exact. Loaded read-only,
`eval()`, `requires_grad=False`, inference under `torch.no_grad()`. Repeated
inference verified bit-identical. **GO.**

### C2. Edge formula scope — verified, with an explicit validity domain
`e_t = s_t − γ·s_{t−1}` for `t ≥ 1`; `e_0 = s_0 = R(p'_0)` is **unary** (no pair) ⇒
position 0 is excluded from all training/eval. Validity requires a *constant* γ and
no adaptive decay — both hold for E42 (verified numerically: differenced edges match
the model's own `edge_sequence` output to ≤ 4.8e-7, float32 rounding). Any stream
shorter than 2 chars contributes no edges.

### C3. Pair ordering and trace-index alignment — verified against the repo's own algebra
The edge at position t is `e_t = R(p'_t) ⊙ F(p'_{t-1})`: **role factor = current
char `c_t`, filler factor = previous char `c_{t−1}`**; target pair = ordered
`(c_{t−1}, c_t)`. Verified directly with the repository's frozen machinery
(`build_geom` + `mapped_span`): a matched filter over all 50×50 ordered pairs
ranks the **true pair first with cos = 1.0000 at 100% of valid edges** on
hand-built streams spanning links/connected/isthe templates. This both validates
label alignment and provides the pre-registered *matched-filter ceiling*
diagnostic (uses the frozen codebook; diagnostic only — never a feature of the
learned arms).

### C4. Trace source alignment
Primary substrate trace = **block0** (the exact tensor the successful frozen
readout consumes: `stages["block0.trace"][0, :p_len, :]`). Secondary diagnostic =
**block1** differenced edges (what the v0.9 decoders actually consumed); one
secondary arm run on block1 connects the probe to the v0.9 failure mode.

### C5. Streams, padding, boundaries — explicit rules
ADP generates **standalone streams** (no BOS/EOS, no cross-stream concatenation).
Right-padding only. Valid edge positions: `1 ≤ t ≤ len(text)−1`. Edges in the
padding region (t ≥ len) and any edge involving `<unk>` are masked out. Because
the recurrence is causal and differencing is prefix-independent, right-padding
cannot contaminate valid positions (asserted by test: padded-batch trace ≡
single-stream trace at valid positions). Stream length cap 128 (context_length).

### C6. Data domain and known data bugs fixed upstream of the probe
v09-style relational streams: fresh names (2–4 chars), fresh 3-letter role words,
carriers " links to " / " is connected to " / " is the ", 0–2 prepended jitter
sentences, distinct initials within each stream, names never substrings of the
v0.2–v0.9 training corpus. **Two documented hygiene deviations from `v09_data.py`**
(both strictly shrink the label space, neither touches the substrate):
(a) no query suffixes — ADP is a dense per-edge probe, not retrieval;
(b) name/role lowercase letters restricted to the 22 in-vocab lowercase chars, so
no `<unk>` edges exist (v09's `fresh_roles` can emit `j/x/y/z` → UNK).

### C7. Splits and the compositional split — feasible, defined
- Pilot pool → bigram inventory → **held-out set H of 40 ordered pairs** drawn
  only from bigrams strictly *inside* fresh names/role words (never carrier or
  template bigrams, so H-filtered training remains generative), each with
  sufficient pilot frequency, and each of whose two chars appears in ≥ 5 *other*
  (non-H) training pairs in both slots (so per-char factors remain trained — the
  combination, not the characters, is held out).
- Train/val pools are **H-filtered** (streams containing any H pair are rejected
  and regenerated); the test pool is unfiltered, fresh, and must contain every
  H pair (asserted). Compositional metrics = test positions whose ordered pair
  is in H; standard metrics = all test positions.
- Audits reported separately: stream-text overlap (must be 0), name-string
  overlap (deduped to 0), pair overlap train∩H (must be 0), example identity.
- Generation seeds are new and disjoint (never 42/7/1234, the repo's used seeds).
All randomness through explicit `random.Random(seed)` per pool (repo convention).

### C8. Shortcut audit — why it matters here and how it is handled
Template sentences make bigrams partially position-predictable; 0–2 jitter
sentences of random length decorrelate absolute position from the template, but
residual position signal is measurable. Handled by: (i) `mlp_pos_only` arm
(same architecture, edge features zeroed — the pure position/frequency meter);
(ii) eval-time **edge permutation control** (shuffle edge vectors across the eval
pool with a fixed seed — breaks edge↔label alignment, preserves position/label
marginals); (iii) per-position-majority-pair baseline from train counts;
(iv) global majority-char / most-frequent-pair baselines; (v) a
Markov-from-true-prev-char diagnostic (uses ground-truth prev char — a *label
entropy* meter, not a decoder baseline; labeled as such).

### C9. Stopping rules — independent of the positive control
Val-CE-based early stopping (patience, max steps), chosen on val only; test is
evaluated exactly once per arm after all selection is frozen. Failure-to-fit is
defined against the **pos-only arm**, not against the (nearly perfect) one-hot
control — per the mission's prohibition of the earlier proposal's stopping rule.

### C10. Budget
Param counts: linear arms ≈ 13k (D→2V) / ≈ 26k (D+128 pos→2V); MLP arms
(in = 128 e + 128 pos one-hot → 160 → 2×51): ≈ 57k — inside the GLM review's
30–65k band. One-hot control input 102+128 → ≈ 53k. Training: ≤ 6000 steps,
batch 256, Adam 1e-3. Trace extraction over ~840 streams of ≤ 128 chars is
seconds-scale on CPU. Total planned ≈ 15–30 CPU-min ≪ 1 CPU-hour. Smoke test
gates: (S1) one-hot control ≥ 0.90 exact-pair within 300 steps on a 2k-edge
subset; (S2) trace/differencing/mask unit tests pass; (S3) determinism (two
identical runs → identical val metrics).

### C11. Blockers — none
All checkpoints, data, and machinery required by the design exist and verified.
No ambiguity requiring user input. `HDC-LM_Independent_Audit_v09.md` is missing
from the workspace (noted; the GLM review's spec is self-sufficient).

**Decision: design passes review → proceed to pre-registered protocol (Phase 2),
smoke test, then full run within the one-CPU-hour budget.**

---

## Appendix (added at implementation time, before any training)

Cross-reference for changes made during implementation, all documented in
PROTOCOL.md §8 changelog and DEVIATIONS.md:
1. Holdout H restricted to name-start bigrams (uppercase, lowercase) so the
   type-level exclusion is airtight (uppercase chars never label a boundary
   edge; mechanical check in 	ests/test_adp_data.py::
   test_heldout_never_at_word_boundary).
2. Test pool = forced quota (12 streams per held-out pair).
3. Distinct-initials bug fixed ('B' in {'Brr'} element-membership issue) and
   missing corpus-word check semantics switch to word-level; dataset rebuilt
   (same gen_seed 90210).
4. Smoke gate S1 redefined (subset coverage confound -> full-pool control).
These edits all occurred while no decoder had been trained; decision rules
unchanged.
