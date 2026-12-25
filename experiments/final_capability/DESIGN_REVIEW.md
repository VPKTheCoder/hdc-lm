# FINAL CAPABILITY CHALLENGE — DESIGN REVIEW (pre-implementation)

This document contains: (1) the repository/evidence audit, (2) the verified
mathematics of the substrate and the decoder bottleneck, (3) the two
candidate designs and their trade-offs, (4) the selected design and why it
gives the substrate a fair chance, (5) risk analysis (false success / false
failure). Section 9 is reserved for the independent adversarial review
reconciliation.

No learned-model training has occurred at the time of this draft.

---

## 1. Repository and evidence audit

### 1.1 Repo state

- Branch `master` at `0651581` ("Implement v0.8 learned HDC utilization").
  Tracked tree: 521 files. Untracked (pre-existing, preserved): all v0.9
  artifacts (`v09_*.py`, `configs/v09/`, `experiments/results_v09*/`,
  `chat.py`, pilot logs, `tests/test_v09_*`) and all ADP artifacts
  (`experiments/adp/**`, `tests/test_adp_*`). No tracked file was modified.
- Substrate checkpoint verified:
  `experiments/results_v07/v07_E_full_exp_seed42/checkpoint.pt`,
  SHA256 `5c5f40a0250f307f14d194adcb8b794622bcb487c1e75a68b57f51601d1184c6`
  — byte-identical to the hash ADP pre-registered.
- Historical results (v0.2–v0.9, ADP) are preserved read-only; nothing in
  this challenge rewrites them.

### 1.2 Environment reality (verified by execution)

- Python 3.14.6, torch 2.13.0+cpu. `cuda.is_available() = False`;
  `torch.xpu.is_available() = False` — no GPU/XPU building block exists;
  the realistic budget is CPU-only on an Intel Core Ultra 5 125H
  (18 logical processors, 16 GB RAM). Single-thread deterministic runs
  (threads=1) were used by ADP; v0.9 used 4 threads (documented there).

### 1.3 Evidence table (verified vs interpretation vs open)

| ID | Statement | Status | Primary artifact |
|----|-----------|--------|------------------|
| E-obs | v0.7-E flags = {directional_binding, structured_position, structured_memory}, fixed_decay .99, D=128, ctx=128 | verified | `results_v07/v07_E_full_exp_seed42/config.yaml` |
| E-obs | Trace: `s_t = γ s_{t−1} + e_t`, `e_t = R(p'_t) ⊙ F(p'_{t-1})`, `e_0 = R(p'_0)`; exact inversion `e_0=s_0, e_t=s_t−γs_{t−1}` | verified | `v07_model.py`, `directional_binding.py`, `model.py`, `v07_readouts.py` |
| E-obs | Frozen readout = joint-offset alignment of per-position reconstructed keys + Viterbi composition; solves L1–L12+NL | verified | `experiments/results/directional_compositional_v07.md` §9–11 |
| E-obs | Frozen readout is encoder-quality-independent: untrained encoder 0.973 vs trained 0.965 (fresh seed 20261017, 592 items) | **verified this audit** | `final_capability/audit_random_encoder.json` |
| E-obs | Learned LM head (NLL over candidates) = 0.000 everywhere (v0.7 and v0.8 eras) | verified | scorecard.md; v08 report |
| E-obs | v0.8 decoders (256-param multiplicative tap) and v0.9 decoders (P1–P4 tiers 256–8,704 params + R addressed 513) all at chance on structural probes | verified | `results/reasoning_utilization_v08.md`; `results_v09/report_DRAFT_v09.md` |
| E-obs | ADP: matched filter (frozen codebook+differencing) 1416/1416; learned MLP micro 0.66–0.71 / macro ≈0.09 / held-out types 0/608 (6 trainings); controls valid | verified | `experiments/adp/REPORT.md`, `results/decision.json` |
| interp | "Learned heads failed; representation intact" — supported | v07 §10: mechanism "learned-then-readable but not learned-then-used" |
| interp | "Small generic decoders cannot discover the codebook algebra by GD" — supported by v0.9 §24 + ADP; **not fully pinned** (candidate-bias untested; see H2/DR-B) | consistent evidence |
| open | Whether a decoder *given* the factored edges + public key schedule can learn the search-and-compose procedure | untested (this challenge) |
| open | Whether v0.9's K-iteration failure replicates under factored inputs | untested |
| invalid/conf | Early v0.8 intervention numbers pre-fix were structurally uninformative (§20 of v08 report disowns them) | documented, excluded from reasoning |
| conf | v0.6 L5 amputated answers (26/96) historically depressed L5; scorecard "L6 = 0.75" averages an OOC k=8 cell as 0 | documented (v07 report §9): interpret as design effect, not capability |
| plausible | Curricula/staging might matter (v0.9 §25c admits a mixed-hop diet was never staged) | unproven |

### 1.4 Prose-vs-artifact discrepancies found during audit (documented, not silently fixed)

1. The challenge text says the frozen readout scores "≈0.98 even with a
   randomly initialized, untrained encoder". Older artifacts do not state
   this directly (v0.5's `untrained_init` control used a different battery
   and scored lower on *that* battery; v0.7 §8 only reports random-HV
   directionality for diagnostics). **The claim is now verified empirically
   by `final_capability/audit_random_encoder.py` on a fresh-seed battery**
   (0.973 untrained vs 0.965 trained; identical per-symbolic-level).
2. v0.6/v0.7 scorecard's "L6 frozen 0.75" is an averaging artifact across
   the OOC k=8 cell (per report §9/§12: 1.00 at k≤4; k=8 out of context).
   Interpreted carefully; not rewritten in the historical file.
3. L5 three-hop on the fresh audit benchmark scored 0.72 *for both*
   encoders — a candidate-set/task artifact, not an encoder effect
   (identical across models). Any new generator must guarantee candidate
   inclusion (`_cand4`-style) at every depth.

## 2. The mathematics of the bottleneck

### 2.1 Substrate (all verified in source)

Constants: D = 128, γ = 0.99, ctx = 128, alphabet = 50 single-char tokens.

For char c at absolute position t:

    h_c    = token_hv[c] · √D                (frozen codebook vector)
    b_c    = LayerNorm(h_c; w₁, b₁)          (block0 norm1, frozen affine)
    p_t    = roll^t(b_c)                     (position permutation, P¹ᵗ)
    p'_t   = roll^{slot(t mod 3)}(p_t)      (slot transform: 0, +D/6, −D/6)
    e_t    = roll^{+D/4}(p'_t) ⊙ roll^{−D/4}(p'_{t−1})   (ordered edge code)
    e_0    = roll^{+D/4}(p'_0)               (unary)
    s_t    = γ s_{t−1} + e_t                 (causal bundle trace)

The differencing operation is an exact bijection given public γ —
`recover_edges` (v07_readouts) and the ADP features establish it, and it was
re-verified (`adp_features.FrozenSubstrate` asserts the validity conditions).

A hypothesis string "u + carrier + v" with its first edge landing at offset
o has the EXACT frozen match key

    K(u, v, t) = roll^{+D/4}(m_v(t)) ⊙ roll^{−D/4}(m_u(t−1)),
    m_c(t) = roll^{t + slot(t mod 3)}(b_c),

and the frozen readout's score = max over offsets of the mean cosine of the
rec edges with these keys (consecutive alignment), succ/pred direction from
the ordered roles, multi-hop = Viterbi over the link scores.

### 2.2 Why every previous learned decoder failed (mechanism, not luck)

A learned candidate scorer computes logits via parameterized operations on
its declared inputs. The frozen readout's diagnostic primitive is

    score(u, v) ≈ Σ_t cos(e_t, K(u, v, t))        (then search/align/compose)

i.e. per-position inner products between the trace edge and a
*position-dependent product of two unknown-content codebook projections*.

- A linear/MLP head over e_t (any width) CAN learn correlations with fixed
  keys but CANNOT switch the key as a function of (content, t) unless it
  learns the closure of the whole key family — an implicit
  codebook-plus-position-key multiplication. At H=128–256 a 2-layer MLP
  learns position-template + frequent-type lookups (ADP macro 0.09,
  held-out 0).
- v0.8/v0.9's heads operated on the aggregate stream/bundle states, so they
  faced the same problem one level deeper: content factors enter their
  computation only through learned D-dim merges — the network would need to
  first decompose s (or h) into (content, position, slot) factors, then
  operate. Gradient descent at ≤8.7k params (34× sweep) and 513-param
  addressing both failed; gradients healthy (v0.9 §24) → inductive-bias and
  input-factoring failure, not optimization noise.
- Both prior generations were also **codebook-blind**: nothing in their
  declared inputs contained any expression of `b_c` (public alphabet),
  so even perfect re-binding logic has nothing to bind to. The frozen
  readout never suffers because the *codebook is part of its definition*.

Conclusion (the abridged version for the protocol): the missing ingredient
for L3 is not capacity, iterations, or a different objective — it is
**factor legibility**: a decoder must (i) get the per-position edges (the
unit of stored information) rather than a mixture it cannot invert, and
(ii) get the codebook schedule as a given public alphabet, as the frozen
readout does. What remains genuinely learnable — and is the whole point of
the experiment — is the *search-and-compose procedure* (which keys to
check, where, in what order, with what composition) and the mapping from
aligned evidence to answers.

### 2.3 The legitimacy line (what is input construction vs oracle leakage)

- Permitted inputs: recovered edges E_t (+ position/slot indices), the
  mapped alphabet table m_c(t) for the item's span, candidate/token ids.
  Justification: all are deterministic functions of (frozen config,
  position, public alphabet); none depends on the text's *content* other
  than length; none encodes which fact is true or where (the same table
  exists for any stream of the same span).
- Forbidden: any precomputed similarity between an edge and a content key
  (that IS the matched filter), premises/answers metadata, anything that
  requires knowing the answer to compute.
- Held-to-account by controls: wrong-codebook intervention (permutation of
  the character→codebook mapping must collapse the reader to chance),
  one-hot only positive control, no-query control, ADP-style shuffle.

## 3. Candidate designs (two objectives; both reviewed below)

### Design DR-A — "Factor-Aligned Reader" (FAP), primary candidate

A compact (target ≤200k params) cross-attention reader over the factored
trace with multiplicative interactions formed *inside* the module:
per-position edge features and per-position alphabet features are aligned
by learned attention; candidate scores = CE over candidate strings; end-to
-end learned path. Frozen computations used: edge recovery, mapped
alphabet (rolls of public codebook vectors), optional role/filler view
rolls *as features* (not as answer keys). All higher-level structure
(fact spans, alignment, ordering, chaining, gating) is acquired by
training. Justification: fixes F1 and F2 explicitly (necessary
condition for any learned answer), while leaving the *procedure*
unaligned.

- Variant DR-A1 (controls arm `tap_nocd`): same reader but the alphabet is
  replaced by learned embeddings (i.e., restore the invisible-cipher
  condition). Any DR-A success with DR-A1 failure isolates factor
  legibility as the cause, cleanly refuting "any new architecture fixes it
  anyway".

### Design DR-B — "Generic reader over factored edges" (control candidate)

A small transformer/MLP reading ONLY the edge sequence with positional
encodings (no public alphabet), trained with the identical objective.
This is the inductive-bias control that prevents a false negative
("generic compute cannot; only bespoke HDC machinery can") and the
"architecture-only" attribution stab if DR-A works: the pair (DR-B,
DR-A) separates *what was missing* — factor legibility or the
HDC-native multiplicative primitive.

### Design DR-C (rejected) — "Q-conditioned rekey R-decoder" (v0.9-R lineage)

Build keys along AddressedDecoder, keeping bundle-state inputs and trying
learned key composition without factor access. Rejected: fails to address
F1/F2 by construction (its query init comes from a learned embedding of h;
the failure class is precisely known: params unmoved, K-flat). No
mathematical reason to believe a rerun with a bigger rollout succeeds;
retains two documented failure mechanisms simultaneously.

### Selection

DR-A as primary with DR-B as the bias-control arm (and DR-A1, `tap_nocd`,
as mechanism-attribution arm). Trade-offs: DR-A risks "you gave it the
answer" critiques — addressed by the input-integrity battery and by the
exact argument in §2.3 + independent review; DR-B alone would leave the
result *ambiguous between architecture and representation* (ADP already
meters the MLP-over-edges failure mode; DR-B generalizes that meter).

## 4. Why the selected design can succeed on the evidence

The frozen readout shows the information + the algorithm exist (E1/E4). The
learned task is then *strictly smaller and better-structured than every
previous learned attempt*: the cipher is public, the data is factored, the
search is soft-separable (attention pooling over positions is the natural
differentiable relaxation of the readout's exact max-scan), and supervision
is direct (closed-set CE, answerable batteries, per-level balance).
Neither prior failure class (invisible cipher; bundle superposition) can
recur by construction. Remaining risk concentrated in optimization/laziness,
which the control battery is designed to expose rather than hide.

## 5. Risks of false success (and defenses)

| Risk | Defense |
|------|---------|
| Learned scorer is a template/position lookup (ADP-style) | position/varied templates balanced; fresh names per item; per-band and per-template diagnostics; recency-heuristic baselines pre-registered |
| Codebook schedule smuggles the answer | the table is content-free (same for all items of equal length); wrong-codebook collision check; per-arm input audit (grep/unit tests assert no oracle-score feature) |
| Oracle-derived features (matched filter values) as inputs | mechanical test: no module of the learner computes cos against reconstructed pair keys; review of the exact data path |
| Test leakage into design decisions | protocol locks thresholds/arm selection pre-test; test evaluated once; only val drives early stopping/model selection |
| One-hot positive control too powerful, hiding metric breaks | pair-level identity audit of labels/candidates; per-level denominators printed for every battery |
| Correlated items overstating CI | n per level reported, Wilson CIs; ALSO honest note that items correlate via templates |

## 6. Risks of false failure (and defenses)

| Risk | Defense |
|------|---------|
| Decoder starved: attention width too small for 50-char alphabet + 128 ctx | capacity check via a synthetic "can-it-in-principle" probe (train on 20% data at D=64: extraction sanity), plus a documented fallback to d_model=96/128 (pre-registered as a *capacity-tier ladder*, allocated in the protocol before any test) |
| Optimizer failure (v0.8-like dead params) | warm-up, RMS-lr diagnostics during smoke; log parameter drift; stop-condition on plateau documented |
| Too-hard diet from day one | staged extract→bind→compose curriculum pre-registered *within* training (per-level mixing percentages), never changed post-test |
| Bad-metric ceiling (e.g. battery chance miscomputed, out-of-context prompts) | candidate-inclusion unit tests; context-length budget asserts; per-battery chance reported mechanically |
| Seed weirdness | 3 seeds; per-seed reporting; all-gates-must-hold per seed |

## 7. Gate-by-gate status (pre-execution)

| Gate | Status |
|------|--------|
| Repo & evidence audit | PASS (this document §1; audit script executed) |
| Encoding/decoder mathematics verified from source | PASS (§2; derivations checked against code) |
| Positive capability hypothesis stated clearly | PASS (HYPOTHESES.md H1–H5) |
| Distinguishes learning from deterministic recoverability | PASS (oracle = ceiling only; learner never sees its scores; unit-test-proof) |
| Splits verified for leakage and confounds | pending implementation audit (generator not yet built) |
| Baseline/controls interpretations unambiguous | pending per-battery chance table in PROTOCOL (drafted) |
| Metrics, thresholds, stopping rules pre-registered | PROTOCOL_DRAFT.md (frozen before smoke) |
| Smoke-test & compute budget specified | PROTOCOL_DRAFT.md (CPU, ≤60 min smoke; ≤3h primary) |
| Adversarial design review complete | pending DeepSeek-V4.1-Flash review + reconciliation (this file §9) |

## 9. Independent adversarial review (to be appended)

Reviewer: DeepSeek V4.1 Flash (available via the OpenCode workflow) will
review PROTOCOL_DRAFT.md + the extractor skeleton + the source excerpts it
needs (directional_binding.py, v07_readouts.py excerpt, v09 failures,
ADP results). Its criticisms and the reconciliations will be recorded here
verbatim-quoted in absolvent form; unresolved disagreements = the gateway
to NO-GO. Self-review notes will be clearly marked as non-independent.
