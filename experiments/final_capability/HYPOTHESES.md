# FINAL CAPABILITY CHALLENGE — HYPOTHESES (pre-draft, written before any training)

Status: DRAFT for adversarial review. Nothing in `experiments/final_capability/`
has been trained or evaluated on learned models as of this file's creation.
The audit script (`audit_random_encoder.py`) is read-only and its output is
already cited below.

---

## 0. Evidence-state summary (what the new experiment may assume)

Verified from primary artifacts (see `DESIGN_REVIEW.md` for the full audit
table and file-by-file citations):

| # | Finding | Verified how |
|---|---------|--------------|
| E1 | Frozen v0.7 directional readout = 0.97–1.00 on the relational battery, **and ≈0.97 with a completely untrained encoder** | Fresh-seed audit re-run (this repo, `audit_random_encoder.json`): untrained dict = 0.973, trained E42 = 0.965, 592 scored items each; sym control 0.33/0.35 |
| E2 | The v0.8/v0.9 learned decoders (stream-state heads, ≤8.7k extra params, plus a 513-param addressed-iteration redesign) all sat at chance on structural probes | `results_v09/report_DRAFT_v09.md` §12–24; `results/reasoning_utilization_v08.md` |
| E3 | ADP: pair content is present in differenced edges (matched filter 1416/1416) but a trained MLP decodes it as position/pair-type lookup (micro 0.66/0.71, macro ≈0.09, held-out types 0/608 across 6 trainings) | `experiments/adp/REPORT.md` §1–7, `results/decision.json` |
| E4 | v0.7's own frozen readout solves *composition* too (Viterbi over per-position edge keys: 2–6 hops, recombination, direction parity) — but it is hand-designed and parameter-free | `experiments/results/directional_compositional_v07.md` §9–11 |
| E5 | Learned decoders never saw per-position factored inputs or the public codebook — every one consumed only aggregate D-dim states (h, s_t, prefix bundles) or raw edges without alphabet | source audit: `v08_model.py`, `v09_model.py`, `experiments/adp/adp_features.py` |

## 1. The hypothesis chain (levels 1–5 of the mission)

- **L1 Information presence** — VERIFIED (E1+E4+E3-C1). Closed; assumed only.
- **L2 Algorithmic recoverability** — VERIFIED (E1+E4; the frozen readout is the algorithm). Oracle reference only.
- **L3 Learned accessibility** — OPEN. This is the experiment's primary question *and it has never been tested with the two documented failure mechanisms actually fixed* (see §2).
- **L4 Compositional generalization** — OPEN, measured directly (held-out batteries), never conflated with L3.
- **L5 End-to-end utility** — OPEN, measured as "learned reader produces the final answer with no oracle inputs", never claimed beyond the synthetic benchmark.

## 2. The two documented failure mechanisms the design must address

- **F1 — Invisible cipher.** Every failed learned decoder had to *re-derive* the
  frozen codebook (random ±N(0,1)-ish vectors after LayerNorm, further rotated
  per position) internally, from ≤10⁵ params and LM-derived gradients, before
  it could express "which char sits where". v0.9's own conclusion: "the
  operation is too hard to discover by GD at ≤8.7k params without
  algorithmic scaffolding" and v0.8's gradient predisposition: gradients are
  healthy but no multiplicative interaction between a learned query and the
  trace exists anywhere in the trainable path.
- **F2 — Bundle superposition / same-state iteration.** The v0.9 bundle
  decoder re-read one fixed mixture vector, so iteration added no new
  information (K-sweep flat); the addressed redesign fixed the search but not
  F1. ADP additionally showed that with *factored edges but still no
  alphabet*, generic MLPs degenerate to macro-0.09 / held-out-0 memorizers.

## 3. Hypotheses (falsifiable, pre-registered thresholds in PROTOCOL_DRAFT.md)

- **H1 (primary, L3):** With (a) the factored per-position edge trace
  `e_t = s_t − γ·s_{t−1}` (bijective with the frozen traces; public γ) and
  (b) the substrate's public per-position codebook map
  `m_c(t) = roll^{t+slot(t)}(LN1(hv_c·√D))` provided as *inputs*, a compact
  learned alignment reader (~<200k params) trained by ordinary
  cross-entropy on candidate strings acquires a search-and-compose procedure
  and reaches the pre-registered micro/level thresholds on the TEST battery.
  - Falsifier: any pre-registered gate fails (below-threshold, or
    shuffle/no-query/wrong-codebook controls above their bands).
- **H2 (mechanism attribution):** The same reader trained with the *same
  factored inputs but a learned (not public) char-to-vector alphabet*
  (H2-removes-b) collapses toward chance — demonstrating that passing the
  public key schedule (not, e.g., bigger models or the different split) is
  the change that matters, and that prior failures trace to F1.
- **H3 (L4):** If H1 holds, performance transfers to (i) fresh-initial name
  types never seen anywhere in training, (ii) recombination pairs composed
  of seen parts, (iii) inverse-direction queries, (iv) 2-hop compositions —
  all pre-registered batteries; failure on the batteries while H1's
  in-pool threshold holds = partial support, reported honestly (the
  decision rule maps to REVISE rather than CONTINUE).
- **H4 (no-hidden-oracle):** The trained reader's advantage survives
  (i) removal/destruction of the query dependence (`no-query` control),
  (ii) shuffled character→codebook ground mapping (`wrong-codebook`
  input-integrity test), (iii) shuffled candidate labels in training
  (`shuffle` control) — i.e., it cannot be exploiting anything except the
  declared frozen computations.
- **H5 (expression, anti-contamination):** The matched-filter/oracle
  reference never enters any learned arm as a feature; its battery score is
  used only as the ceiling. (Mechanical auditing: no module of the learner
  imports oracle scoring code paths; provable by unit test + grep.)

## 4. What this experiment, even if H1–H3 pass, will NOT establish

- Anything about real (non-synthetic) language or open-vocabulary entities.
- That the v0.7 substrate is the right representation for a useful LM
  (open question: throughput, memory horizon, real corpora).
- Any parity with transformer LMs; no comparative claim is in scope.
- Substrate weights remain frozen at SHA256 5c5f40a0…84c6 for the primary
  arm; nothing here re-trains or redefines the substrate.

## 5. Named risk that could invalidate a "success"

- Reader learns a template-position shortcut that survives controls but is
  positional, not relational. Mitigated by: position-balanced generation,
  per-position-band metrics as DIAGNOSTIC (not decision) and the fact that
  queries/facts are position-varied plus recorded fresh names per item
  (registry audits). The H4 no-query and wrong-codebook tests are the
  strongest defenses; the review must confirm both are causally sound.
