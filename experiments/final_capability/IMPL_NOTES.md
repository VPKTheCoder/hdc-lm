# IMPLEMENTATION NOTES (to be folded into PROTOCOL.md v1.0 before freeze)

Recorded during pre-implementation feasibility work. Nothing here changes
the hypothesis, thresholds, or arms of PROTOCOL_DRAFT.md; these are hard
environment constraints discovered by reading/running the REAL tokenizer
and frozen encoder.

1. **Vocabulary constraints (verified against data/synthetic/tokenizer.json):**
   - Lowercase letters PRESENT in vocab: a b c d e f g h i k l m n o p q r
     t u v w. Lowercase letters ABSENT: **x, y, z, j** (UNK).
   - All uppercase A–Z are in vocab. Roles X/U/V/W/Y/Z/R/S/T → all usable.
   - Name-continuation characters MUST be drawn from the present-lowercase
     set; generator must assert no UNK at generation time (ADP-style
     `all(i != 1)` like assert, allowing the single trailing '<unk>' from
     '?' — see item 3).
2. **`?` is out-of-vocab** and encodes as `<unk>` (id 1) — VERIFIED:
   historical v0.7/v0.8/v0.9 battery prompts all contained this single
   trailing `<unk>` per query sentence (test: "Who does A link to?" →
   18 real tokens + <unk>). Decision: KEEP '?' for benchmark parity with
   the frozen-readout protocol (the oracle parses the literal strings);
   generate an assertion "≤ 1 <unk> per prompt AND only at '?' positions".
   ADP's no-UNK assert applies to fact-only streams and remains unchanged
   for those.
3. **Context budget is tight:** worst-case measured prompt = 127 tokens
   (B7 carrier " is connected to " + 2 facts + k=4 distractors + longest
   query). Constraint adopted: battery families with surface-transfer
   carriers (B7) and k=4 distractor families cap fact counts so that
   prompts stay ≤ 124 tokens (testing headroom); generator asserts ≤ 128
   and records regenerative-skips (target < 2%).
4. **`" Aster."`** = 7 tokens, encodes cleanly (premise-absent control
   candidate preserved).
5. `corpus_feasibility_check.py` (this directory) is the executed proof of
   items 1–4; re-runnable, read-only.

Derived battery-spec adjustments (no threshold change):
- B5 (two-hop + distractors) with k=4: max 2 chain facts + 4 distractors
  + shortest query fits ≤ 124; when the longest (B7) carrier co-occurs
  with k=4, the generator reduces distractor count to 3 for that item and
  records it (parity: " B7 x k=4" cells are n/a in-threshold).
