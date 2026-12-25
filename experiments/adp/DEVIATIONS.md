# ADP Deviations Log

(Absence of entries means the pre-registered PROTOCOL.md was followed exactly.

## 2026-10-17 — full-stage launch crash (before any metric existed)

`run_adp.py --stage full` raised `NameError: metrics` inside the FIRST
`evaluate_arm` call (missing import; `run_adp.py` line ~139). The run log
(`results/run_log.txt`) shows the crash occurred during the very first
(arm=`linear_edge`, seed=42) test evaluation: **no test metric was computed,
logged, saved, or inspected** before the crash, and no per-arm checkpoint was
written. The fix was adding `from adp_eval import metrics` to `run_adp.py`
(no protocol, training, or evaluation logic changed). The full stage was then
relaunched; determinism guarantees the (re-)training is identical. Test-pool
metrics are still produced exactly once per (arm, seed, block) — by the
completed relaunch.

Protocol file version at relaunch: v1.2. Data hashes unchanged from §2.

## 2026-10-17 — second full-stage crash (still before any metric existed)

Relaunch #1 crashed with `NameError: ARM_SPECS` in `full()` (line ~211,
permutation-control branch) — again an unqualified import, this time for the
eval-time edge-permutation branch. At crash time the first
(linear_edge, seed 42) standard test evaluation had completed in memory but
was **not logged, saved, or inspected**, and the permutation evaluation never
ran; no results were persisted. Fix: module-level `from adp_train import
ARM_SPECS` (import-only change; no training or evaluation logic changed).
A val-pool-only dry pass of the remaining code paths (evaluate_arm, baselines
+ `_logit_onehot`, one-hot-pair path, permutation path) ran clean BEFORE the
next relaunch; the test pool was not touched. Relaunch #2 follows.
