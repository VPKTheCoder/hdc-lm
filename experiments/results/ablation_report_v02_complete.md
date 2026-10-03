# HDC-LM v0.2 — Ablation Matrix Completion Report

All 9 configured variants x 3 seeds = 27 runs. Chance accuracy approx 0.167.
Means are over 3 seeds; SD is the population SD. No significance claims (n=3).

## 1. Protocol (identical for every run)

- Model: D=128, L=2, memory 256, ctx 128, 147,458 total params (exceptions: see 2)
- Budget: 400 steps, batch 16, 819,200 tokens (16x128x400)
- Optimizer: AdamW lr 0.002, wd 0.01, grad-clip 1.0
- Data: one shared `data/synthetic` tree (seed 42), one tokenizer trained once
  on `train.txt`; only init seeds (42/43/44) vary
- Eval: same 640 closed-candidate items (teacher-forced NLL argmin);
  val loss / perplexity; accuracy overall, by task (5), by depth (1-4),
  seen vs unseen
- Runner: `experiments/run_ablation.py` (skip-completed, so prior 12 runs were
  untouched); device CPU for all runs; no mid-suite protocol change

## 2. Parameter counts (exact, from summary.csv)

| variant | total | trainable | delta vs full |
|---|---|---|---|
| full / no_binding / no_permutation / no_recurrence / randomized_positions | 147458 | 147458 | - |
| fixed_decay_{0.5, 0.9, 0.99} | 147458 | 147456 | -2 (per-layer `logit_decay` kept for shape compat, `requires_grad_(False)`) |
| frozen_embeddings | 147458 | 140418 | -7040 (= 55 vocab x 128 D frozen embedding matrix) |

`randomized_positions` adds fixed seed-0 buffers (`blocks.{0,1}.rand_pos`,
present in checkpoint), which are not parameters: count unchanged.

## 3. Per-seed results (new variants)

val = validation loss; acc = overall reasoning accuracy.

fixed_decay_0.5 (trainable 147456):
- s42: val 0.6889, ppl 1.99, acc 0.1563, seen 0.2083 / unseen 0.1250,
  d1-4 0.1534/0.1200/0.2308/0.1429,
  tasks comp 0.2750 gen 0.1000 multi 0.1625 rel 0.1167 seq 0.1375, 63.7 s
- s43: val 0.6851, ppl 1.98, acc 0.1375, seen 0.1833 / unseen 0.1100,
  d1-4 0.1370/0.1200/0.0962/0.2041,
  tasks comp 0.2500 gen 0.0750 multi 0.1437 rel 0.1000 seq 0.1375, 66.9 s
- s44: val 0.6907, ppl 2.00, acc 0.1297, seen 0.1875 / unseen 0.0950,
  d1-4 0.1247/0.2000/0.0962/0.1429,
  tasks comp 0.1500 gen 0.0688 multi 0.1375 rel 0.1583 seq 0.1625, 67.6 s

fixed_decay_0.9 (trainable 147456):
- s42: val 0.8236, ppl 2.28, acc 0.1922, seen 0.2208 / unseen 0.1750,
  d1-4 0.1861/0.3200/0.1346/0.1837,
  tasks comp 0.1833 gen 0.1437 multi 0.2062 rel 0.2250 seq 0.2250, 68.1 s
- s43: val 0.8828, ppl 2.42, acc 0.1297, seen 0.1833 / unseen 0.0975,
  d1-4 0.1104/0.3000/0.0962/0.1837,
  tasks comp 0.1917 gen 0.0938 multi 0.1562 rel 0.0917 seq 0.1125, 76.0 s
- s44: val 0.8795, ppl 2.41, acc 0.1484, seen 0.1958 / unseen 0.1200,
  d1-4 0.1411/0.1800/0.0962/0.2449,
  tasks comp 0.1917 gen 0.1000 multi 0.1437 rel 0.2417 seq 0.0500, 77.6 s

fixed_decay_0.99 (trainable 147456):
- s42: val 2.0512, ppl 7.78, acc 0.1875, seen 0.1583 / unseen 0.2050,
  d1-4 0.1840/0.2400/0.1538/0.2041,
  tasks comp 0.1500 gen 0.1750 multi 0.1688 rel 0.1917 seq 0.3000, 67.3 s
- s43: val 1.9387, ppl 6.95, acc 0.1391, seen 0.1500 / unseen 0.1325,
  d1-4 0.1595/0.0800/0.0192/0.1224,
  tasks comp 0.1500 gen 0.1125 multi 0.1000 rel 0.1833 seq 0.1875, 74.6 s
- s44: val 1.9942, ppl 7.35, acc 0.1641, seen 0.2083 / unseen 0.1375,
  d1-4 0.1534/0.2000/0.1923/0.2041,
  tasks comp 0.1583 gen 0.1313 multi 0.1875 rel 0.2083 seq 0.1250, 68.2 s

frozen_embeddings (trainable 140418):
- s42: val 1.0422, ppl 2.84, acc 0.1766, seen 0.1833 / unseen 0.1725,
  d1-4 0.1800/0.1600/0.1346/0.2041,
  tasks comp 0.2167 gen 0.1500 multi 0.1688 rel 0.1167 seq 0.2750, 84.2 s
- s43: val 1.1439, ppl 3.14, acc 0.2156, seen 0.1708 / unseen 0.2425,
  d1-4 0.2209/0.2000/0.0577/0.3469,
  tasks comp 0.1667 gen 0.2125 multi 0.1688 rel 0.1333 seq 0.5125, 77.0 s
- s44: val 1.0866, ppl 2.96, acc 0.1672, seen 0.1750 / unseen 0.1625,
  d1-4 0.1697/0.2200/0.0962/0.1633,
  tasks comp 0.2417 gen 0.1250 multi 0.1500 rel 0.1250 seq 0.2375, 70.9 s

randomized_positions (trainable 147458):
- s42: val 0.3819, ppl 1.47, acc 0.1437, seen 0.1625 / unseen 0.1325,
  d1-4 0.1309/0.2000/0.1346/0.2245,
  tasks comp 0.1333 gen 0.1000 multi 0.1938 rel 0.1917 seq 0.0750, 49.8 s
- s43: val 0.3779, ppl 1.46, acc 0.1516, seen 0.1875 / unseen 0.1300,
  d1-4 0.1411/0.1800/0.1154/0.2653,
  tasks comp 0.1583 gen 0.1000 multi 0.1750 rel 0.1417 seq 0.2125, 50.5 s
- s44: val 0.3824, ppl 1.47, acc 0.0953, seen 0.1375 / unseen 0.0700,
  d1-4 0.0757/0.1600/0.1731/0.1429,
  tasks comp 0.0833 gen 0.0437 multi 0.1562 rel 0.1167 seq 0.0625, 49.1 s

## 4. Aggregate results (mean +- SD over 3 seeds)

| variant | val loss | ppl | accuracy | seen / unseen | d1 / d2 / d3 / d4 |
|---|---|---|---|---|---|
| full | 0.6175 +- 0.0041 | 1.85 | 0.1552 +- 0.0087 | 0.1806 / 0.1400 | 0.1575/0.1467/0.1154/0.1837 |
| no_binding | 1.1684 +- 0.0153 | 3.22 | 0.1583 +- 0.0152 | 0.2056 / 0.1300 | 0.1568/0.1333/0.1538/0.2041 |
| no_permutation | 0.3457 +- 0.0025 | 1.41 | 0.1349 +- 0.0063 | 0.1722 / 0.1125 | 0.1241/0.1733/0.1474/0.1905 |
| no_recurrence | 1.8323 +- 0.0012 | 6.25 | 0.1865 +- 0.0045 | 0.1750 / 0.1933 | 0.1834/0.2467/0.1603/0.1837 |
| fixed_decay_0.5 | 0.6882 +- 0.0023 | 1.99 | 0.1411 +- 0.0111 | 0.1931 / 0.1100 | 0.1384/0.1467/0.1410/0.1633 |
| fixed_decay_0.9 | 0.8620 +- 0.0272 | 2.37 | 0.1568 +- 0.0262 | 0.2000 / 0.1308 | 0.1459/0.2667/0.1090/0.2041 |
| fixed_decay_0.99 | 1.9947 +- 0.0459 | 7.36 | 0.1635 +- 0.0198 | 0.1722 / 0.1583 | 0.1656/0.1733/0.1218/0.1769 |
| frozen_embeddings | 1.0909 +- 0.0416 | 2.98 | 0.1865 +- 0.0210 | 0.1764 / 0.1925 | 0.1902/0.1933/0.0962/0.2381 |
| randomized_positions | 0.3807 +- 0.0020 | 1.47 | 0.1302 +- 0.0249 | 0.1625 / 0.1108 | 0.1159/0.1800/0.1410/0.2109 |

Fine-grained per-seed task/depth numbers: `metrics.json` + `evaluation.json`
in each `experiments/results/<exp>_seed<seed>/` directory.

## 5. Comparisons (observations, not mechanism claims)

1. Fixed vs learned decay (LM fit): learned full (0.6175) fits better than
   every fixed setting on every seed: 0.5 (0.6882), 0.9 (0.8620),
   0.99 (1.9947). Fit degrades monotonically with larger fixed gamma; 0.99
   lands near/worse than no_recurrence (1.83). The fixed-0.5 gap (+0.07) is
   small but seed-consistent (all 3 fixed-0.5 losses above all 3 full losses).
   Reasoning accuracy is chance-level for all decay settings with overlapping
   spreads: nothing supports a reasoning effect of decay either way.
2. Frozen embeddings: materially worse LM fit than full on all seeds
   (1.0909 vs 0.6175). Accuracy mean (0.1865) is numerically tied-highest
   with no_recurrence but is driven by seed 43 (0.2156; seeds 42/44 are
   0.1766/0.1672, inside the full range) - not a consistent improvement.
   Seed 43 also shows a no_recurrence-like sequence-task spike (0.5125) and
   4-hop spike (0.3469); with n=3 this is an outlier observation, not evidence
   of better reasoning. Seen/unseen inverts (0.1764/0.1925) vs full.
3. Randomized positions (order sensitivity): LM fit improves over full on all
   seeds (0.3807 vs 0.6175), grouping with no_permutation (0.3457) - removing
   or replacing structured roll position codes helps fit this synthetic
   distribution. Sequence-task mean (0.1167) is numerically below full
   (0.2042) but seed 43 scores 0.2125, so no consistent order-sensitivity
   penalty is demonstrated. Overall accuracy stays at chance (0.1302).
4. Seed consistency of apparent wins: none of the above-chance accuracy
   blips (fixed-0.9 s42 0.1922, frozen s43 0.2156, no_recurrence sequence
   ~0.43, full s44 sequence 0.30) repeats across all 3 seeds of its variant.
5. Earlier findings stand: binding and recurrence remain the dominant LM-fit
   factors (removing them: 1.17 / 1.83); all 9 variants sit at chance
   reasoning accuracy with no depth-degradation pattern; the seen>unseen
   memorization signal holds for 7/9 variants (exceptions: frozen and
   no_recurrence, where unseen >= seen - observations needing no new
   interpretation at n=3).

What the results do NOT support: any claim that HDC reasons (all accuracy at
chance); any claim that a variant reasons better (no consistent cross-seed
accuracy gain); interpreting low LM loss (no_permutation, randomized) as
reasoning; interpreting chance-level scores as proof HDC cannot reason.

## 6. Verification performed

- Saved `config.yaml` in each new run dir is byte-identical (dict-equal) to its
  source ablation YAML; built-model gammas read 0.5/0.9/0.99 exactly.
- `frozen_embeddings`: `token_hv.weight.requires_grad == False`; optimizer
  (requires_grad filter) and trainable count (140418) agree.
- Position hook exercised: `randomized_positions` blocks carry the seed-0
  `rand_pos` buffers and they persist in `checkpoint.pt`
  (`blocks.{0,1}.rand_pos`); other variants have no such keys.
- Causality: unchanged code path (causal recurrence `s_t = g*s_{t-1} + p_t`);
  causality tests pass (see 8).
- No overwrites: runner skipped the 12 pre-existing run dirs
  (`skip completed ...`); `summary.csv` grew 12 -> 27 rows, no duplicates.
- Checkpoints loadable via `torch.load` (all four spot-checked variants).

## 7. Limitations and open questions

- n=3 seeds: spreads are descriptive only; frozen-accuracy and
  randomized-sequence observations are single-seed driven.
- All runs are 147K params / 400 steps / CPU on synthetic repetitive text;
  nothing here generalizes to scale, natural text, or other hparams.
- Why structured positions (roll) and long memory (0.99) hurt fit on this
  distribution is an untested hypothesis (e.g. synthetic text may reward
  local statistics); the no_permutation/randomized fit win is unexplained.
- Fixed-0.5 vs learned gap (+0.07) is small; whether it persists at larger
  budgets is untested.
- No Transformer baseline yet (explicitly out of scope for this task).

## 8. Handoff numbers for the Transformer baseline task

- Reference point: full HDC, 147458 params, 819200 tokens, 400 steps,
  val loss 0.6175 +- 0.0041, acc 0.1552 +- 0.0087, chance ~0.167.
- Protocol to mirror: same `data/synthetic` tree + tokenizer, same budget,
  same 640 eval items, seeds 42/43/44, same metric set.
