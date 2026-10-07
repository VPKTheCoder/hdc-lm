"""Stage-2 aggregation (analysis helper)."""

import json
import statistics as st

S2 = json.load(open("experiments/results_v06/stage2_v06.json"))


def ms(vals):
    m = sum(vals) / len(vals)
    sd = st.pstdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.3f}+-{sd:.3f}"


print("base_params:", S2.get("base_params"), "module_params: 129")
print("train items:", S2["train_n"], S2["config"])
for ckpt in ("ckpt42", "ckpt43", "ckpt44"):
    print("=" * 90)
    print(ckpt)
    c = S2[ckpt]
    for k in ("train_acc", "train_loss_first", "train_loss_last"):
        print(f"  {k}:", ms([c[w][k] for w in ("w42", "w43", "w44")]),
              [c[w][k] for w in ("w42", "w43", "w44")])
    for ev in ("held",):
        for lv in ("L1", "L3"):
            print(f"  held_{lv}:",
                  ms([c[w]["held"][lv] for w in ("w42", "w43", "w44")]),
                  [c[w]["held"][lv] for w in ("w42", "w43", "w44")])
    for ev in ("L8", "L9"):
        print(f"  {ev}:", ms([c[w][ev] for w in ("w42", "w43", "w44")]),
              [c[w][ev] for w in ("w42", "w43", "w44")])
    print("  distractors (mean over w_seeds):")
    dks = sorted(c["w42"]["distractors"])
    for dk in dks:
        print(f"    {dk}:", ms([c[w]["distractors"][dk]
                                for w in ("w42", "w43", "w44")]))
    for ab in ("abl_no_query", "abl_rand_query"):
        print(f"  {ab}:")
        for m in sorted(c["w42"][ab]):
            print(f"    {m}:", ms([c[w][ab][m]
                                   for w in ("w42", "w43", "w44")]),
                  [c[w][ab][m] for w in ("w42", "w43", "w44")])
    print("  shuffled_query_test held_L3:",
          ms([c[w]["shuffled_query_test"]["held_L3"]
              for w in ("w42", "w43", "w44")]))
