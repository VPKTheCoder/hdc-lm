"""Same-carrier adversarial distractor probe (v0.7 supplement, §22).

L6 (inherited from v0.6) uses a DIFFERENT carrier for distractors
("E is the R." vs "links to"), so they barely interfere. This probe
uses the SAME carrier with entity overlap -- including reversed links
("B links to A.") -- which is the configuration that must break a
direction-blind representation.

48 items x k in {0,2,4,8}, seen pool, seed 9000. Reports frozen_dir +
head accuracy vs k for one seed per variant (B/C/D/E + A control).

Usage: python probe_v07_distractors.py [--device cpu]
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import reason_data as RD
import v07_data as VD


def gen_items(seed: int, n: int, k: int) -> list[dict]:
    rng = random.Random(seed + k)
    ents = RD.SEEN_ENTITIES
    items = []
    for i in range(n):
        a, b, c = rng.sample(ents, 3)
        premises = [f"{a} links to {b}.", f"{b} links to {c}."]
        pool = [x for x in ents if x not in (a, b, c)]
        d = rng.sample(pool, 5)
        d = d + [d[0]]
        # DISCONNECTED same-carrier distractors only: no distractor
        # touches {a,b,c}, so the 2-hop answer stays unique and any
        # accuracy drop is superposition interference, not ambiguity.
        adv = [f"{d[0]} links to {d[1]}.", f"{d[2]} links to {d[3]}.",
               f"{d[4]} links to {d[5]}.", f"{d[1]} links to {d[2]}.",
               f"{d[3]} links to {d[4]}.", f"{d[5]} links to {d[0]}.",
               f"{d[0]} links to {d[2]}.", f"{d[3]} links to {d[5]}."]
        premises += adv[:k]
        if k:
            rng.shuffle(premises[2:])
        items.append({
            "id": f"ADV-k{k}-{i}", "level": "L6_adv", "premises": premises,
            "query": f"{a} reaches in two hops",
            "candidates": VD._cand4(c, [a, b]),
            "answer": f" {c}.", "split": "seen",
            "metadata": {"chain": [a, b, c], "k": k},
            "task": "adv", "depth": 2, "seen": True,
        })
    return items


def run_variant(variant: str, seed: int, items: list[dict],
                device) -> dict:
    import eval_v07 as EV
    import v07_readouts as VR
    model, tok, _ = EV.load_model(variant, seed, device)
    geom = VR.build_geom(model, tok)
    out = {}
    with torch.no_grad():
        for it in items:
            prompt = " ".join(it["premises"]) + " " + it["query"]
            ids = tok.encode(prompt)
            p_len = len(tok.encode(" ".join(it["premises"])))
            x = torch.tensor([ids], dtype=torch.long, device=device)
            try:
                _, stages = model(x, return_diagnostics=True)
            except Exception:
                out[it["id"]] = (False, False)
                continue
            Tp = stages["block0.trace"][0, :p_len, :].detach().cpu().float()
            try:
                sc = VR.score_candidates(Tp, VR.parse_v07(it["query"]),
                                         it["candidates"], geom, "dir")
                pred = VR.predict(sc)
            except Exception:
                pred = None
            from reason_eval import score_candidates
            try:
                hs = score_candidates(model, tok, prompt, it["candidates"],
                                      device, model.config["context_length"])
                hpred = min(hs, key=lambda c: (hs[c], c))
            except Exception:
                hpred = None
            out[it["id"]] = (pred == it["answer"], hpred == it["answer"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    from utils import select_device
    device = select_device(args.device)
    res = {}
    for k in (0, 2, 4, 8):
        items = gen_items(9000, 48, k)
        for v in ("A", "B", "C", "D", "E"):
            got = run_variant(v, 42, items, device)
            fz = sum(1 for f, _h in got.values() if f) / len(got)
            hd = sum(1 for _f, h in got.values() if h) / len(got)
            res.setdefault(v, {})[k] = {"frozen": round(fz, 4),
                                        "head": round(hd, 4)}
            print(f"k={k} {v}: frozen={fz:.3f} head={hd:.3f}", flush=True)
    with open("experiments/results_v07/distractor_adv_v07.json", "w",
              encoding="utf-8") as fo:
        json.dump(res, fo, indent=1)


if __name__ == "__main__":
    main()
