"""v0.7 evaluation battery (HDC-LM v0.7).

For each variant (A = v0.4 fixed_099 reuse, B-E = trained v07) x seed:
  1. head-NLL candidate scoring on the full extended benchmark
     (v07_data.generate_v07: L1-L9 + L10/L11/L12 + NL) -- primary
     comparability metric, identical method for every variant.
  2. frozen directional readout (dir keys) + sym control on the same
     benchmark -- the representation gate.
  3. LM metrics: val loss, token accuracy, throughput.
  4. generation samples (greedy + temperature, fixed prompts).

Variant A frozen L1-L9 numbers are reused from the committed v0.6
artifacts (identical benchmark items: same generator, same seed);
A head-NLL on the NEW levels is computed fresh here.

Usage: python eval_v07.py [--results experiments/results_v07] [--device cpu]
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import yaml

VARIANTS = {
    "A": ("experiments/results/fixed_decay_099_exp", "base"),
    "B": ("experiments/results_v07/v07_B_dirbind_exp", "v07"),
    "C": ("experiments/results_v07/v07_C_dirbind_slotpos_exp", "v07"),
    "D": ("experiments/results_v07/v07_D_dirbind_resmem_exp", "v07"),
    "E": ("experiments/results_v07/v07_E_full_exp", "v07"),
}


def load_model(variant: str, seed: int, device):
    tag, kind = VARIANTS[variant]
    rdir = f"{tag}_seed{seed}"
    if kind == "base":
        import binding_diagnostics as BX
        return BX.load_variant_model("fixed_099", seed, device)
    from v07_model import build_v07_from_config
    from tokenizer import CharTokenizer
    from utils import load_checkpoint
    cfg = yaml.safe_load(open(os.path.join(rdir, "config.yaml"),
                              encoding="utf-8"))
    ckpt = torch.load(os.path.join(rdir, "checkpoint.pt"),
                       map_location="cpu", weights_only=False)
    tok = CharTokenizer.load(ckpt.get("tokenizer_path") or
                             "data/synthetic/tokenizer.json")
    model = build_v07_from_config(cfg, tok.vocab_size)
    load_checkpoint(os.path.join(rdir, "checkpoint.pt"), model)
    model.to(device).eval()
    return model, tok, cfg


@torch.no_grad()
def head_eval(model, tok, items: list[dict], device, ctx: int) -> list[dict]:
    from reason_eval import build_prompt, score_candidates
    out = []
    for it in items:
        prompt = build_prompt(it)
        try:
            scores = score_candidates(model, tok, prompt, it["candidates"],
                                      device, ctx)
        except Exception:
            scores = {c: float("inf") for c in it["candidates"]}
        pred = min(scores, key=lambda c: (scores[c], c))
        n = len(it["candidates"])
        others = [v for k, v in scores.items() if k != it["answer"]]
        margin = (min(others) - scores.get(it["answer"], float("inf"))
                  if others and it["answer"] in scores else 0.0)
        out.append({"id": it["id"], "level": it["level"],
                    "split": it.get("split"), "answer": it["answer"],
                    "pred": pred, "correct": pred == it["answer"],
                    "margin": margin, "chance": 1.0 / n})
    return out


@torch.no_grad()
def frozen_eval(model, tok, items: list[dict], device) -> dict:
    import v07_readouts as VR
    geom = VR.build_geom(model, tok)
    res = {"dir": [], "sym": []}
    for it in items:
        prompt = " ".join(it["premises"]) + " " + it["query"]
        ids = tok.encode(prompt)
        pre = " ".join(it["premises"])
        p_len = len(tok.encode(pre))
        if p_len < 2 or len(ids) > model.config["context_length"]:
            # out-of-context prompts: record as skipped (trace would clip)
            for mode in res:
                res[mode].append({"id": it["id"], "level": it["level"],
                                  "split": it.get("split"),
                                  "answer": it["answer"], "pred": None,
                                  "correct": False, "margin": 0.0,
                                  "skipped": True})
            continue
        x = torch.tensor([ids], dtype=torch.long, device=device)
        try:
            _, stages = model(x, return_diagnostics=True)
        except Exception:
            for mode in res:
                res[mode].append({"id": it["id"], "level": it["level"],
                                  "split": it.get("split"),
                                  "answer": it["answer"], "pred": None,
                                  "correct": False, "margin": 0.0,
                                  "skipped": True})
            continue
        Tp = stages["block0.trace"][0, :p_len, :].detach().cpu().float()
        try:
            qi = VR.parse_v07(it["query"])
        except ValueError:
            for mode in res:
                res[mode].append({"id": it["id"], "level": it["level"],
                                  "split": it.get("split"),
                                  "answer": it["answer"], "pred": None,
                                  "correct": False, "margin": 0.0,
                                  "skipped": True})
            continue
        wide = it["level"] in ("L5_three_hop", "L11_recombination",
                                   "L12_extrapolation")
        for mode in ("dir", "sym"):
            try:
                scores = VR.score_candidates(Tp, qi, it["candidates"],
                                             geom, mode, wide_pool=wide)
                pred = VR.predict(scores)
                m = VR.margin(scores, it["answer"])
                ok = all(v == v for v in scores.values())
            except Exception:
                pred, m, ok = None, 0.0, False
            res[mode].append({"id": it["id"], "level": it["level"],
                              "split": it.get("split"),
                              "answer": it["answer"], "pred": pred,
                              "correct": bool(ok and pred == it["answer"]),
                              "margin": m if ok else 0.0,
                              "skipped": not ok})
    return res


def aggregate(records: list[dict]) -> dict:
    def acc(rows):
        rows = [r for r in rows if not r.get("skipped")]
        return (sum(r["correct"] for r in rows) / len(rows)) if rows else None
    by_level = {}
    for lv in sorted({r["level"] for r in records}):
        by_level[lv] = acc([r for r in records if r["level"] == lv])
    by_split = {}
    for sp in sorted({r.get("split") for r in records}):
        by_split[str(sp)] = acc([r for r in records
                                 if r.get("split") == sp])
    margins = {}
    for lv in sorted({r["level"] for r in records}):
        ms = [r["margin"] for r in records
              if r["level"] == lv and not r.get("skipped")]
        margins[lv] = (sum(ms) / len(ms)) if ms else None
    return {"n": len(records),
            "n_scored": sum(1 for r in records if not r.get("skipped")),
            "accuracy": acc(records), "by_level": by_level,
            "by_split": by_split, "mean_margin": margins}


@torch.no_grad()
def lm_eval(model, tok, device) -> dict:
    from torch.utils.data import DataLoader
    from dataset import BlockDataset
    from model import HDCLanguageModel
    ctx = model.config["context_length"]
    val_ids = tok.encode(open("data/synthetic/val.txt",
                              encoding="utf-8").read())
    ds = BlockDataset(val_ids, ctx)
    loader = DataLoader(ds, batch_size=16)
    tot, tok_ok, tok_n = 0.0, 0, 0
    model.eval()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        tot += HDCLanguageModel.causal_loss(logits, y).item()
        pred = logits.argmax(-1)
        tok_ok += int((pred == y).sum().item())
        tok_n += y.numel()
    loss = tot / max(1, len(loader))
    import math
    return {"val_loss": loss, "perplexity": math.exp(min(loss, 20)),
            "token_accuracy": tok_ok / max(1, tok_n)}


@torch.no_grad()
def generate(model, tok, prompts: list[str], device,
             max_new: int = 120) -> dict:
    model.eval()
    out = {}
    for pi, p in enumerate(prompts):
        for mode in ("greedy", "temp07"):
            ids = tok.encode(p)
            ctx = model.config["context_length"]
            gen = list(ids)
            for _ in range(max_new):
                x = torch.tensor([gen[-ctx:]], dtype=torch.long,
                                 device=device)
                logits = model(x)[0, -1, :]
                if mode == "greedy":
                    nxt = int(logits.argmax().item())
                else:
                    probs = torch.softmax(logits / 0.7, dim=-1)
                    nxt = int(torch.multinomial(probs, 1).item())
                gen.append(nxt)
                if nxt == 3:  # EOS
                    break
            out[f"p{pi}_{mode}"] = {"prompt": p,
                                    "text": tok.decode(gen)}
    return out


@torch.no_grad()
def throughput(model, device) -> float:
    model.eval()
    ctx = model.config["context_length"]
    x = torch.randint(0, model.config["vocab_size"], (16, ctx)).to(device)
    for _ in range(5):
        _ = model(x)
    t0 = time.time()
    n = 20
    for _ in range(n):
        _ = model(x)
    dt = time.time() - t0
    return (n * x.numel()) / max(dt, 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results_v07")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--variants", default="A,B,C,D,E")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()
    from utils import select_device
    device = select_device(args.device)
    import v07_data as VD
    bench = VD.generate_v07(seed=7)
    print(f"benchmark items: {len(bench)}", flush=True)
    prompts = ["Brin is connected to", "A links to",
               open("data/synthetic/val.txt",
                    encoding="utf-8").read()[:80]]
    for variant in [v.strip() for v in args.variants.split(",")]:
        for seed in [int(s) for s in args.seeds.split(",")]:
            tag = f"{variant}_seed{seed}"
            out_path = os.path.join(args.results, f"eval_v07_{tag}.json")
            if os.path.exists(out_path):
                print(f"skip completed {out_path}", flush=True)
                continue
            t0 = time.time()
            print(f"=== eval {tag} ===", flush=True)
            model, tok, _ = load_model(variant, seed, device)
            ctx = model.config["context_length"]
            head = head_eval(model, tok, bench, device, ctx)
            fz = frozen_eval(model, tok, bench, device)
            lm = lm_eval(model, tok, device)
            gen = generate(model, tok, prompts, device)
            tps = throughput(model, device)
            res = {"variant": variant, "seed": seed,
                   "head": {"records": head, "agg": aggregate(head)},
                   "frozen_dir": {"records": fz["dir"],
                                  "agg": aggregate(fz["dir"])},
                   "frozen_sym": {"records": fz["sym"],
                                  "agg": aggregate(fz["sym"])},
                   "lm": lm, "tokens_per_second": round(tps, 0),
                   "generation": gen,
                   "wall_seconds": round(time.time() - t0, 1)}
            # strip per-item records for the summary print only
            ha = res["head"]["agg"]
            print(f"  head acc={ha['accuracy']:.3f} "
                  f"frozen_dir={res['frozen_dir']['agg']['accuracy']:.3f} "
                  f"frozen_sym={res['frozen_sym']['agg']['accuracy']:.3f} "
                  f"val={lm['val_loss']:.3f} tokacc={lm['token_accuracy']:.3f} "
                  f"tps={tps:.0f} wall={res['wall_seconds']}s", flush=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(res, f)
    print("eval complete", flush=True)


if __name__ == "__main__":
    main()
