"""Rerun corrected v0.5 batteries 4 (distance) + 7 (interventions).

Fixes (see v0.5 report §4/§7):
* distance fillers now pass through the same binding as members
* intervention donor swaps restricted to override-applied stages
Updates the six per-seed JSONs in place; all other batteries untouched.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_binding_diagnostics as R
import binding_diagnostics as BX
from utils import select_device


def main() -> None:
    device = select_device("cpu")
    out_dir = "experiments/results_v05"
    for variant in ("fixed_099", "baseline_full"):
        for seed in (42, 43, 44):
            path = os.path.join(out_dir, f"binding_v05_{variant}_seed{seed}.json")
            with open(path, encoding="utf-8") as f:
                res = json.load(f)
            model, tok, _ = BX.load_variant_model(variant, seed, device)
            dim = model.config["dimension"]
            import binding_data as BD
            cb = R._codebook_dict(model, tok, BD.ENTITIES + BD.ROLES)
            step_b0 = BX.step_code_of(model, 0)
            gamma = BX.gamma_of(model, 0)
            print(f"[{variant} seed{seed}] distance...", flush=True)
            res["distance"] = R.run_distance_matrix(
                model, tok, cb, step_b0, gamma, dim, device,
                "pos_stepbound", 24, 2000 + seed)
            res["distance_content"] = R.run_distance_matrix(
                model, tok, cb, step_b0, gamma, dim, device,
                "content", 12, 3000 + seed)
            print(f"[{variant} seed{seed}] interventions...", flush=True)
            res["interventions"] = R.run_intervention_battery(
                model, tok, device, 24, 6000 + seed)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)
    print("rerun complete", flush=True)


if __name__ == "__main__":
    main()
