import csv
import json

import torch

from model import HDCLanguageModel
from reason_eval import aggregate, build_prompt, predict, score_candidates
from tokenizer import CharTokenizer


def _toy_setup():
    torch.manual_seed(0)
    tok = CharTokenizer.train("Aster is connected to Brin. Corda follows Dalen. "
                              "The tower is bright. Alcoves link hypothesize zebra.")
    model = HDCLanguageModel(vocab_size=tok.vocab_size, dimension=16,
                             context_length=64, num_layers=1, memory_size=32)
    items = [
        {"id": "a", "task": "relational", "depth": 1,
         "premises": ["Aster is connected to Brin."],
         "query": "Aster is connected to",
         "candidates": [" Brin.", " Corda."], "answer": " Brin.", "seen": True},
        {"id": "b", "task": "multihop", "depth": 2,
         "premises": ["Aster is connected to Brin.", "Brin is connected to Corda."],
         "query": "Aster reaches in two hops",
         "candidates": [" Brin.", " Corda."], "answer": " Corda.", "seen": False},
    ]
    return model, tok, items


def test_scoring_returns_all_candidates():
    model, tok, items = _toy_setup()
    scores = score_candidates(model, tok, build_prompt(items[0]),
                              items[0]["candidates"], torch.device("cpu"))
    assert set(scores) == {" Brin.", " Corda."}
    assert all(isinstance(v, float) for v in scores.values())


def test_scoring_truncation_path():
    model, tok, items = _toy_setup()
    scores = score_candidates(model, tok, build_prompt(items[0]),
                              items[0]["candidates"], torch.device("cpu"),
                              context_length=8)
    assert set(scores) == {" Brin.", " Corda."}


def test_reproducible_evaluation():
    model, tok, items = _toy_setup()
    model.eval()
    p1 = [predict(model, tok, it, torch.device("cpu")) for it in items]
    p2 = [predict(model, tok, it, torch.device("cpu")) for it in items]
    assert p1 == p2
    assert all(p in it["candidates"] for p, it in zip(p1, items))


def test_aggregate_math():
    rows = [
        {"task": "relational", "depth": 1, "seen": True, "correct": True},
        {"task": "relational", "depth": 1, "seen": False, "correct": False},
        {"task": "multihop", "depth": 2, "seen": False, "correct": True},
        {"task": "multihop", "depth": 3, "seen": True, "correct": False},
    ]
    m = aggregate(rows)
    assert m["n"] == 4 and m["accuracy"] == 0.5
    assert m["by_task"] == {"multihop": 0.5, "relational": 0.5}
    assert m["by_depth"] == {"1": 0.5, "2": 1.0, "3": 0.0}
    assert m["seen_accuracy"] == 0.5 and m["unseen_accuracy"] == 0.5
    assert aggregate([])["accuracy"] is None


def test_summary_serialization(tmp_path):
    import sys
    sys.path.insert(0, ".")
    from experiments.run_ablation import SUMMARY_COLS, append_summary
    row = {c: None for c in SUMMARY_COLS}
    row.update({"experiment": "e", "ablation": "full", "seed": 42,
                "parameters": 100, "accuracy": 0.5})
    append_summary(str(tmp_path), row)
    append_summary(str(tmp_path), row)
    with open(tmp_path / "summary.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and len(rows) == 2 and rows[0]["experiment"] == "e"
    assert set(rows[0].keys()) == set(SUMMARY_COLS)


def test_skip_completed_logic(tmp_path):
    import sys
    sys.path.insert(0, ".")
    from experiments.run_ablation import run_config
    cfg_text = open("configs/ablations/full.yaml", encoding="utf-8").read()
    cfg_path = tmp_path / "full.yaml"
    cfg_path.write_text(cfg_text, encoding="utf-8")
    out_dir = tmp_path / "results" / "full_hdc_baseline_seed42"
    out_dir.mkdir(parents=True)
    sentinel = {"experiment": "full_hdc_baseline", "accuracy": 0.99}
    (out_dir / "metrics.json").write_text(json.dumps(sentinel), encoding="utf-8")
    done = run_config(str(cfg_path), str(tmp_path / "results"), [42],
                      True, torch.device("cpu"))
    assert done == [sentinel], "completed experiment must be skipped, not retrained"
