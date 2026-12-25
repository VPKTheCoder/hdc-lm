"""Minimal interactive chat for HDC-LM (inference only; no training, no weight changes).

Loads an existing checkpoint + its CharTokenizer and runs autoregressive
greedy/sampling generation (logit t predicts token t+1, causal by construction).

Usage (interactive):
    python chat.py --checkpoint experiments/checkpoints/step_300.pt

Single-shot (non-interactive, useful for smoke tests):
    python chat.py --checkpoint experiments/checkpoints/step_300.pt --prompt "The hyperdimensional computer" --max-new-tokens 60 --temperature 0
"""

import argparse
import os
from pathlib import Path

import torch

from model import build_model_from_config
from tokenizer import CharTokenizer, BOS, EOS
from utils import select_device, load_checkpoint


def resolve_tokenizer_path(ckpt: dict, checkpoint_arg: str) -> str:
    candidates: list[str] = []
    tp = ckpt.get("tokenizer_path")
    if tp:
        candidates.append(tp)
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_arg))
    candidates.append(os.path.join(ckpt_dir, "tokenizer.json"))
    candidates.append(os.path.join("experiments", "checkpoints", "tokenizer.json"))
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError(
        f"tokenizer.json not found; tried: {candidates}. "
        "Pass --tokenizer path/to/tokenizer.json explicitly."
    )


@torch.no_grad()
def generate(model, tok: CharTokenizer, prompt: str, context_length: int,
             max_new_tokens: int, temperature: float, device) -> str:
    model.eval()
    ids = tok.encode(prompt)
    if not ids:
        ids = [BOS]  # seed empty prompts so the model has something to condition on
    ids = list(ids)
    for _ in range(max_new_tokens):
        window = ids[-context_length:]
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(x)[0, -1]
        if temperature is None or temperature <= 0:
            nxt = int(torch.argmax(logits).item())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1).item())
        ids.append(nxt)
        if nxt == EOS:
            break
    # Only decode the continuation (skip the prompt ids + any special tokens).
    return tok.decode(ids[len(tok.encode(prompt)):] if prompt else ids)


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive HDC-LM chat (inference only).")
    ap.add_argument("--checkpoint", default=os.path.join("experiments", "checkpoints", "step_300.pt"))
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="<=0 = greedy argmax; >0 = sample with this temperature")
    ap.add_argument("--prompt", default=None,
                    help="if given, generate once for this prompt and exit (no REPL)")
    args = ap.parse_args()

    device = select_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    mcfg = cfg["model"]
    context_length = int(mcfg.get("context_length", 128))

    tok_path = args.tokenizer or resolve_tokenizer_path(ckpt, args.checkpoint)
    tok = CharTokenizer.load(tok_path)
    model = build_model_from_config(cfg, tok.vocab_size)  # preserves arch + ablations
    load_checkpoint(args.checkpoint, model)  # weights only; no optimizer, no training
    model.to(device).eval()

    print(f"loaded {args.checkpoint} (step {ckpt.get('step')}) | "
          f"tokenizer {tok_path} (vocab={tok.vocab_size}) | "
          f"ctx={context_length} dim={mcfg.get('dimension')} "
          f"layers={mcfg.get('num_layers')} mem={mcfg.get('memory_size')} | device={device}")

    if args.prompt is not None:
        out = generate(model, tok, args.prompt, context_length,
                       args.max_new_tokens, args.temperature, device)
        print(out)
        return

    print("Type text and press Enter. Empty line or /quit exits.")
    while True:
        try:
            prompt = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip() in ("", "/quit", "/exit", ":q"):
            break
        out = generate(model, tok, prompt, context_length,
                       args.max_new_tokens, args.temperature, device)
        print(out)


if __name__ == "__main__":
    main()
