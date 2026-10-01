"""Minimal character-level tokenizer (zero heavy dependencies).

Vocab layout: [PAD=0, UNK=1, BOS=2, EOS=3, ...chars sorted by frequency...]
Provides encode/decode + save/load (JSON). Swap later for a subword tokenizer.
"""

import json
from collections import Counter
from pathlib import Path

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]


class CharTokenizer:
    def __init__(self, stoi: dict[str, int] | None = None, itos: list[str] | None = None):
        self.stoi: dict[str, int] = dict(stoi) if stoi else {t: i for i, t in enumerate(SPECIAL)}
        self.itos: list[str] = list(itos) if itos else list(SPECIAL)
        if len(self.itos) != len(self.stoi):
            # rebuild itos from stoi ordering
            self.itos = [None] * len(self.stoi)  # type: ignore[list-item]
            for ch, i in self.stoi.items():
                self.itos[i] = ch

    @classmethod
    def train(cls, text: str, max_chars: int | None = None) -> "CharTokenizer":
        counts = Counter(text)
        # most frequent first (deterministic: tie-break by codepoint)
        chars = sorted(counts, key=lambda c: (-counts[c], ord(c)))
        if max_chars is not None:
            chars = chars[:max_chars]
        stoi = {t: i for i, t in enumerate(SPECIAL)}
        itos = list(SPECIAL)
        for ch in chars:
            if ch not in stoi:
                stoi[ch] = len(itos)
                itos.append(ch)
        return cls(stoi, itos)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(ch, UNK) for ch in text]
        if add_bos:
            ids = [BOS] + ids
        if add_eos:
            ids = ids + [EOS]
        return ids

    def decode(self, ids: list[int] | object, skip_special: bool = True) -> str:
        out: list[str] = []
        for i in ids:  # type: ignore[union-attr]
            i = int(i)
            ch = self.itos[i] if 0 <= i < len(self.itos) else "<unk>"
            if skip_special and ch in SPECIAL:
                continue
            out.append(ch)
        return "".join(out)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        itos = json.loads(Path(path).read_text(encoding="utf-8"))["itos"]
        stoi = {ch: i for i, ch in enumerate(itos)}
        return cls(stoi, itos)
