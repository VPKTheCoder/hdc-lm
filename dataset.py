"""Tiny local-text dataset: --data path/to/file.txt -> train/val split of blocks."""

import torch
from torch.utils.data import Dataset
from tokenizer import CharTokenizer


class BlockDataset(Dataset):
    """Contiguous blocks of (context_length+1) ids; input=block[:-1], target=block[1:]."""

    def __init__(self, ids: list[int], context_length: int):
        self.context_length = context_length
        self.blocks: list[list[int]] = []
        stride = context_length + 1
        for s in range(0, max(0, len(ids) - (context_length + 1) + 1), stride):
            chunk = ids[s:s + context_length + 1]
            if len(chunk) == context_length + 1:
                self.blocks.append(chunk)
        if not self.blocks:
            raise ValueError(
                f"not enough tokens ({len(ids)}) for one block of length {context_length + 1}")

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, i: int):
        b = torch.tensor(self.blocks[i], dtype=torch.long)
        return b[:-1], b[1:]


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_datasets(text_path: str, context_length: int, validation_split: float = 0.1,
                   tokenizer: CharTokenizer | None = None):
    text = load_text(text_path)
    if not text.strip():
        raise ValueError(f"dataset file {text_path!r} is empty")
    tok = tokenizer or CharTokenizer.train(text)
    ids = tok.encode(text)
    n_val = max(1, int(len(ids) * validation_split)) if len(ids) > 1 else 0
    train_ids, val_ids = ids[:-n_val] if n_val else ids, ids[-n_val:] if n_val else []
    train_ds = BlockDataset(train_ids, context_length)
    val_ds = BlockDataset(val_ids, context_length) if len(val_ids) >= context_length + 1 else None
    return tok, train_ds, val_ds
