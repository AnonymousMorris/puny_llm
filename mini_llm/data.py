from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import torch


DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
FALLBACK_TEXT = """From fairest creatures we desire increase,
That thereby beauty's rose might never die,
But as the riper should by time decease,
His tender heir might bear his memory.

So shaken as we are, so wan with care,
Find we a time for frighted peace to pant,
And breathe short-winded accents of new broils
To be commenced in strands afar remote.
"""


def ensure_dataset(data_dir: str | Path = "data") -> Path:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = data_dir / "tinyshakespeare.txt"
    if not dataset_path.exists():
        try:
            urlretrieve(DATA_URL, dataset_path)
        except URLError:
            dataset_path.write_text(FALLBACK_TEXT, encoding="utf-8")
    return dataset_path


@dataclass
class CharTokenizer:
    stoi: dict[str, int]
    itos: dict[int, str]

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        stoi = {ch: idx for idx, ch in enumerate(chars)}
        itos = {idx: ch for ch, idx in stoi.items()}
        return cls(stoi=stoi, itos=itos)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.itos[token_id] for token_id in token_ids)


@dataclass
class TinyTextDataModule:
    train_data: torch.Tensor
    val_data: torch.Tensor
    tokenizer: CharTokenizer

    @classmethod
    def from_default_dataset(
        cls,
        data_dir: str | Path = "data",
        train_split: float = 0.9,
    ) -> "TinyTextDataModule":
        dataset_path = ensure_dataset(data_dir)
        text = dataset_path.read_text(encoding="utf-8")
        tokenizer = CharTokenizer.from_text(text)
        tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        split_idx = int(train_split * len(tokens))
        return cls(
            train_data=tokens[:split_idx],
            val_data=tokens[split_idx:],
            tokenizer=tokenizer,
        )

    def get_batch(
        self,
        split: str,
        batch_size: int,
        block_size: int,
        device: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        source = self.train_data if split == "train" else self.val_data
        if len(source) <= block_size:
            raise ValueError("Dataset split is too small for the configured block size")
        max_offset = len(source) - block_size - 1
        offsets = torch.randint(max_offset, (batch_size,))
        x = torch.stack([source[idx : idx + block_size] for idx in offsets])
        y = torch.stack([source[idx + 1 : idx + block_size + 1] for idx in offsets])
        return x.to(device), y.to(device)
