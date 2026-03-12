from __future__ import annotations

import torch

from mini_llm.config import GPT_CONFIG, RUN_CONFIG, TRAIN_CONFIG
from mini_llm.data import TinyTextDataModule
from mini_llm.train import train


def main() -> None:
    data = TinyTextDataModule.from_default_dataset(data_dir=RUN_CONFIG.data_dir)
    artifacts = train(gpt_config=GPT_CONFIG, train_config=TRAIN_CONFIG, data=data)

    model = artifacts.model
    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=TRAIN_CONFIG.device)
    tokens = model.generate(
        context,
        max_new_tokens=RUN_CONFIG.sample_tokens,
        temperature=RUN_CONFIG.temperature,
        top_k=RUN_CONFIG.top_k,
    )[0].tolist()
    print("\n=== sample ===\n")
    print(data.tokenizer.decode(tokens))
