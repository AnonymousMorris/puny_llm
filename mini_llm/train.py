from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch

from mini_llm.config import GPTConfig, TrainConfig
from mini_llm.data import TinyTextDataModule
from mini_llm.model import GPTLanguageModel

try:
    import wandb
except ImportError:
    wandb = None


@dataclass
class TrainingArtifacts:
    model: GPTLanguageModel
    data: TinyTextDataModule


def pick_device(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_wandb(train_config: TrainConfig, gpt_config: GPTConfig) -> Any | None:
    if not train_config.wandb.enabled:
        return None
    if wandb is None:
        raise RuntimeError(
            "Weights & Biases logging is enabled in TrainConfig, but the `wandb` package is not installed."
        )
    return wandb.init(
        project=train_config.wandb.project,
        entity=train_config.wandb.entity,
        name=train_config.wandb.run_name,
        mode=train_config.wandb.mode,
        config={
            "gpt": asdict(gpt_config),
            "train": asdict(train_config),
        },
    )


@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    data: TinyTextDataModule,
    train_config: TrainConfig,
    gpt_config: GPTConfig,
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    for split in ("train", "val"):
        losses = torch.zeros(train_config.eval_batches)
        for k in range(train_config.eval_batches):
            xb, yb = data.get_batch(
                split=split,
                batch_size=train_config.batch_size,
                block_size=gpt_config.block_size,
                device=train_config.device,
            )
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def build_optimizer(
    model: GPTLanguageModel,
    train_config: TrainConfig,
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )


def train(
    gpt_config: GPTConfig,
    train_config: TrainConfig,
    data: TinyTextDataModule | None = None,
) -> TrainingArtifacts:
    train_config.device = pick_device(train_config.device)
    set_seed(train_config.seed)
    data = data or TinyTextDataModule.from_default_dataset()
    if gpt_config.vocab_size == 0:
        gpt_config.vocab_size = data.tokenizer.vocab_size

    model = GPTLanguageModel(gpt_config).to(train_config.device)
    optimizer = build_optimizer(model, train_config)
    wandb_run = init_wandb(train_config, gpt_config)
    train_start_time = time.perf_counter()

    try:
        for step in range(train_config.max_steps):
            if step % train_config.eval_interval == 0 or step == train_config.max_steps - 1:
                losses = estimate_loss(model, data, train_config, gpt_config)
                print(
                    f"step {step:4d} | train loss {losses['train']:.4f} | "
                    f"val loss {losses['val']:.4f}"
                )
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "eval/train_loss": losses["train"],
                            "eval/val_loss": losses["val"],
                        },
                        step=step,
                    )

            xb, yb = data.get_batch(
                split="train",
                batch_size=train_config.batch_size,
                block_size=gpt_config.block_size,
                device=train_config.device,
            )
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)
            optimizer.step()

            if wandb_run is not None and (
                step % train_config.wandb.log_interval == 0 or step == train_config.max_steps - 1
            ):
                wandb_run.log(
                    {
                        "train/loss": loss.item(),
                        "train/grad_norm": float(grad_norm),
                        "train/lr": optimizer.param_groups[0]["lr"],
                    },
                    step=step,
                )
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    print(f"training completed in {time.perf_counter() - train_start_time:.2f}s")

    return TrainingArtifacts(model=model, data=data)
