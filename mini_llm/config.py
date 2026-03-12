from dataclasses import dataclass, field


@dataclass(slots=True)
class GPTConfig:
    vocab_size: int = 0
    block_size: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    bias: bool = True


@dataclass(slots=True)
class WandbConfig:
    enabled: bool = True
    project: str = "mini-llm"
    entity: str | None = None
    run_name: str | None = None
    mode: str = "online"
    log_interval: int = 10


@dataclass(slots=True)
class TrainConfig:
    batch_size: int = 64
    max_steps: int = 20000
    eval_interval: int = 200
    eval_batches: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"
    wandb: WandbConfig = field(default_factory=WandbConfig)


@dataclass(slots=True)
class RunConfig:
    data_dir: str = "data"
    sample_tokens: int = 300
    temperature: float = 0.8
    top_k: int = 40


GPT_CONFIG = GPTConfig()
TRAIN_CONFIG = TrainConfig()
RUN_CONFIG = RunConfig()
