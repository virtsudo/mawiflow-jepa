from dataclasses import dataclass, field
import argparse


def set_seed(seed: int = 3407):
    import random
    import numpy
    import torch
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    year_name: str

    checkpoint_path: str = "./out/checkpoints"
    metrics_path: str = "./out/metrics"
    losses_path: str = "./out/losses"

    batch_size: int = 1024

    k_min_frac: float = 0.18
    k_max_frac: float = 0.34
    stand_in: float = -2.0
    noise_std: float = 0.0
    group_mask_prob: float = 0.25
    corr_threshold: float = 0.9

    enc_hidden: tuple[int, ...] = (512, 256, 256)
    pred_hidden: tuple[int, ...] = (256, 256)
    embed_dim: int = 64
    spread_weight: float = 0.1

    ema_decay: float = 0.996
    ema_decay_end: float | None = None

    num_epochs: int = 200
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    amp: bool = True
    seed: int = 3407

    input_dim: int = 0
    total_steps: int | None = None
    checkpoint_name: str = "jepa_checkpoint.pt"
    target_frac: float | None = None
    warmup_frac: float = 0.02
    checkpoint_every: int = 0
    datasets: dict[str, str] = field(default_factory=dict)

    stage: str = "all"

    def __post_init__(self):
        if self.year_name not in ("2011", "2016", "2021"):
            raise ValueError(f"year must be one of 2011/2016/2021, got {self.year_name}")
        if not 0.0 <= self.k_min_frac <= self.k_max_frac < 1.0:
            raise ValueError(f"need 0 <= k_min_frac <= k_max_frac < 1, got {self.k_min_frac}, {self.k_max_frac}")
        if not 0.0 <= self.group_mask_prob <= 1.0:
            raise ValueError(f"group_mask_prob must be in [0, 1], got {self.group_mask_prob}")
        if not 0.0 <= self.corr_threshold <= 1.0:
            raise ValueError(f"corr_threshold must be in [0, 1], got {self.corr_threshold}")
        if self.noise_std < 0.0:
            raise ValueError(f"noise_std must be non-negative, got {self.noise_std}")
        if self.spread_weight < 0.0:
            raise ValueError(f"spread_weight must be non-negative, got {self.spread_weight}")
        if self.embed_dim < 1:
            raise ValueError(f"embed_dim must be positive, got {self.embed_dim}")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay}")
        if self.ema_decay_end is not None and not self.ema_decay <= self.ema_decay_end <= 1.0:
            raise ValueError(f"ema_decay_end must be in [{self.ema_decay}, 1], got {self.ema_decay_end}")
        if self.num_epochs < 1 or self.batch_size < 1:
            raise ValueError(f"num_epochs and batch_size must be positive, got {self.num_epochs}, {self.batch_size}")
        if self.lr <= 0.0 or self.weight_decay < 0.0:
            raise ValueError(f"lr must be positive and weight_decay non-negative, got {self.lr}, {self.weight_decay}")
        if self.target_frac is not None and not 0.0 < self.target_frac <= 1.0:
            raise ValueError(f"target_frac must be in (0, 1], got {self.target_frac}")
        if not 0.0 <= self.warmup_frac < 1.0:
            raise ValueError(f"warmup_frac must be in [0, 1), got {self.warmup_frac}")
        if self.checkpoint_every < 0:
            raise ValueError(f"checkpoint_every must be non-negative, got {self.checkpoint_every}")
        if self.stage not in ["all", "pre-train", "down-stream"]:
            raise ValueError(f"stage must be one of ('all', 'pre-train', 'down-stream'), got {self.stage!r}")


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()

    p.add_argument("--year_name", type=str, required=True, choices=["2011", "2016", "2021"])
    p.add_argument("--embed_dim", type=int, default=64)
    p.add_argument("--num_epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--spread_weight", type=float, default=0.1)
    p.add_argument("--ema_decay_end", type=float, default=None)
    p.add_argument("--stage", type=str, default="all",
                   choices=["all", "pre-train", "down-stream"])

    return TrainConfig(**vars(p.parse_args()))
