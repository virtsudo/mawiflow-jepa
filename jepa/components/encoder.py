import torch.nn as nn
import torch


class JEPAEncoder(nn.Module):
    def __init__(
            self,
            input_dim: int,
            hidden_dims: tuple[int, ...] = (256, 256),
            embed_dim: int = 64,
    ):
        super().__init__()

        layers = list()
        prev_dim = input_dim

        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            prev_dim = h

        self.backbone = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.Linear(prev_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

        self.repr_dim= prev_dim
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor, project: bool = True) -> torch.Tensor:
        h = self.backbone(x)
        return self.head(h) if project else h
