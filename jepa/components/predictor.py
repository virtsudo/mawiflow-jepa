import torch.nn as nn
import torch


class JEPAPredictor(nn.Module):
    def __init__(
            self,
            input_dim: int,
            hidden_dims: tuple[int, ...] = (256,),
            embed_dim: int = 128,
    ):
        super().__init__()

        layers = list()
        prev_dim = input_dim

        for h in hidden_dims:
            layers.append(nn.LayerNorm(prev_dim))
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.GELU())
            prev_dim = h

        layers.append(nn.LayerNorm(prev_dim))
        layers.append(nn.Linear(prev_dim, embed_dim))
        layers.append(nn.LayerNorm(embed_dim))

        self.net = nn.Sequential(*layers)
        self.__init_weights()

    def __init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if module.bias is not None:
                    module.bias.data.zero_()

    def forward(self, z_context: torch.Tensor) -> torch.Tensor:
        return self.net(z_context)
