from jepa.components.predictor import JEPAPredictor
from jepa.pre_train.jepa_config import TrainConfig
from jepa.components.encoder import JEPAEncoder
from jepa.components.updater import EMAUpdater
import torch.nn.functional as f
from torch import nn
import torch


class JEPAModel(nn.Module):
    def __init__(self, input_dim: int, cfg: TrainConfig):
        super().__init__()

        self.context = JEPAEncoder(
            input_dim=input_dim,
            hidden_dims=cfg.enc_hidden,
            embed_dim=cfg.embed_dim
        )

        self.target = JEPAEncoder(
            input_dim=input_dim,
            hidden_dims=cfg.enc_hidden,
            embed_dim=cfg.embed_dim
        )

        self.predictor = JEPAPredictor(
            input_dim=cfg.embed_dim+input_dim,
            hidden_dims=cfg.pred_hidden,
            embed_dim=cfg.embed_dim
        )

        self.ema = EMAUpdater(
            decay=cfg.ema_decay,
            decay_end=cfg.ema_decay_end,
            total_steps=cfg.total_steps
        )

        self.spread_weight = float(cfg.spread_weight)

        self.target.load_state_dict(self.context.state_dict())

        for par in self.target.parameters():
            par.requires_grad = False

    @staticmethod
    def __ncs_loss(z_pred: torch.Tensor, z_tar: torch.Tensor) -> torch.Tensor:
        z_pred = f.normalize(z_pred, dim=-1)
        z_tar = f.normalize(z_tar, dim=-1)
        return torch.as_tensor(1.0) - (z_pred * z_tar).sum(dim=-1).mean()

    @staticmethod
    def __spread_loss(z: torch.Tensor) -> torch.Tensor:
        return f.normalize(z, dim=-1).mean(dim=0).pow(2).sum()

    def represent(self, x: torch.Tensor) -> torch.Tensor:
        return self.context(x, project=False)

    def forward(
            self,
            xc: torch.Tensor,               # context view
            mc: torch.Tensor,               # 1 = visible to the context
            xt: torch.Tensor,               # target view
            mt: torch.Tensor | None = None  # 1 = covered by target
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

        zc = self.context(xc)
        zp = self.predictor(torch.concat([zc, mc if mt is None else mt], dim=-1))
        zt = self.target(xt).detach()

        predict = self.__ncs_loss(zp, zt)
        spread = self.__spread_loss(zc)
        return predict + self.spread_weight * spread, {
            "predict": predict.detach(),
            "spread": spread.detach(),
            "zc": zc.detach(),
            "zp": zp.detach(),
            "zt": zt.detach()
        }
