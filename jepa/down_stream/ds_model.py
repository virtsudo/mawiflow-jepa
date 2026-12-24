from jepa.pre_train.jepa_config import TrainConfig
from jepa.components.classhead import ShallowHead
from jepa.components.encoder import JEPAEncoder
from utils import get_models
import numpy as np
import torch
import os


class JEPAClassifier:
    def __init__(
            self,
            encoder: JEPAEncoder,
            heads: dict[str, ShallowHead]
    ):
        self.encoder = encoder
        self.heads = heads

        for param in self.encoder.parameters():
            param.requires_grad_(False)
        self.encoder.eval()

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> np.ndarray:
        return self.encoder(x, project=False).cpu().numpy()

    def fit(self, Z: np.ndarray, y: np.ndarray) -> None:
        for head in self.heads.values():
            head.fit(Z, y)

    def score(self, Z: np.ndarray) -> dict[str, np.ndarray]:
        return {name: head.score(Z) for name, head in self.heads.items()}

    def predict(self, Z: np.ndarray, threshold: float = 0.5) -> dict[str, np.ndarray]:
        return {name: head.predict(Z, threshold) for name, head in self.heads.items()}

    def save_heads(self, path: str, tag: str):
        os.makedirs(path, exist_ok=True)
        for name, head in self.heads.items():
            head.save(os.path.join(path, f"{tag}_{name}.joblib"))


def build_ds_model(
        input_dim: int,
        cfg: TrainConfig,
        checkpoint: dict,
        device: torch.device,
) -> JEPAClassifier:

    encoder = JEPAEncoder(input_dim, cfg.enc_hidden, cfg.embed_dim)
    encoder.load_state_dict(checkpoint["context"])
    encoder = encoder.to(device)

    heads = {name: ShallowHead(name, cfg.seed) for name in get_models(cfg.seed)}

    return JEPAClassifier(encoder, heads)
