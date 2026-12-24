from jepa.down_stream.ds_model import JEPAClassifier
from torch.utils.data import DataLoader
from utils import log
from tqdm import tqdm
import numpy as np
import torch


def encode_loader(
        model: JEPAClassifier,
        loader: DataLoader,
        device: torch.device,
        desc: str = ">>> [Encoding]",
) -> tuple[np.ndarray, np.ndarray]:

    Z, y = list(), list()

    for xb, yb in tqdm(loader, desc=desc):
        Z.append(model.encode(xb.to(device)))
        y.append(yb.numpy())

    return np.concatenate(Z, axis=0), np.concatenate(y, axis=0)


def train_ds(
        model: JEPAClassifier,
        train_loader: DataLoader,
        device: torch.device,
) -> None:

    Z_train, y_train = encode_loader(model, train_loader, device, ">>> [Training]")
    log("INFO", f"Train Encode: Done {Z_train.shape}")

    model.fit(Z_train, y_train)
    log("INFO", "Head Fit: Done")

    return None
