from jepa.down_stream.ds_model import JEPAClassifier
from jepa.down_stream.ds_train import encode_loader
from jepa.test.metrics import compute_all
from torch.utils.data import DataLoader
from utils import log
import numpy as np
import torch


def test(
        model: JEPAClassifier,
        test_loader: DataLoader,
        device: torch.device
) -> tuple[dict[str, np.ndarray], np.ndarray]:

    Z_test, y_test = encode_loader(model, test_loader, device, ">>> [Test]")

    return model.score(Z_test), y_test


def test_all(
        model: JEPAClassifier,
        tests: dict[str, DataLoader],
        train_year: str,
        device: torch.device,
        threshold: float = 0.5
) -> dict[str, dict[str, dict]]:

    results = dict()

    for year, loader in tests.items():
        scores, labels = test(model, loader, device)
        results[f"{train_year}_{year}"] = compute_all(scores, labels, threshold)
        log("INFO", f"Test {train_year} -> {year}: Done")

    return results
