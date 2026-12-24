from utils import get_models
import numpy as np
import joblib


class ShallowHead:
    def __init__(self, head_type: str, random_state: int, meta: dict | None = None):
        models = get_models(random_state)
        if head_type not in models:
            raise ValueError(f"head_type must be one of {tuple(models)}, got {head_type!r}")
        self.model = models[head_type]
        self.head_type, self.random_state = head_type, random_state
        self.meta = dict(meta or {})

    def fit(self, Z: np.ndarray, y: np.ndarray) -> "ShallowHead":
        if self.head_type == "XGBClassifier":
            n_pos = int((y == 1).sum())
            n_neg = int((y == 0).sum())
            self.model.set_params(scale_pos_weight=n_neg / n_pos if n_pos > 0 else 1.0)

        self.model.fit(Z, y)
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(Z)[:, 1]

    def predict(self, Z: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.score(Z) >= threshold).astype(np.int64)

    def save(self, path: str) -> None:
        joblib.dump({
            "model": self.model,
            "head_type": self.head_type,
            "random_state": self.random_state,
            "meta": self.meta
        }, path)

    @classmethod
    def load(cls, path: str) -> "ShallowHead":
        state = joblib.load(path)
        head = cls(state["head_type"], state["random_state"], state["meta"])
        head.model = state["model"]
        return head
