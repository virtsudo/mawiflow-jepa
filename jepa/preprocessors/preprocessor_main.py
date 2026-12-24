from jepa.preprocessors.preprocessor_base import BasePreprocessor
import polars as pl

GROUPS = {
    "A": {
        "features": [
            "Fwd Seg Size Min",
        ],
        "scaler": "RobustScaler",
        "params": {"quantile_range": (1, 99)},
        "clip": 5.0,
    },
    "B": {
        "features": [
            "Flow Duration",
            "Total Fwd Packet",
            "Flow Packets/s",
            "Flow IAT Mean",
            "Flow IAT Std",
            "Flow IAT Max",
            "Flow IAT Min",
            "Fwd IAT Total",
            "Fwd IAT Mean",
            "Fwd IAT Std",
            "Fwd IAT Max",
            "Fwd IAT Min",
            "Fwd Header Length",
            "Fwd Packets/s",
            "SYN Flag Count",
            "Subflow Fwd Packets",
            "FWD Init Win Bytes",
        ],
        "scaler": "RobustScaler",
        "params": {"quantile_range": (1, 99)},
        "clip": 5.0,
    },
    "C": {
        "features": [
            "Total Bwd packets",
            "Total Length of Fwd Packet",
            "Total Length of Bwd Packet",
            "Flow Bytes/s",
            "Bwd IAT Total",
            "Bwd IAT Mean",
            "Bwd IAT Std",
            "Bwd IAT Max",
            "Bwd IAT Min",
            "Bwd Header Length",
            "Bwd Packets/s",
            "PSH Flag Count",
            "ACK Flag Count",
            "CWR Flag Count",
            "ECE Flag Count",
            "Down/Up Ratio",
            "Average Packet Size",
            "Bwd Bytes/Bulk Avg",
            "Bwd Packet/Bulk Avg",
            "Bwd Bulk Rate Avg",
            "Subflow Fwd Bytes",
            "Subflow Bwd Packets",
            "Subflow Bwd Bytes",
            "Bwd Init Win Bytes",
            "Fwd Act Data Pkts",
            "Active Mean",
            "Active Std",
            "Active Max",
            "Active Min",
            "Idle Mean",
            "Idle Std",
            "Idle Max",
            "Idle Min",
        ],
        "scaler": "QuantileTransformer",
        "params": {"output_distribution": "normal"},
        "clip": None,
    },
    "D": {
        "features": [
            "Fwd Packet Length Max",
            "Fwd Packet Length Std",
            "Bwd Packet Length Max",
            "Fwd PSH Flags",
            "Fwd URG Flags",
            "Packet Length Max",
            "Packet Length Mean",
            "Packet Length Std",
            "Packet Length Variance",
            "FIN Flag Count",
            "RST Flag Count",
            "URG Flag Count",
        ],
        "scaler": "QuantileTransformer",
        "params": {"output_distribution": "normal"},
        "clip": None,
    },
}

CATEGORICAL = {
    "Protocol":
        [0, 6, 17]
}

CONFIG = {
    "groups": GROUPS,
    "categorical": CATEGORICAL,
    "drop_nans": True,
    "drop_nulls": True,
    "replace_infs": True,
    "target_col": "Label",
    "binary_classifier": True,
    "target_mappings": {
        "BENIGN": False,
        "benign": False,
        "*": True,
    },
}


class CicFlowMeterPreprocessor(BasePreprocessor):
    def __init__(self, seed: int, config: dict | None = None):
        super().__init__(CONFIG if config is None else config, seed)

        for key in ("target_col", "binary_classifier", "target_mappings"):
            if key not in self.config:
                raise ValueError(f"Config must have a '{key}' key.")

        if "*" not in self.config["target_mappings"]:
            raise ValueError("Catch-all mapping (*) must be specified in target mappings.")

    def _attach_label(self, data: pl.DataFrame, transformed: pl.DataFrame) -> pl.DataFrame:
        if not self.config["binary_classifier"]:
            return transformed

        target_col = self.config["target_col"]
        mappings = self.config["target_mappings"]

        mappings_expr = pl.lit(mappings["*"])
        for k, v in mappings.items():
            if k == "*":
                continue
            mappings_expr = pl.when(pl.col(target_col) == k).then(v).otherwise(mappings_expr)

        labels = data.select(target_col).with_row_index().with_columns(
            mappings_expr.cast(pl.Boolean).alias(target_col)
        )

        return transformed.join(labels, on="index", how="left")

    def transform(self, data: pl.DataFrame, drop_index: bool = False) -> pl.DataFrame:
        transformed = self._attach_label(data, super().transform(data))
        return transformed.drop("index") if drop_index else transformed

    def fit_transform(self, data: pl.DataFrame, drop_index: bool = False) -> pl.DataFrame:
        transformed = self._attach_label(data, super().fit_transform(data))
        return transformed.drop("index") if drop_index else transformed
