from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from copy import deepcopy
import polars as pl
import numpy as np

SCALERS = {
    "StandardScaler": StandardScaler,
    "RobustScaler": RobustScaler,
    "QuantileTransformer": QuantileTransformer,
}


class BasePreprocessor:
    def __init__(self, config: dict, seed: int):
        self.config = deepcopy(config)
        self.seed = int(seed)
        self.fitted = False

        for key in ("groups", "categorical", "drop_nans", "drop_nulls", "replace_infs"):
            if key not in self.config:
                raise ValueError(f"Config must have a '{key}' key.")

        self.scalers: dict[str, object] = dict()

        for name, spec in self.config["groups"].items():
            for key in ("features", "scaler", "params", "clip"):
                if key not in spec:
                    raise ValueError(f"Group '{name}' must have a '{key}' key.")

            if (cls := SCALERS.get(spec["scaler"])) is None:
                raise ValueError(f"Unknown scaler: {spec['scaler']}")

            params = dict(spec["params"])
            if cls is QuantileTransformer:
                params.setdefault("random_state", self.seed)

            self.scalers[name] = cls(**params)

    def _clean(self, data: pl.DataFrame) -> pl.DataFrame:
        if self.config["replace_infs"]:
            float_cols = [c for c, dt in data.schema.items() if dt.is_float()]
            clean_data = data.with_columns(
                [
                    pl.when(pl.col(col).is_infinite())
                    .then(np.nan)
                    .otherwise(pl.col(col))
                    .alias(col)
                    for col in float_cols
                ]
            )
        else:
            clean_data = data

        if self.config["drop_nans"]:
            clean_data = clean_data.drop_nans()
            if clean_data.is_empty():
                raise ValueError("Every row contained a NaN; nothing survived cleaning.")

        if self.config["drop_nulls"]:
            clean_data = clean_data.drop_nulls()
            if clean_data.is_empty():
                raise ValueError("Every row contained null; nothing survived cleaning.")

        return clean_data

    def _features(self) -> list[str]:
        return [f for spec in self.config["groups"].values() for f in spec["features"]]

    def _check(self, data: pl.DataFrame) -> None:
        missing_numerical = [f for f in self._features() if f not in data.columns]
        if missing_numerical:
            raise ValueError(f"Numerical features not found in data: {missing_numerical}")

        levels: dict[str, list] = self.config["categorical"]
        missing_categorical = [f for f in levels if f not in data.columns]
        if missing_categorical:
            raise ValueError(f"Categorical features not found in data: {missing_categorical}")

        for feature, values in levels.items():
            unknown = (
                data.select(pl.col(feature).unique())
                .filter(~pl.col(feature).is_in(values))
            )
            if not unknown.is_empty():
                raise ValueError(f"Unknown levels in '{feature}': {unknown.to_series().to_list()}")

    def _prepare(self, data: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
        data_with_index = data.with_row_index()
        clean_data = self._clean(data_with_index.select(["index"] + self._features()))
        return data_with_index, clean_data

    def _fit_scalers(self, clean_data: pl.DataFrame) -> None:
        for name, spec in self.config["groups"].items():
            self.scalers[name].fit(clean_data.select(spec["features"]).to_numpy())
        self.fitted = True

    def _assemble(self, data_with_index: pl.DataFrame, clean_data: pl.DataFrame) -> pl.DataFrame:
        blocks: dict[str, np.ndarray] = dict()

        for name, spec in self.config["groups"].items():
            block = self.scalers[name].transform(
                clean_data.select(spec["features"]).to_numpy()
            )
            if spec["clip"] is not None:
                np.clip(block, -spec["clip"], spec["clip"], out=block)
            for idx, col in enumerate(spec["features"]):
                blocks[col] = block[:, idx]

        numerical_df = pl.concat(
            [
                clean_data.select("index"),
                pl.DataFrame({col: blocks[col] for col in self._features()})
            ],
            how="horizontal"
        )

        one_hot = data_with_index.select(
            ["index"]
            + [
                (pl.col(feature) == level).alias(f"{feature}_{level}")
                for feature, values in self.config["categorical"].items()
                for level in values
            ]
        )

        result_df = numerical_df.join(one_hot, on="index", how="left")

        if result_df.height != numerical_df.height:
            raise ValueError("Row count changed while joining categorical features.")

        return result_df

    def fit(self, data: pl.DataFrame):
        self._check(data)
        _, clean_data = self._prepare(data)
        self._fit_scalers(clean_data)
        return self

    def transform(self, data: pl.DataFrame, drop_index: bool = False) -> pl.DataFrame:
        if not self.fitted:
            raise ValueError("Preprocessor must be fitted before transforming data.")

        self._check(data)
        data_with_index, clean_data = self._prepare(data)
        results_df = self._assemble(data_with_index, clean_data)

        return results_df.drop("index") if drop_index else results_df

    def fit_transform(self, data: pl.DataFrame, drop_index: bool = False) -> pl.DataFrame:
        self._check(data)
        data_with_index, clean_data = self._prepare(data)
        self._fit_scalers(clean_data)
        results_df = self._assemble(data_with_index, clean_data)

        return results_df.drop("index") if drop_index else results_df

    def feature_names(self) -> list[str]:
        return self._features() + [
            f"{feature}_{level}"
            for feature, values in self.config["categorical"].items()
            for level in values
        ]
