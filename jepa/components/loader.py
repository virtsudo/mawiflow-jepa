from jepa.preprocessors.preprocessor_main import CicFlowMeterPreprocessor
from torch.utils.data import TensorDataset, DataLoader
import polars as pl
import torch
import gc


class JEPADataLoader:
    def __init__(self,
                 year_name: str,
                 batch_size: int,
                 random_state: int,
                 test_size: float = 0.2,
                 shuffle: bool = True,
                 drop_last: bool = True
                 ):
        self.__years = ("2011", "2016", "2021")
        self.__name: str = f"d{year_name}"
        self.__random_state: int = int(random_state)
        self.__batch_size: int = int(batch_size)
        self.__test_size: float = float(test_size)
        self.__stratify: str = "Label"
        self.__preprocessor: CicFlowMeterPreprocessor = CicFlowMeterPreprocessor(seed=random_state)
        self.__features = self.__preprocessor.feature_names()
        self.__tests: dict[str, DataLoader | None] = dict()

        train_df, test_df = self.__train_test_split(self.__read_dataset(year_name))

        train_df: pl.DataFrame = self.__preprocessor.fit_transform(train_df, drop_index=True)
        test_df: pl.DataFrame = self.__preprocessor.transform(test_df, drop_index=True)

        self._check_features(train_df, test_df)

        train_df = train_df.with_columns(pl.col("Label").cast(pl.UInt8).alias("Label"))
        test_df = test_df.with_columns(pl.col("Label").cast(pl.UInt8).alias("Label"))

        self.__train: DataLoader | None = self.__convert_to_loader(train_df, shuffle=shuffle, drop_last=drop_last, num_workers=2)
        self.__test: DataLoader | None = self.__convert_to_loader(test_df)

    def __read_dataset(self, year: str) -> pl.DataFrame:
        if year not in self.__years:
            raise ValueError(f"Invalid year: {year}")
        return pl.read_parquet(f"data/cicflowmeter_sample_{year}-01_n3_000_000.parquet")

    def _check_features(self, train_df: pl.DataFrame, test_df: pl.DataFrame):
        for name, frame in (("train", train_df), ("test", test_df)):
            columns = [c for c in frame.columns if c != "Label"]
            if columns != self.__features:
                raise ValueError(f"{name} features mismatch: {set(self.__features) ^ set(columns)}")

    def __train_test_split(self, df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
        train_size = 1 - self.__test_size
        df = df.sample(fraction=1.0, seed=self.__random_state, shuffle=True)

        if self.__stratify is None:
            n = len(df)
            split_idx = int(n * train_size)
            train_df = df[:split_idx]
            test_df = df[split_idx:]

        else:
            df = df.with_columns(
                pl.int_range(0, pl.len()).over(self.__stratify).alias("__row_id"),
                pl.len().over(self.__stratify).alias("__group_size"),
            )

            threshold = pl.col("__group_size") * train_size

            train_df = df.filter(
                pl.col("__row_id") < threshold
            ).drop(["__row_id", "__group_size"])

            test_df = df.filter(
                pl.col("__row_id") >= threshold
            ).drop(["__row_id", "__group_size"])

        return train_df, test_df

    def __convert_to_loader(self, df: pl.DataFrame, shuffle: bool = False, drop_last: bool = False, num_workers: int = 0) -> DataLoader:
        X = df.select(self.__features).to_numpy().astype("float32")
        y = df["Label"].to_numpy().astype("int64")

        return DataLoader(
            TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
            batch_size=self.__batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=num_workers,
            prefetch_factor=num_workers if num_workers > 0 else None,   # depends on num_worker
            persistent_workers=(num_workers > 0)                        # depends on num_worker
        )

    def __test_split(self, df: pl.DataFrame) -> pl.DataFrame:
        train_size = 1 - self.__test_size
        df = df.sample(fraction=1.0, seed=self.__random_state, shuffle=True)
        if self.__stratify is None:
            n = len(df)
            split_idx = int(n * train_size)
            test_df = df[split_idx:]
        else:
            df = df.with_columns(
                pl.int_range(0, pl.len()).over(self.__stratify).alias("__row_id"),
                pl.len().over(self.__stratify).alias("__group_size"),
            )
            threshold = pl.col("__group_size") * train_size
            test_df = df.filter(
                pl.col("__row_id") >= threshold
            ).drop(["__row_id", "__group_size"])
        return test_df

    def get_tests(self, prep: CicFlowMeterPreprocessor | None = None) -> dict[str, DataLoader | None]:
        prep = prep if prep is not None else self.__preprocessor

        self.release_train()
        self.release_test()

        for y in self.__years:
            tmp = self.__test_split(self.__read_dataset(y))
            tmp = prep.transform(tmp, drop_index=True)
            tmp = tmp.with_columns(pl.col("Label").cast(pl.UInt8).alias("Label"))
            tmp = self.__convert_to_loader(tmp)
            self.__tests[y] = tmp

        return self.__tests

    def get_input_dim(self) -> int: return len(self.__features)

    def get_features(self) -> list[str]: return self.__features

    def get_year(self) -> str: return self.__name[1:]

    def get_preprocessor(self) -> CicFlowMeterPreprocessor: return self.__preprocessor

    def get_train(self) -> DataLoader | None: return self.__train

    def get_test(self) -> DataLoader | None: return self.__test

    def release_train(self):
        self.__train = None
        gc.collect()

    def release_test(self):
        self.__test = None
        gc.collect()

    def release_tests(self):
        for t in self.__tests:
            self.__tests[t] = None
        gc.collect()
