from jepa.components.classhead import ShallowHead
from jepa.components.loader import JEPADataLoader
from utils import get_models, save_csv_year, log
from jepa.test.visual import visualize_all
from jepa.test.metrics import compute_all
import gc


def main():

    seed = 3407
    out_dir = "out/baseline/"
    years = ("2011", "2016", "2021")

    for year in years:
        data = JEPADataLoader(year, 1024, seed)
        log("INFO", f"Data: {year}, input_dim {data.get_input_dim()}")

        heads = {
            name: ShallowHead(name, seed, meta={"space": "raw", "train_year": year})
            for name in get_models(seed)
        }

        X_train, y_train = data.get_train().dataset.tensors
        for head in heads.values():
            head.fit(X_train.numpy(), y_train.numpy())
        log("INFO", f"Heads fitted on {tuple(X_train.shape)}")

        del X_train, y_train
        gc.collect()

        results = dict()

        for test_year, loader in data.get_tests().items():
            X_test, y_test = loader.dataset.tensors
            X_test, y_test = X_test.numpy(), y_test.numpy()

            scores = {name: head.score(X_test) for name, head in heads.items()}
            results[f"{year}_{test_year}"] = compute_all(scores, y_test)

            log("INFO", f"Test {year} -> {test_year}: Done")

        save_csv_year(year, results, out_dir)
        visualize_all(results, out_dir)
        log("INFO", f"Saved: {year}")

        data.release_tests()
        del data, heads, results
        gc.collect()


if __name__ == "__main__":
    main()
