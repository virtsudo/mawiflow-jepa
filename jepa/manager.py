from jepa.pre_train.jepa_config import TrainConfig, parse_args, set_seed
from jepa.components.masker import JEPAMasker, mask_parameters
from jepa.down_stream.ds_model import build_ds_model
from jepa.components.loader import JEPADataLoader
from jepa.pre_train.jepa_train import train_jepa
from jepa.pre_train.jepa_model import JEPAModel
from jepa.down_stream.ds_train import train_ds
from utils import log, loss_reg, save_csv_year
from jepa.test.visual import visualize_all
from jepa.test.test import test_all
from traceback import format_exc
from functools import wraps
import torch
import os


def _guard(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as error:
            log("ERROR", f"Unhandled exception: {error!r}")
            tb_str = format_exc().replace("\n", " | ")
            log("ERROR", f"Traceback: {tb_str}")
            raise
    return wrapper


@_guard
def cfg_point() -> tuple[TrainConfig, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg: TrainConfig = parse_args()
    set_seed(cfg.seed)

    for path in (cfg.checkpoint_path, cfg.metrics_path, cfg.losses_path):
        os.makedirs(path, exist_ok=True)

    log("INFO", f"Device: {str(device).upper()}")
    log("INFO", "Configuration: Ready")
    return cfg, device


@_guard
def dat_point(cfg: TrainConfig) -> JEPADataLoader:
    data = JEPADataLoader(cfg.year_name, cfg.batch_size, cfg.seed)

    cfg.datasets = {"train": data.get_year(), "test": data.get_year()}
    cfg.checkpoint_name = f"jepa_checkpoint_{data.get_year()}.pt"
    cfg.input_dim = data.get_input_dim()
    cfg.total_steps = len(data.get_train()) * cfg.num_epochs

    log("INFO", f"Data: {data.get_year()}, input_dim {cfg.input_dim}, {len(data.get_train())} batches, {cfg.total_steps} steps")

    return data


@_guard
def prt_point(cfg: TrainConfig, data: JEPADataLoader, device: torch.device) -> dict:
    # data masking (jepa)
    groups, weights = mask_parameters(
        data.get_train().dataset.tensors[0],
        threshold=cfg.corr_threshold,
        seed=cfg.seed
    )

    masker = JEPAMasker(
        feature_dim=cfg.input_dim,
        k_min_frac=cfg.k_min_frac,
        k_max_frac=cfg.k_max_frac,
        stand_in=cfg.stand_in,
        noise_std=cfg.noise_std,
        group_indices=groups,
        group_mask_prob=cfg.group_mask_prob,
        feature_weights=weights,
        seed=cfg.seed
    )
    log("INFO", f"Mask: k in [{masker.k_min}, {masker.k_max}], stand-in {cfg.stand_in}, {len(groups)} groups covering {sum(len(g) for g in groups)} features")

    # model (jepa)
    model = JEPAModel(input_dim=cfg.input_dim, cfg=cfg).to(device)
    log("INFO", f"Model: embed_dim {cfg.embed_dim}, repr_dim {model.context.repr_dim}, spread_weight {cfg.spread_weight}, lr {cfg.lr}, target {'whole row' if cfg.target_frac is None else f'{cfg.target_frac} of k_min'}")

    # pre-train (jepa)
    log("INFO", "Pre Train: Start")
    curves: dict[str, list[float]] = train_jepa(model, data.get_train(), masker, cfg, device, data.get_year())
    log("INFO", "Pre Train: Finish")

    for name, values in curves.items():
        loss_reg(values, f"jepa_{name}", cfg.losses_path)
    log("INFO", "Final: " + ", ".join(f"{k} = {v[-1]:.6f}" for k, v in curves.items()))

    # checkpoint save (jepa)
    checkpoint = {
        "context": model.context.state_dict(),
        "target": model.target.state_dict(),
        "predictor": model.predictor.state_dict(),
        "ema": model.ema.state_dict(),
        "feature_cols": data.get_features(),
        "preprocessor": data.get_preprocessor(),
        "mask_groups": groups,
        "mask_weights": weights,
        "repr_dim": model.context.repr_dim,
        "curves": curves,
        "config": cfg.__dict__,
    }
    torch.save(checkpoint, os.path.join(cfg.checkpoint_path, cfg.checkpoint_name))
    log("INFO", "Checkpoint: Saved")

    return checkpoint

@_guard
def dst_point(
        cfg: TrainConfig,
        data: JEPADataLoader,
        device: torch.device,
        checkpoint: dict | None = None,
) -> None:

    if checkpoint is None:
        checkpoint = torch.load(
            os.path.join(cfg.checkpoint_path, cfg.checkpoint_name), weights_only=False)
        log("INFO", f"Checkpoint: Loaded {cfg.checkpoint_name}")

    model = build_ds_model(cfg.input_dim, cfg, checkpoint, device)
    log("INFO", f"Downstream: {len(model.heads)} heads on repr_dim {model.encoder.repr_dim}")

    train_ds(model, data.get_train(), device)

    results = test_all(model, data.get_tests(), data.get_year(), device)

    save_csv_year(data.get_year(), results, cfg.metrics_path)
    visualize_all(results, cfg.metrics_path)
    model.save_heads(cfg.metrics_path, data.get_year())
    log("INFO", f"Downstream: Saved to {cfg.metrics_path}")

    data.release_tests()

    return None
