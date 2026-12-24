from jepa.pre_train.jepa_config import TrainConfig
from jepa.pre_train.jepa_model import JEPAModel
from jepa.components.masker import JEPAMasker
from torch.utils.data import DataLoader
from torch.amp import GradScaler
from utils import plot_curve, log
from torch import autocast
from tqdm import tqdm
import torch
import math
import os


def _param_groups(modules, weight_decay: float) -> list[dict]:
    decay, plain = list(), list()
    for module in modules:
        for _, par in module.named_parameters():
            if not par.requires_grad:
                continue
            (plain if par.ndim <= 1 else decay).append(par)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": plain, "weight_decay": 0.0}
    ]


def _lr_scale(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train_jepa(
        model: JEPAModel,
        train_loader: DataLoader,
        masker: JEPAMasker,
        cfg: TrainConfig,
        device: torch.device,
        dataset_info: str
) -> dict[str, list[float]]:

    model.train()
    model.target.eval()

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg.num_epochs
    if cfg.total_steps is None:
        cfg.total_steps = total_steps

    target_size = None if cfg.target_frac is None else max(1, int(masker.k_min * cfg.target_frac))
    log("INFO", f"Target: {'whole row' if target_size is None else f'{target_size} features, disjoint'}")

    params = list(model.context.parameters()) + list(model.predictor.parameters())
    opt = torch.optim.AdamW(
        _param_groups([model.context, model.predictor], cfg.weight_decay),
        lr=cfg.lr, fused=True
    )
    warmup = int(total_steps * cfg.warmup_frac)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: _lr_scale(s, total_steps, warmup)
    )

    use_amp = cfg.amp and device.type == "cuda"
    scaler = GradScaler(device.type, enabled=use_amp)

    curves: dict[str, list[float]] = {"total": list(), "predict": list(), "spread": list()}

    for epoch in range(cfg.num_epochs):
        running = torch.zeros(3, device=device)

        for xb, _ in tqdm(train_loader, desc=f">>> [Epoch {epoch + 1:02d}/{cfg.num_epochs}]"):

            xb = xb.to(device, non_blocking=True)

            if target_size is None:
                xc, mc = masker(xb)
                xt, mt = xb, None
            else:
                xc, mc, xt, mt = masker(xb, target_size=target_size)

            opt.zero_grad()
            with autocast(device_type=device.type, enabled=use_amp):
                loss, parts = model(xc, mc, xt, mt)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                opt.step()

            sched.step()
            model.ema.update(model.context, model.target)

            running += torch.stack([loss.detach(), parts["predict"], parts["spread"]])

        total, predict, spread = (running / max(1, steps_per_epoch)).tolist()
        curves["total"].append(total)
        curves["predict"].append(predict)
        curves["spread"].append(spread)

        log("INFO", f"Epoch: {epoch + 1:02d}/{cfg.num_epochs}, Loss = {total:.6f}, Predict = {predict:.6f}, Spread = {spread:.6f}, lr = {sched.get_last_lr()[0]:.2e}")

        if cfg.checkpoint_every and (epoch + 1) % cfg.checkpoint_every == 0:
            torch.save(
                {"context": model.context.state_dict(),
                 "target": model.target.state_dict(),
                 "predictor": model.predictor.state_dict(),
                 "ema": model.ema.state_dict(),
                 "epoch": epoch + 1},
                os.path.join(cfg.checkpoint_path, f"jepa_{dataset_info}_e{epoch + 1:03d}.pt")
            )

    for name, values in curves.items():
        plot_curve(values, f"JEPA {name} (MAWIFlow {dataset_info})", cfg.metrics_path, f"{dataset_info}_{name}", desc=True, scale=True)

    return curves
