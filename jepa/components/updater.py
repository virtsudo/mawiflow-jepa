import torch.nn as nn
import torch


class EMAUpdater:
    def __init__(
            self,
            decay: float = 0.996,
            decay_end: float | None = None,
            total_steps: int | None = None,
    ):
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"Decay must be in [0, 1), got {decay}")

        self.decay = float(decay)
        self.decay_end = decay if decay_end is None else float(decay_end)

        if not self.decay <= self.decay_end <= 1.0:
            raise ValueError(f"Decay End must be in [{self.decay}, 1), got {self.decay_end}")
        if total_steps is not None and total_steps < 1:
            raise ValueError(f"Total steps must be positive, got {total_steps}")

        self.total_steps = total_steps
        self.step = 0

    def _decay(self) -> float:
        if self.decay_end == self.decay or self.total_steps is None:
            return self.decay
        progress = min(self.step / self.total_steps, 1.0)
        return self.decay + (self.decay_end - self.decay) * progress

    @torch.no_grad()
    def update(self, context: nn.Module, target: nn.Module) -> None:
        decay = self._decay()

        # EMA: target = decay * target + (1 - decay) * context
        for cp, tp in zip(context.parameters(), target.parameters()):
            tp.mul_(decay).add_(cp, alpha=1.0 - decay)

        for cb, tb in zip(context.buffers(), target.buffers()):
            tb.copy_(cb)

        self.step += 1

    def state_dict(self) -> dict:
        return {"step": self.step}

    def load_state_dict(self, state: dict) -> None:
        self.step = int(state["step"])
