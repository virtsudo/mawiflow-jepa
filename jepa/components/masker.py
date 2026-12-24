from typing import Optional, Sequence
import numpy as np
import torch


class JEPAMasker:
    def __init__(
            self,
            feature_dim: int,
            k_min_frac: float = 0.18,
            k_max_frac: float = 0.34,
            stand_in: float = -2.0,
            noise_std: float = 0.0,
            group_indices: Optional[list[Sequence[int]]] = None,
            group_mask_prob: float = 0.25,
            feature_weights: Optional[Sequence[float]] = None,
            seed: int = 3407,
    ):
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        if not 0.0 <= k_min_frac <= k_max_frac <= 1.0:
            raise ValueError(f"need 0 <= k_min_frac <= k_max_frac <= 1, got {k_min_frac}, {k_max_frac}")
        if not 0.0 <= group_mask_prob <= 1.0:
            raise ValueError(f"group_mask_prob must be in [0, 1], got {group_mask_prob}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be non-negative, got {noise_std}")

        self.f = int(feature_dim)
        self.k_min = int(self.f * float(k_min_frac))
        self.k_max = int(self.f * float(k_max_frac))
        if self.k_max >= self.f:
            raise ValueError(f"k_max {self.k_max} would hide every feature of {self.f}")

        self.stand_in = float(stand_in)
        self.noise_std = float(noise_std)
        self.group_mask_prob = float(group_mask_prob)

        self.__seed = int(seed)
        self.__generators: dict[torch.device, torch.Generator] = dict()
        self.__weight_cache: dict[torch.device, torch.Tensor] = dict()
        self.__group_cache: dict[torch.device, torch.Tensor] = dict()

        if feature_weights is None:
            weights = torch.ones(self.f, dtype=torch.float32)
        else:
            weights = torch.as_tensor(list(feature_weights), dtype=torch.float32)
            if weights.numel() != self.f:
                raise ValueError(f"feature_weights must have {self.f} entries, got {weights.numel()}")
            if bool((weights < 0).any()):
                raise ValueError(f"feature_weights must be non-negative")
        self.__weights_cpu = weights.clamp_min(1e-6) / weights.clamp_min(1e-6).sum()

        if not group_indices:
            self.__group_matrix = None
        else:
            matrix = torch.zeros(len(group_indices), self.f, dtype=torch.bool)
            for row, group in enumerate(group_indices):
                index = torch.as_tensor(list(group), dtype=torch.long)
                if index.numel() == 0:
                    raise ValueError(f"group {row} is empty")
                if int(index.min()) < 0 or int(index.max()) >= self.f:
                    raise ValueError(f"group {row} indexes outside [0, {self.f})")
                matrix[row, index] = True
            self.__group_matrix = matrix

    def __generator(self, device: torch.device) -> torch.Generator:
        if device not in self.__generators:
            self.__generators[device] = torch.Generator(device=device).manual_seed(self.__seed)
        return self.__generators[device]

    def __weights(self, device: torch.device) -> torch.Tensor:
        if device not in self.__weight_cache:
            self.__weight_cache[device] = self.__weights_cpu.to(device)
        return self.__weight_cache[device]

    def __groups(self, device: torch.device) -> torch.Tensor:
        if device not in self.__group_cache:
            self.__group_cache[device] = self.__group_matrix.to(device)
        return self.__group_cache[device]

    def __call__(self, x: torch.Tensor, target_size: int | None = None) -> tuple[torch.Tensor, ...]:
        if x.ndim != 2 or x.shape[1] != self.f:
            raise ValueError(f"Expected input shape [B,{self.f}], got {tuple(x.shape)}")

        b, f = x.shape
        device = x.device
        gen = self.__generator(device)

        # how many features this row hides
        k = torch.randint(self.k_min, self.k_max + 1, (b,), generator=gen, device=device)

        # whole correlated families, forced into the budget rather than added to it
        hidden = torch.zeros(b, f, dtype=torch.bool, device=device)
        if self.__group_matrix is not None and self.group_mask_prob > 0.0:
            gm = self.__groups(device)
            pick = torch.rand(b, gm.shape[0], generator=gen, device=device) < self.group_mask_prob
            hidden = (pick.to(torch.float32) @ gm.to(torch.float32)) > 0.0

        # weighted sampling without replacement; forced cells rank first
        u = torch.rand(b, f, generator=gen, device=device).clamp_min(1e-12)
        key = u.log() / self.__weights(device)
        key = torch.where(hidden, key + 1e6, key)
        rank = key.argsort(dim=1, descending=True).argsort(dim=1)

        mask = (rank >= k.unsqueeze(1)).to(x.dtype)

        x_ctx = x
        if self.noise_std > 0.0:
            x_ctx = x + torch.randn(x.shape, generator=gen, device=device,
                                    dtype=x.dtype) * self.noise_std
        x_ctx = x_ctx * mask + self.stand_in * (1.0 - mask)

        if target_size is None:
            return x_ctx, mask
        else:
            if not 0 < target_size <= self.k_min:
                raise ValueError(f"target_size must be in (0, {self.k_min}] so the target stays disjoint from the context view, got {target_size}")
            target = (rank < target_size).to(x.dtype)
            x_tgt = x * target + self.stand_in * (1.0 - target)

        return x_ctx, mask, x_tgt, target


def mask_parameters(
        x: torch.Tensor,
        threshold: float = 0.9,
        sample: int = 200_000,
        seed: int = 3407,
) -> tuple[list[list[int]], list[float]]:
    if x.shape[0] > sample:
        g = torch.Generator().manual_seed(int(seed))
        x = x[torch.randperm(x.shape[0], generator=g)[:sample]]

    data = x.to(torch.float32).numpy()
    f = data.shape[1]

    corr = np.abs(np.nan_to_num(np.corrcoef(data, rowvar=False)))
    np.fill_diagonal(corr, 0.0)

    parent = list(range(f))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(f):
        for j in np.where(corr[i] >= threshold)[0]:
            ra, rb = find(i), find(int(j))
            if ra != rb:
                parent[rb] = ra

    clusters: dict[int, list[int]] = dict()
    for i in range(f):
        clusters.setdefault(find(i), []).append(i)

    majority = np.array([
        np.bincount(np.unique(data[:, k], return_inverse=True)[1]).max() / len(data)
        for k in range(f)
    ])

    groups = [c for c in clusters.values() if len(c) > 1]
    weights = np.clip(1.0 - majority, 1e-6, None).tolist()

    return groups, weights
