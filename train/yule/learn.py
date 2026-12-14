"""The replay buffer, the network as a search evaluator, and the training step."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .encode import Encoder
from .game import Core, Pos
from .mcts import Evaluator
from .net import Net
from .selfplay import Samples, empty_samples
from .symmetry import Symmetries


class ReplayBuffer:
    """The most recent `capacity` samples."""

    def __init__(self, core: Core, capacity: int):
        self.capacity = capacity
        e = empty_samples(core)
        self.data = Samples(*(np.zeros((capacity, *getattr(e, f).shape[1:]), getattr(e, f).dtype)
                              for f in Samples.__dataclass_fields__))
        self.size = 0
        self.next = 0
        self.added = 0

    def __len__(self) -> int:
        return self.size

    def add(self, s: Samples) -> None:
        k = len(s)
        if k > self.capacity:
            s = Samples(*(getattr(s, f)[-self.capacity:] for f in Samples.__dataclass_fields__))
            k = self.capacity
        idx = (self.next + np.arange(k)) % self.capacity
        for f in Samples.__dataclass_fields__:
            getattr(self.data, f)[idx] = getattr(s, f)
        self.next = int((self.next + k) % self.capacity)
        self.size = min(self.size + k, self.capacity)
        self.added += k

    def sample(self, batch: int, rng: np.random.Generator) -> Samples:
        idx = rng.integers(self.size, size=batch)
        return Samples(*(getattr(self.data, f)[idx] for f in Samples.__dataclass_fields__))

    def save(self, path: Path) -> None:
        arrays = {f: getattr(self.data, f)[: self.size] for f in Samples.__dataclass_fields__}
        np.savez(path, next=self.next, added=self.added, **arrays)

    def load(self, path: Path) -> None:
        with np.load(path) as d:
            self.size = 0
            self.next = 0
            self.add(Samples(*(d[f] for f in Samples.__dataclass_fields__)))
            self.next = int(d["next"]) % self.capacity
            self.added = int(d["added"])


def make_evaluator(net: Net, core: Core, device: torch.device | str) -> Evaluator:
    enc = Encoder(core)
    half = torch.device(device).type == "cuda"

    @torch.inference_mode()
    def evaluate(positions: Sequence[Pos]):
        x = torch.from_numpy(np.stack([enc.encode(p) for p in positions])).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            logits, value, _, _ = net(x)
        return logits.float().cpu().numpy(), value.float().cpu().numpy()

    return evaluate


@dataclass
class TrainConfig:
    batch: int = 512
    lr: float = 2e-3
    weight_decay: float = 1e-4
    # Value target: (1 - value_mix) * game result + value_mix * search value.
    value_mix: float = 0.25
    outcome_weight: float = 0.25
    turns_weight: float = 0.1


def train_steps(net: Net, opt: torch.optim.Optimizer, buffer: ReplayBuffer, steps: int, cfg: TrainConfig,
                sym: Symmetries, device: torch.device | str, rng: np.random.Generator) -> dict[str, float]:
    net.train()
    totals = {"loss": 0.0, "policy": 0.0, "value": 0.0, "outcome": 0.0, "turns": 0.0, "policy_entropy": 0.0}
    for _ in range(steps):
        b = buffer.sample(cfg.batch, rng)
        k = int(rng.integers(len(sym)))
        planes = sym.planes(k, b.planes)
        mask = sym.policy(k, b.mask)
        policy = sym.policy(k, b.policy.astype(np.float32))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
        x, m, p = t(planes), t(mask), t(policy)
        z = (1 - cfg.value_mix) * b.z + cfg.value_mix * b.search_value
        logits, value, outcome, turns = net(x)
        logp = F.log_softmax(logits.masked_fill(~m, -1e9), dim=1)
        policy_loss = -(p * logp).sum(1).mean()
        value_loss = F.mse_loss(value, t(z.astype(np.float32)))
        outcome_loss = F.cross_entropy(outcome, t(b.outcome.astype(np.int64)))
        turns_loss = F.smooth_l1_loss(turns, t(b.turns_left))
        loss = policy_loss + value_loss + cfg.outcome_weight * outcome_loss + cfg.turns_weight * turns_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            entropy = -(p * torch.log(p.clamp_min(1e-12))).sum(1).mean()
        for key, v in (("loss", loss), ("policy", policy_loss), ("value", value_loss), ("outcome", outcome_loss),
                       ("turns", turns_loss), ("policy_entropy", entropy)):
            totals[key] += float(v.detach()) / steps
    net.eval()
    return totals
