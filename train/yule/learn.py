"""The replay buffer and one training step."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .net import Net
from .selfplay import Samples
from .symmetry import Symmetries


class Replay:
    """A ring buffer of the most recent `capacity` samples."""

    def __init__(self, capacity: int, planes_shape: tuple[int, ...], moves: int):
        self.capacity = capacity
        self.planes = np.zeros((capacity, *planes_shape), dtype=np.uint8)
        self.policy = np.zeros((capacity, moves), dtype=np.float16)
        self.value = np.zeros(capacity, dtype=np.float32)
        self.outcome = np.zeros(capacity, dtype=np.int64)
        self.left = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.next = 0
        self.added = 0

    def add(self, s: Samples) -> None:
        k = len(s)
        if k > self.capacity:
            s = Samples(*(getattr(s, f)[-self.capacity:] for f in ("planes", "policy", "value", "outcome", "left")))
            k = self.capacity
        idx = (self.next + np.arange(k)) % self.capacity
        self.planes[idx] = s.planes
        self.policy[idx] = s.policy
        self.value[idx] = s.value
        self.outcome[idx] = s.outcome
        self.left[idx] = s.left
        self.next = int((self.next + k) % self.capacity)
        self.size = min(self.size + k, self.capacity)
        self.added += k

    def sample(self, batch: int, rng: np.random.Generator, sym: Symmetries | None) -> Samples:
        idx = rng.integers(self.size, size=batch)
        planes = self.planes[idx]
        policy = self.policy[idx].astype(np.float32)
        if sym is not None:
            which = rng.integers(len(sym), size=batch)
            for i in range(1, len(sym)):
                rows = np.nonzero(which == i)[0]
                if len(rows):
                    planes[rows] = sym.planes(i, planes[rows])
                    policy[rows] = sym.policy(i, policy[rows])
        return Samples(planes, policy, self.value[idx], self.outcome[idx], self.left[idx])

    def save(self, path) -> None:
        n = self.size
        np.savez_compressed(path, planes=self.planes[:n], policy=self.policy[:n], value=self.value[:n],
                            outcome=self.outcome[:n], left=self.left[:n], next=self.next, added=self.added)

    def load(self, path) -> None:
        d = np.load(path)
        n = len(d["value"])
        self.planes[:n], self.policy[:n], self.value[:n] = d["planes"], d["policy"], d["value"]
        self.outcome[:n], self.left[:n] = d["outcome"], d["left"]
        self.size, self.next, self.added = n, int(d["next"]) % self.capacity, int(d["added"])


LOSS_WEIGHTS = {"policy": 1.0, "value": 1.0, "outcome": 0.25, "left": 0.1}


def losses(net: Net, batch: Samples, device: str) -> dict[str, torch.Tensor]:
    x = torch.from_numpy(batch.planes).to(device)
    target = torch.from_numpy(batch.policy).to(device)
    logits, value, outcome, left = net(x)
    # Not masked to the legal moves: illegal ones have a zero target and are simply pushed down.
    logits = logits.float()
    out = {
        "policy": -(target * F.log_softmax(logits, dim=1)).sum(1).mean(),
        "value": F.mse_loss(value.float(), torch.from_numpy(batch.value).to(device)),
        "outcome": F.cross_entropy(outcome.float(), torch.from_numpy(batch.outcome).to(device)),
        "left": F.smooth_l1_loss(left.float(), torch.from_numpy(batch.left).to(device)),
    }
    out["total"] = sum(LOSS_WEIGHTS[k] * v for k, v in out.items())
    return out


def train_step(net: Net, opt: torch.optim.Optimizer, batch: Samples, device: str) -> dict[str, float]:
    net.train()
    out = losses(net, batch, device)
    opt.zero_grad(set_to_none=True)
    out["total"].backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
    opt.step()
    return {k: float(v.detach()) for k, v in out.items()}
