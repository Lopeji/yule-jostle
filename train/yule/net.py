"""The network: a small residual tower with four heads.

- policy: a logit for every move code. Placements, hangs and gathers come from
  one plane per kind of move; a build's logit is the mean of a "build" plane
  over the row's squares. So the policy is fully convolutional and respects
  the tree's symmetries by construction of its inputs.
- value: the expected result for the player to move, -1 to 1.
- outcome: how the game will end: parade, family, jingle or draw.
- turns left: how many turns remain, in hundreds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .encode import PLANES, plane_scale
from .game import Core

OUTCOMES = ("parade", "family", "jingle", "draw")


@dataclass
class NetConfig:
    channels: int = 64
    blocks: int = 6


class Block(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class Net(nn.Module):
    def __init__(self, core: Core, cfg: NetConfig = NetConfig()):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        n = core.n
        self.n = n
        self.register_buffer("scale", torch.tensor(plane_scale(core)).view(1, PLANES, 1, 1))
        self.register_buffer("windows", torch.tensor(core.windows, dtype=torch.long))
        self.stem = nn.Sequential(nn.Conv2d(PLANES, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.tower = nn.Sequential(*[Block(c) for _ in range(cfg.blocks)])
        self.policy = nn.Sequential(
            nn.Conv2d(c, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 5, 1)
        )
        self.value_trunk = nn.Sequential(
            nn.Conv2d(c, 4, 1, bias=False), nn.BatchNorm2d(4), nn.ReLU(), nn.Flatten(),
            nn.Linear(4 * n, 128), nn.ReLU(),
        )
        self.value = nn.Linear(128, 1)
        self.outcome = nn.Linear(128, len(OUTCOMES))
        self.turns_left = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor):
        """x: uint8 or float planes [B, PLANES, size, size]. Returns policy logits, value, outcome logits, turns left."""
        x = x.float() * self.scale
        h = self.tower(self.stem(x))
        p = self.policy(h).flatten(2)  # [B, 5, n]
        builds = p[:, 4][:, self.windows].mean(-1)  # [B, windows]
        logits = torch.concat([p[:, :4].flatten(1), builds], dim=1)
        t = self.value_trunk(h)
        return logits, torch.tanh(self.value(t)).squeeze(-1), self.outcome(t), F.softplus(self.turns_left(t)).squeeze(-1)

    def describe(self) -> dict:
        return {**asdict(self.cfg), "parameters": sum(p.numel() for p in self.parameters())}
