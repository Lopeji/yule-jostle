"""Export a trained network for the TypeScript engine (src/net.ts), with test fixtures.

    python -m yule.export --net runs/x/net-final.pt --out ../models/x.ynet --fixtures ../test/fixtures/net-golden.json

The file: the bytes "YNET", a little-endian uint32 header length, a JSON header,
then every tensor as little-endian float16, in the header's order. Batch norms
are folded into the convolutions before them, so the TypeScript side only
needs convolutions, ReLU, linear layers and the heads.

The fixtures hold positions with the outputs of a NumPy copy of the exported
network (the same float16 weights), and the moves and improved policies of a
deterministic search, so the TypeScript port can be checked against them.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from .encode import PLANES, Encoder, plane_scale
from .game import OVER, Core, Pos, legal_codes, new_game, play
from .mcts import SearchConfig, search
from .net import OUTCOMES, Net, NetConfig

MAGIC = b"YNET"


def _fold(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
    w = conv.weight.detach() * scale[:, None, None, None]
    b = bn.bias.detach() - bn.running_mean * scale
    return w.numpy().astype(np.float32), b.numpy().astype(np.float32)


def folded_tensors(net: Net) -> list[tuple[str, np.ndarray]]:
    """The network as plain tensors, batch norms folded in. Order matters: it is the file's order."""
    t: list[tuple[str, np.ndarray]] = []
    w, b = _fold(net.stem[0], net.stem[1])
    t += [("stem.w", w), ("stem.b", b)]
    for i, block in enumerate(net.tower):
        w1, b1 = _fold(block.conv1, block.bn1)
        w2, b2 = _fold(block.conv2, block.bn2)
        t += [(f"block{i}.w1", w1), (f"block{i}.b1", b1), (f"block{i}.w2", w2), (f"block{i}.b2", b2)]
    w, b = _fold(net.policy[0], net.policy[1])
    t += [("policy1.w", w[:, :, 0, 0]), ("policy1.b", b)]
    t += [("policy2.w", net.policy[3].weight.detach().numpy()[:, :, 0, 0]), ("policy2.b", net.policy[3].bias.detach().numpy())]
    w, b = _fold(net.value_trunk[0], net.value_trunk[1])
    t += [("value1.w", w[:, :, 0, 0]), ("value1.b", b)]
    fc = net.value_trunk[4]
    t += [("hidden.w", fc.weight.detach().numpy()), ("hidden.b", fc.bias.detach().numpy())]
    for name, layer in (("value", net.value), ("outcome", net.outcome), ("turns", net.turns_left)):
        t += [(f"{name}.w", layer.weight.detach().numpy()), (f"{name}.b", layer.bias.detach().numpy())]
    return [(k, np.ascontiguousarray(v, dtype=np.float32)) for k, v in t]


def write_model(path: Path, net: Net, core: Core, meta: dict) -> dict[str, np.ndarray]:
    """Write the file; return the tensors as the TypeScript side will see them (float16, widened)."""
    tensors = folded_tensors(net)
    header = {
        "format": "ynet", "version": 1,
        "channels": net.cfg.channels, "blocks": net.cfg.blocks, "planes": PLANES, "size": core.size,
        "policyPlanes": 5, "valueChannels": 4, "hidden": 128, "outcomes": list(OUTCOMES),
        "planeScale": [float(x) for x in plane_scale(core)],
        "tensors": [[name, list(a.shape)] for name, a in tensors],
        "dtype": "float16", **meta,
    }
    head = json.dumps(header, separators=(",", ":")).encode()
    body = b"".join(a.astype("<f2").tobytes() for _, a in tensors)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(MAGIC + struct.pack("<I", len(head)) + head + body)
    return {name: a.astype(np.float16).astype(np.float32) for name, a in tensors}


class NumpyNet:
    """The exported network in NumPy, written the way src/net.ts computes it."""

    def __init__(self, t: dict[str, np.ndarray], core: Core, blocks: int):
        self.t, self.core, self.blocks = t, core, blocks
        self.enc = Encoder(core)
        self.windows = np.asarray(core.windows, dtype=np.int64)

    @staticmethod
    def _conv3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        c, size, _ = x.shape
        p = np.zeros((c, size + 2, size + 2), dtype=np.float64)
        p[:, 1:-1, 1:-1] = x
        out = np.zeros((w.shape[0], size, size), dtype=np.float64)
        for dr in range(3):
            for dc in range(3):
                out += np.einsum("oi,irc->orc", w[:, :, dr, dc], p[:, dr:dr + size, dc:dc + size])
        return out + b[:, None, None]

    def __call__(self, pos: Pos) -> dict:
        t, n = self.t, self.core.n
        x = self.enc.encode(pos).astype(np.float64) * self.enc.scale[:, None, None]
        h = np.maximum(self._conv3(x, t["stem.w"], t["stem.b"]), 0)
        for i in range(self.blocks):
            y = np.maximum(self._conv3(h, t[f"block{i}.w1"], t[f"block{i}.b1"]), 0)
            y = self._conv3(y, t[f"block{i}.w2"], t[f"block{i}.b2"])
            h = np.maximum(h + y, 0)
        flat = h.reshape(h.shape[0], n)
        p = np.maximum(t["policy1.w"] @ flat + t["policy1.b"][:, None], 0)
        p = t["policy2.w"] @ p + t["policy2.b"][:, None]
        logits = np.concatenate([p[:4].reshape(-1), p[4][self.windows].mean(-1)])
        v = np.maximum(t["value1.w"] @ flat + t["value1.b"][:, None], 0).reshape(-1)
        hid = np.maximum(t["hidden.w"] @ v + t["hidden.b"], 0)
        value = float(np.tanh(t["value.w"] @ hid + t["value.b"])[0])
        outcome = t["outcome.w"] @ hid + t["outcome.b"]
        turns = float(np.logaddexp(0, (t["turns.w"] @ hid + t["turns.b"])[0]))
        return {"logits": logits, "value": value, "outcome": outcome, "turns": turns}


def sample_positions(core: Core, count: int, seed: int) -> list[Pos]:
    """Positions from random games, every phase represented."""
    rng = np.random.default_rng(seed)
    out: list[Pos] = []
    while len(out) < count:
        pos = new_game(core, int(rng.integers(2)))
        while pos.phase != OVER and len(out) < count:
            legal = legal_codes(core, pos)
            if len(legal) > 1 and rng.random() < 0.15:
                out.append(Pos.from_json(pos.to_json()))  # copy() leaves out the options
            pos = play(core, pos, legal[int(rng.integers(len(legal)))])
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--positions", type=int, default=24)
    ap.add_argument("--simulations", type=int, default=32)
    args = ap.parse_args(argv)

    core = Core.load()
    ck = torch.load(args.net, map_location="cpu")
    net = Net(core, NetConfig(**ck["net_config"])).eval()
    net.load_state_dict(ck["net"])
    meta = {"name": args.name or Path(args.net).stem, "iteration": int(ck.get("iteration", 0))}
    t16 = write_model(Path(args.out), net, core, meta)

    # The folding is exact up to rounding: check it against PyTorch before trusting the fixtures.
    t32 = dict(folded_tensors(net))
    exact, rounded = NumpyNet(t32, core, net.cfg.blocks), NumpyNet(t16, core, net.cfg.blocks)
    positions = sample_positions(core, args.positions, seed=7)
    enc = Encoder(core)
    with torch.no_grad():
        x = torch.from_numpy(np.stack([enc.encode(p) for p in positions]))
        logits, value, outcome, turns = net(x)
    fold_err = max(float(np.abs(exact(p)["logits"] - logits[i].numpy()).max()) for i, p in enumerate(positions))
    half_err = max(float(np.abs(rounded(p)["logits"] - logits[i].numpy()).max()) for i, p in enumerate(positions))
    print(f"folding: max logit difference {fold_err:.2e}; float16 weights: {half_err:.2e}")
    if fold_err > 1e-3:
        raise SystemExit("the folded network doesn't match PyTorch")

    def evaluate(ps):
        outs = [rounded(p) for p in ps]
        return np.stack([o["logits"] for o in outs]), np.array([o["value"] for o in outs])

    cfg = SearchConfig(simulations=args.simulations, gumbel=False)
    results = search(core, positions, evaluate, cfg, np.random.default_rng(0))
    cases = []
    for p, r in zip(positions, results):
        o = rounded(p)
        cases.append({
            "pos": p.to_json(),
            "logits": [round(float(v), 5) for v in o["logits"]],
            "value": round(o["value"], 6),
            "outcome": [round(float(v), 5) for v in o["outcome"]],
            "turns": round(o["turns"], 6),
            "search": {"move": r.move, "legal": [int(m) for m in r.legal],
                       "policy": [round(float(v), 6) for v in r.policy], "value": round(r.root_value, 6)},
        })
    fixtures = {"model": Path(args.out).name, "simulations": args.simulations, "maxConsidered": cfg.max_considered,
                "cVisit": cfg.c_visit, "cScale": cfg.c_scale, "cases": cases}
    Path(args.fixtures).parent.mkdir(parents=True, exist_ok=True)
    Path(args.fixtures).write_text(json.dumps(fixtures, separators=(",", ":")) + "\n")
    size = Path(args.out).stat().st_size
    print(f"wrote {args.out} ({size:,} bytes) and {len(cases)} fixture positions to {args.fixtures}")


if __name__ == "__main__":
    main()
