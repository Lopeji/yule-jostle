"""Play the network against the TypeScript engine's players (random, greedy, minimax, timed).

The engine runs in Node (scripts/move-server.ts); several servers answer in
parallel, so a slow opponent like `timed:1000` doesn't hold the match up.
Games are paired like scripts/arena.ts: every random opening is played twice,
once with the network on each side.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from .game import OVER, Core, Pos, legal_codes, new_game, play
from .mcts import Evaluator, SearchConfig, search

REPO = Path(__file__).resolve().parents[2]


class MoveServers:
    def __init__(self, count: int = 1, repo: Path = REPO):
        node = os.environ.get("NODE", "node")
        self.procs = [
            subprocess.Popen([node, str(repo / "scripts" / "move-server.ts")], cwd=repo, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, bufsize=1)
            for _ in range(count)
        ]

    def moves(self, requests: list[dict]) -> list[int]:
        """Answer requests, spread over the servers. Each server takes its share in order."""
        out: list[int] = [0] * len(requests)
        k = len(self.procs)
        for start in range(0, len(requests), k):
            chunk = list(enumerate(requests[start : start + k], start))
            for (i, req), proc in zip(chunk, self.procs):
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
            for (i, req), proc in zip(chunk, self.procs):
                reply = json.loads(proc.stdout.readline())
                if "error" in reply:
                    raise RuntimeError(f"move server: {reply['error']}")
                out[i] = reply["move"]
        return out

    def close(self) -> None:
        for p in self.procs:
            p.stdin.close()
            p.wait(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def elo(score: float, games: int) -> tuple[float, float]:
    clamp = lambda p: min(max(p, 0.5 / games), 1 - 0.5 / games)  # noqa: E731
    rating = lambda p: -400 * math.log10(1 / clamp(p) - 1)  # noqa: E731
    se = math.sqrt(clamp(score) * (1 - clamp(score)) / games)
    return rating(score), (rating(score + 1.96 * se) - rating(score - 1.96 * se)) / 2


def arena(core: Core, evaluate: Evaluator, cfg: SearchConfig, spec: str, games: int, seed: int = 1,
          random_turns: int = 2, servers: int | None = None) -> dict:
    """The network (searching with cfg) against `spec`. Returns wins, draws, losses, score and Elo for the network."""
    rng = np.random.default_rng(seed)
    servers = servers or min(8, max(1, (os.cpu_count() or 2) // 2))
    states: list[dict] = []
    for g in range(games):
        opening = np.random.default_rng(seed * 7919 + g // 2)
        states.append({"pos": new_game(core, 0), "net": 0 if g % 2 == 0 else 1, "opening": opening, "seed": seed * 1000 + g})
    with MoveServers(servers) as engine:
        while True:
            for s in states:
                while s["pos"].phase != OVER and s["pos"].turn_number < 2 * random_turns:
                    legal = legal_codes(core, s["pos"])
                    s["pos"] = play(core, s["pos"], legal[int(s["opening"].integers(len(legal)))])
            live = [s for s in states if s["pos"].phase != OVER]
            if not live:
                break
            mine = [s for s in live if s["pos"].turn == s["net"]]
            theirs = [s for s in live if s["pos"].turn != s["net"]]
            if mine:
                for s, r in zip(mine, search(core, [s["pos"] for s in mine], evaluate, cfg, rng)):
                    s["pos"] = play(core, s["pos"], r.move)
            if theirs:
                requests = [{"spec": spec, "seed": s["seed"], "turnLimit": core.turn_limit, "pos": s["pos"].to_json()} for s in theirs]
                for s, m in zip(theirs, engine.moves(requests)):
                    s["pos"] = play(core, s["pos"], m)
    wins = sum(1 for s in states if s["pos"].winner == s["net"])
    draws = sum(1 for s in states if s["pos"].winner < 0)
    losses = games - wins - draws
    score = (wins + draws / 2) / games
    rating, margin = elo(score, games)
    return {"games": games, "wins": wins, "draws": draws, "losses": losses, "score": round(score, 3),
            "elo": round(rating), "margin": round(margin),
            "turns_per_game": round(sum(s["pos"].turn_number for s in states) / games, 1)}


def main(argv: list[str] | None = None) -> None:
    """python -m yule.opponent --net runs/x/latest.pt --opponent minimax:2 --games 40 --simulations 64"""
    import argparse

    import torch

    from .learn import make_evaluator
    from .net import Net, NetConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--opponent", default="minimax:2")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--simulations", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--turn-limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    core = Core.load(turnLimit=args.turn_limit)
    ck = torch.load(args.net, map_location=args.device)
    net = Net(core, NetConfig(**ck["net_config"])).to(args.device).eval()
    net.load_state_dict(ck["net"])
    cfg = SearchConfig(simulations=args.simulations, gumbel=False)
    print(json.dumps(arena(core, make_evaluator(net, core, args.device), cfg, args.opponent, args.games, args.seed)))


if __name__ == "__main__":
    main()
