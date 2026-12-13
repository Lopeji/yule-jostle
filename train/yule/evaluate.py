"""Play a saved network against fixed opponents.

    python -m yule.evaluate runs/pilot/best.pt --vs random greedy minimax:2 --games 100 --sims 64
    python -m yule.evaluate runs/pilot/best.pt --vs policy     # with search against its own raw policy

Opponents: random, policy (the same network without search), another .pt file,
or a TypeScript player spec (greedy, minimax:N, timed:MS).
"""
from __future__ import annotations

import argparse
import json

from .arena import BotPlayer, NetPlayer, PolicyPlayer, RandomPlayer, match
from .selfplay import NetEvaluator, selfplay_core
from .train import load_net


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--vs", nargs="+", default=["random", "greedy", "minimax:2"])
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--turn-limit", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    core = selfplay_core(a.turn_limit)
    ev = NetEvaluator(core, load_net(a.checkpoint, core, a.device), a.device)
    me = NetPlayer(ev, a.sims)
    for spec in a.vs:
        closer = None
        if spec == "random":
            them = RandomPlayer()
        elif spec == "policy":
            them = PolicyPlayer(ev)
        elif spec.endswith(".pt"):
            them = NetPlayer(NetEvaluator(core, load_net(spec, core, a.device), a.device), a.sims, name=spec)
        else:
            them = closer = BotPlayer(spec)
        try:
            r = match(core, me, them, a.games, seed=777)
        finally:
            if closer:
                closer.close()
        print(json.dumps(r.to_json()) if a.json else r.line(), flush=True)


if __name__ == "__main__":
    main()
