"""The training run: optional pre-training on teacher games, then rounds of self-play and learning.

    python -m yule.train --out runs/pilot --hours 1 --workers 16
    python -m yule.train --out runs/pilot --teacher teacher.jsonl.gz --pretrain-steps 3000 --hours 6

Each round:
  1. self-play: `--games` games with the current network (split across `--workers` processes);
  2. learning: enough steps that each new sample is seen about `--reuse` times;
  3. a checkpoint (runs/<name>/latest.pt), and a line in runs/<name>/log.jsonl.
Every `--eval-every` rounds the network plays the last saved "best" network and
a fixed TypeScript opponent; it becomes the new best if it scores at least 55%.

The run resumes from runs/<name>/latest.pt if it exists.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

from .arena import BotPlayer, NetPlayer, match
from .encode import PLANES
from .learn import Replay, train_step
from .mcts import SearchConfig
from .net import Net, NetConfig
from .selfplay import NetEvaluator, SelfPlayConfig, play_games, selfplay_core
from .symmetry import Symmetries


def _worker(args):
    state, net_cfg, sp_cfg, games, seed, turn_limit, device = args
    torch.set_num_threads(1)
    core = selfplay_core(turn_limit)
    net = Net(core, net_cfg).to(device)
    net.load_state_dict(state)
    samples, records = play_games(core, NetEvaluator(core, net, device), games, sp_cfg, np.random.default_rng(seed))
    return samples, [asdict(r) for r in records]


def selfplay_round(pool, net: Net, net_cfg: NetConfig, sp_cfg: SelfPlayConfig, games: int, workers: int,
                   seed: int, turn_limit: int, device: str, worker_device: str):
    if pool is None:
        core = selfplay_core(turn_limit)
        return play_games(core, NetEvaluator(core, net, device), games, sp_cfg, np.random.default_rng(seed))
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    share = [games // workers + (i < games % workers) for i in range(workers)]
    jobs = [(state, net_cfg, sp_cfg, g, seed * 1000 + i, turn_limit, worker_device) for i, g in enumerate(share) if g]
    from .selfplay import GameRecord, Samples
    out = pool.map(_worker, jobs)
    return Samples.concat([o[0] for o in out]), [GameRecord(**r) for o in out for r in o[1]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/run")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--rounds", type=int, default=0, help="stop after this many rounds (0: only the time limit)")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--games", type=int, default=256, help="self-play games per round")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--sims", type=int, default=32)
    ap.add_argument("--considered", type=int, default=16)
    ap.add_argument("--turn-limit", type=int, default=200)
    ap.add_argument("--buffer", type=int, default=250_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--reuse", type=float, default=4.0, help="how often each sample is used for learning, on average")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--teacher", help="teacher games (scripts/teacher-games.ts) to pre-train on first")
    ap.add_argument("--pretrain-steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-games", type=int, default=100)
    ap.add_argument("--eval-sims", type=int, default=64)
    ap.add_argument("--yardstick", default="minimax:2", help="the fixed TypeScript opponent ('' for none)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--worker-device", default=None, help="where self-play workers run the network (default: --device)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)

    a.worker_device = a.worker_device or a.device
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    core = selfplay_core(a.turn_limit)
    sym = Symmetries(core)
    net_cfg = NetConfig(a.channels, a.blocks)
    net = Net(core, net_cfg).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    replay = Replay(a.buffer, (PLANES, core.size, core.size), core.move_count)
    sp_cfg = SelfPlayConfig(search=SearchConfig(simulations=a.sims, max_considered=a.considered), turn_limit=a.turn_limit)
    rng = np.random.default_rng(a.seed)
    log = open(out / "log.jsonl", "a")

    def emit(entry):
        entry["time"] = time.time()
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(json.dumps(entry), flush=True)

    round_no = steps = 0
    latest = out / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=a.device, weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        round_no, steps = ck["round"], ck["steps"]
        if (out / "replay.npz").exists():
            replay.load(out / "replay.npz")
        print(f"resumed at round {round_no}, {steps} steps, {replay.size} samples", flush=True)
    else:
        emit({"event": "start", "args": vars(a), "net": net.describe()})
        if a.teacher:
            from .pretrain import teacher_samples
            teach = teacher_samples(core, a.teacher)
            buf = Replay(len(teach), (PLANES, core.size, core.size), core.move_count)
            buf.add(teach)
            t0 = time.time()
            for s in range(a.pretrain_steps):
                l = train_step(net, opt, buf.sample(a.batch, rng, sym), a.device)
                if s % 200 == 0 or s == a.pretrain_steps - 1:
                    emit({"event": "pretrain", "step": s, "samples": len(teach), **l})
            emit({"event": "pretrained", "seconds": time.time() - t0})
        save(out / "best.pt", net, opt, 0, 0, net_cfg)

    pool = mp.get_context("spawn").Pool(a.workers) if a.workers > 1 else None
    deadline = time.time() + a.hours * 3600
    try:
        while time.time() < deadline and (a.rounds == 0 or round_no < a.rounds):
            round_no += 1
            t0 = time.time()
            samples, records = selfplay_round(pool, net, net_cfg, sp_cfg, a.games, a.workers,
                                              a.seed * 100_000 + round_no, a.turn_limit, a.device, a.worker_device)
            t_play = time.time() - t0
            replay.add(samples)
            n_steps = max(1, round(a.reuse * len(samples) / a.batch))
            t1 = time.time()
            agg: dict[str, float] = {}
            for _ in range(n_steps):
                l = train_step(net, opt, replay.sample(a.batch, rng, sym), a.device)
                for k, v in l.items():
                    agg[k] = agg.get(k, 0.0) + v / n_steps
            steps += n_steps
            decided = [r for r in records if r.winner >= 0]
            reasons: dict[str, int] = {}
            from .game import REASONS
            for r in records:
                reasons[REASONS[r.reason]] = reasons.get(REASONS[r.reason], 0) + 1
            emit({
                "event": "round", "round": round_no, "steps": steps, "samples": len(samples), "replay": replay.size,
                "selfplaySeconds": round(t_play, 1), "learnSeconds": round(time.time() - t1, 1),
                "turns": float(np.mean([r.turns for r in records])),
                "firstPlayerScore": (sum(r.winner == r.first for r in decided) + (len(records) - len(decided)) / 2) / len(records),
                "reasons": reasons, **{f"loss_{k}": round(v, 4) for k, v in agg.items()},
            })
            save(latest, net, opt, round_no, steps, net_cfg)
            if a.eval_every and round_no % a.eval_every == 0:
                evaluate_and_promote(out, core, net, net_cfg, opt, round_no, steps, a, emit)
                replay.save(out / "replay.npz")
    finally:
        if pool:
            pool.close()
            pool.join()
        replay.save(out / "replay.npz")
        log.close()


def evaluate_and_promote(out, core, net, net_cfg, opt, round_no, steps, a, emit):
    net.eval()
    best = load_net(out / "best.pt", core, a.device)
    me = NetPlayer(NetEvaluator(core, net, a.device), a.eval_sims, name=f"round{round_no}")
    them = NetPlayer(NetEvaluator(core, best, a.device), a.eval_sims, name="best")
    t0 = time.time()
    vs_best = match(core, me, them, a.eval_games, seed=round_no)
    entry = {"event": "eval", "round": round_no, "vsBest": vs_best.to_json()}
    if vs_best.score >= 0.55:
        save(out / "best.pt", net, opt, round_no, steps, net_cfg)
        save(out / f"best-{round_no:04d}.pt", net, opt, round_no, steps, net_cfg)
        entry["promoted"] = True
    if a.yardstick:
        bot = BotPlayer(a.yardstick)
        try:
            entry["vsYardstick"] = match(core, me, bot, a.eval_games, seed=10_000 + round_no).to_json()
        finally:
            bot.close()
    entry["seconds"] = round(time.time() - t0, 1)
    emit(entry)


def save(path, net, opt, round_no, steps, net_cfg):
    tmp = Path(str(path) + ".tmp")
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "round": round_no, "steps": steps,
                "config": asdict(net_cfg)}, tmp)
    os.replace(tmp, path)


def load_net(path, core, device="cpu") -> Net:
    ck = torch.load(path, map_location=device, weights_only=False)
    net = Net(core, NetConfig(**ck["config"])).to(device)
    net.load_state_dict(ck["net"])
    return net.eval()


if __name__ == "__main__":
    main()
