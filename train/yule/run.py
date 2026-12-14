"""The training run: self-play, train, check strength, repeat. Resumes from its output folder.

    python -m yule.run --config configs/smoke.json --out runs/smoke

Each iteration:
1. workers play `games_per_iteration` self-play games with the current network;
2. the samples go into the replay buffer;
3. the network trains for `steps_per_iteration` batches;
4. a checkpoint and a log line are written; every `eval_every` iterations the
   network plays the alpha-beta engine (through Node) for a fixed yardstick.
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch

from .game import Core
from .learn import ReplayBuffer, TrainConfig, make_evaluator, train_steps
from .mcts import SearchConfig
from .net import Net, NetConfig
from .selfplay import GameStats, Samples, SelfPlayConfig, play_games
from .symmetry import Symmetries


@dataclass
class RunConfig:
    iterations: int = 100
    max_hours: float = 0  # stop after this long (0: no limit); the run resumes where it stopped
    games_per_iteration: int = 64
    steps_per_iteration: int = 50
    buffer: int = 250_000
    workers: int = 0  # 0: self-play in this process
    concurrent_per_worker: int = 64
    device: str = "cpu"  # where training runs
    selfplay_device: str = "cpu"
    torch_threads: int = 0  # 0: leave PyTorch's default
    turn_limit: int = 200
    checkpoint_every: int = 10
    eval_every: int = 0  # 0: never
    eval_games: int = 40
    eval_opponent: str = "minimax:2"
    eval_simulations: int = 64
    teacher: str = ""  # head-start games (scripts/teacher-games.ts) to pre-train on
    teacher_steps: int = 0
    seed: int = 1


@dataclass
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    net: NetConfig = field(default_factory=NetConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @staticmethod
    def load(path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text())

        def build(cls, d):
            known = {f.name for f in fields(cls)}
            unknown = set(d) - known
            if unknown:
                raise ValueError(f"unknown {cls.__name__} settings: {sorted(unknown)}")
            return cls(**d)

        cfg = Config(
            run=build(RunConfig, raw.get("run", {})),
            net=build(NetConfig, raw.get("net", {})),
            search=build(SearchConfig, raw.get("search", {})),
            selfplay=build(SelfPlayConfig, {k: v for k, v in raw.get("selfplay", {}).items()}),
            train=build(TrainConfig, raw.get("train", {})),
        )
        cfg.selfplay.search = cfg.search
        return cfg


# ---------------------------------------------------------------------------
# Self-play workers.

_worker: dict = {}


def _init_worker(threads: int) -> None:
    torch.set_num_threads(max(threads, 1))


def _selfplay_task(args) -> tuple[Samples, GameStats]:
    weights, net_cfg, sp_cfg, turn_limit, device, seed = args
    core = Core.load(turnLimit=turn_limit)
    key = (net_cfg.channels, net_cfg.blocks, device)
    if _worker.get("key") != key:
        _worker["net"] = Net(core, net_cfg).to(device).eval()
        _worker["key"] = key
    net = _worker["net"]
    net.load_state_dict(torch.load(io.BytesIO(weights), map_location=device))
    return play_games(core, make_evaluator(net, core, device), sp_cfg, np.random.default_rng(seed))


def _weights(net: Net) -> bytes:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, buf)
    return buf.getvalue()


def self_play(pool, net: Net, cfg: Config, core: Core, iteration: int) -> tuple[Samples, GameStats]:
    r = cfg.run
    weights = _weights(net)
    workers = max(r.workers, 1)
    shares = [r.games_per_iteration // workers + (1 if i < r.games_per_iteration % workers else 0) for i in range(workers)]
    tasks = []
    for i, games in enumerate(shares):
        if games == 0:
            continue
        sp = SelfPlayConfig(**{**asdict(cfg.selfplay), "games": games, "concurrent": min(games, r.concurrent_per_worker)})
        sp.search = cfg.search
        tasks.append((weights, cfg.net, sp, r.turn_limit, r.selfplay_device, r.seed * 1_000_003 + iteration * 1009 + i))
    results = pool.map(_selfplay_task, tasks) if pool is not None else [_selfplay_task(t) for t in tasks]
    stats = GameStats()
    for _, s in results:
        stats.add(s)
    return Samples.concat([s for s, _ in results]), stats


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iterations", type=int, help="override run.iterations")
    ap.add_argument("--hours", type=float, help="override run.max_hours")
    ap.add_argument("--no-teacher", action="store_true", help="skip pre-training on head-start games")
    ap.add_argument("--workers", type=int, help="override run.workers")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    if args.iterations is not None:
        cfg.run.iterations = args.iterations
    if args.hours is not None:
        cfg.run.max_hours = args.hours
    if args.workers is not None:
        cfg.run.workers = args.workers
    if args.no_teacher:
        cfg.run.teacher = ""
    r = cfg.run
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if r.torch_threads:
        torch.set_num_threads(r.torch_threads)

    core = Core.load(turnLimit=r.turn_limit)
    sym = Symmetries(core)
    net = Net(core, cfg.net).to(r.device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    buffer = ReplayBuffer(core, r.buffer)
    rng = np.random.default_rng(r.seed)
    iteration = 0
    latest = out / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=r.device)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        iteration = ck["iteration"]
        if (out / "buffer.npz").exists():
            buffer.load(out / "buffer.npz")
        log(out, {"event": "resumed", "iteration": iteration, "buffer": len(buffer)})
    else:
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        log(out, {"event": "start", "net": net.describe(), "device": r.device})
        if r.teacher:
            from .teacher import load_teacher_samples

            samples = load_teacher_samples(core, r.teacher)
            buffer.add(samples)
            t = time.perf_counter()
            stats = train_steps(net, opt, buffer, r.teacher_steps, cfg.train, sym, r.device, rng)
            log(out, {"event": "pretrained", "samples": len(samples), "steps": r.teacher_steps,
                      "seconds": round(time.perf_counter() - t, 1), **rounded(stats)})
            save(out, net, opt, 0, cfg, buffer, keep=True)
            if r.eval_every:
                evaluate_strength(out, net, cfg, core, 0)

    pool = None
    if r.workers > 0:
        pool = mp.get_context("spawn").Pool(r.workers, initializer=_init_worker, initargs=(1,))
    began = time.perf_counter()
    try:
        while iteration < r.iterations:
            if r.max_hours and time.perf_counter() - began > r.max_hours * 3600:
                log(out, {"event": "time limit", "iteration": iteration, "hours": r.max_hours})
                break
            iteration += 1
            t0 = time.perf_counter()
            samples, stats = self_play(pool, net, cfg, core, iteration)
            buffer.add(samples)
            t1 = time.perf_counter()
            losses = train_steps(net, opt, buffer, r.steps_per_iteration, cfg.train, sym, r.device, rng) if len(buffer) >= cfg.train.batch else {}
            t2 = time.perf_counter()
            decided = stats.games - stats.draws
            log(out, {
                "event": "iteration", "iteration": iteration, "games": stats.games, "samples": len(samples),
                "buffer": len(buffer), "turns_per_game": round(stats.turns / max(stats.games, 1), 1),
                "first_player_score": round(stats.first_player_wins / max(decided, 1), 3), "reasons": stats.reasons,
                "selfplay_s": round(t1 - t0, 1), "train_s": round(t2 - t1, 1),
                "games_per_s": round(stats.games / (t1 - t0), 3), **rounded(losses),
            })
            keep = iteration % r.checkpoint_every == 0 or iteration == r.iterations
            save(out, net, opt, iteration, cfg, buffer if keep else None, keep=keep)
            if r.eval_every and (iteration % r.eval_every == 0 or iteration == r.iterations):
                evaluate_strength(out, net, cfg, core, iteration)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def evaluate_strength(out: Path, net: Net, cfg: Config, core: Core, iteration: int) -> None:
    from .opponent import arena

    r = cfg.run
    t = time.perf_counter()
    search = SearchConfig(**{**asdict(cfg.search), "simulations": r.eval_simulations, "gumbel": False})
    eval_net = Net(core, cfg.net).to(r.selfplay_device).eval()
    eval_net.load_state_dict(net.state_dict())
    res = arena(core, make_evaluator(eval_net, core, r.selfplay_device), search, r.eval_opponent, r.eval_games, seed=r.seed)
    log(out, {"event": "eval", "iteration": iteration, "opponent": r.eval_opponent, "simulations": r.eval_simulations,
              **res, "seconds": round(time.perf_counter() - t, 1)})


def rounded(d: dict) -> dict:
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}


def save(out: Path, net: Net, opt, iteration: int, cfg: Config, buffer: ReplayBuffer | None, keep: bool) -> None:
    ck = {"net": net.state_dict(), "opt": opt.state_dict(), "iteration": iteration, "net_config": asdict(cfg.net)}
    tmp = out / "latest.pt.tmp"
    torch.save(ck, tmp)
    tmp.replace(out / "latest.pt")
    if keep:
        torch.save({"net": net.state_dict(), "iteration": iteration, "net_config": asdict(cfg.net)}, out / f"net-{iteration:05d}.pt")
    if buffer is not None:
        tmpb = out / "buffer.tmp.npz"
        buffer.save(tmpb)
        tmpb.replace(out / "buffer.npz")


def log(out: Path, entry: dict) -> None:
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
    line = json.dumps(entry)
    print(line, flush=True)
    with open(out / "log.jsonl", "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
