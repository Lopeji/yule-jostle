"""Replay games recorded by the TypeScript core and require the same game, step by step.

Make the traces first:  node scripts/export-traces.ts --games 1000
"""
import gzip
import json
import os
from pathlib import Path

import pytest

from yule.game import Core, Pos, STANDARD, legal_codes, new_game, play

TRACES = Path(os.environ.get("YULE_TRACES", Path(__file__).parents[1] / "traces.jsonl.gz"))


def records():
    if not TRACES.exists():
        pytest.skip(f"no traces at {TRACES}: run node scripts/export-traces.ts")
    with gzip.open(TRACES, "rt") as f:
        for line in f:
            yield json.loads(line)


def test_python_plays_the_same_game_as_typescript():
    cores: dict[str, Core] = {}
    games = steps = 0
    for r in records():
        if r["type"] == "core":
            cores[r["ruleset"]] = Core(r)
            continue
        core = cores[r["ruleset"]]
        start = Pos.from_json(r["start"])
        assert new_game(core, start.turn).to_json() == r["start"]
        pos = start
        for legal, move, after in r["steps"]:
            assert legal_codes(core, pos) == legal, f"game {games}, step {steps}"
            pos = play(core, pos, move)
            assert pos.to_json() == after, f"game {games}, move {move}"
            steps += 1
        games += 1
    assert games > 0
    print(f"{games} games, {steps} moves identical")


def test_committed_tables_match_the_typescript_core():
    committed = json.loads(STANDARD.read_text())
    for r in records():
        if r["type"] == "core" and r["ruleset"] == "standard":
            same = {k: v for k, v in r.items() if k not in ("type", "ruleset", "config")}
            assert {k: committed[k] for k in same} == same
            config = {**r["config"], "turnLimit": committed["config"]["turnLimit"]}
            assert committed["config"] == config
            return
    pytest.fail("no standard ruleset in the traces")
