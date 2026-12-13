"""The rules of Yule Jostle, mirroring src/core.ts function for function.

The board tables (neighbours, rows, bell levels) are exported from the
TypeScript core (`node scripts/export-traces.ts --tables`), so both languages
play on exactly the same tree. tests/test_traces.py replays games recorded by
the TypeScript core and checks every legal-move list and every position.

Move codes, with n = size * size squares:
    0 .. n-1      place a snowball on square s
    n .. 2n-1     place a snowman
    2n .. 3n-1    hang a bell
    3n .. 4n-1    gather the piece on square s
    4n + w        build line window w
"""
from __future__ import annotations

import json
from pathlib import Path

SNOWBALL, SNOWMAN, BELL = 0, 1, 2
HANG, PLACE, CHOOSE, OVER = 0, 1, 2, 3
REASONS = ("parade", "family", "jingle", "turnLimit", "snowedIn")
PARADE, FAMILY, JINGLE, TURN_LIMIT, SNOWED_IN = range(5)
# Counter offsets after the board: supply (+ owner * 2 + kind), bells in hand (+ owner), bells captured (+ owner).
SUPPLY, IN_HAND, CAPTURED = 0, 4, 6

STANDARD = Path(__file__).with_name("standard.json")


def code(owner: int, kind: int) -> int:
    return 1 + owner * 3 + kind


def owner_of(piece: int) -> int:
    return (piece - 1) // 3


def kind_of(piece: int) -> int:
    return (piece - 1) % 3


class Core:
    """A ruleset's fixed tables, as exported by scripts/export-traces.ts."""

    def __init__(self, t: dict):
        self.config = t["config"]
        self.size: int = t["size"]
        self.n: int = t["n"]
        self.squares: tuple[int, ...] = tuple(t["squares"])
        self.levels: tuple[int, ...] = tuple(t["levels"])
        self.max_level: int = t["maxLevel"]
        self.neighbour: tuple[int, ...] = tuple(t["neighbour"])
        self.beyond: tuple[int, ...] = tuple(t["beyond"])
        self.line_length: int = t["lineLength"]
        L = self.line_length
        flat = t["windows"]
        self.window_count: int = t["windowCount"]
        self.windows: tuple[tuple[int, ...], ...] = tuple(
            tuple(flat[w * L : (w + 1) * L]) for w in range(self.window_count)
        )
        self.hang_levels: tuple[tuple[int, ...], ...] = tuple(tuple(level) for level in t["hangLevels"])
        self.move_count: int = t["moveCount"]
        self.bells: int = self.config["bells"]
        self.pieces: int = self.config["pieces"]
        self.turn_limit: int = self.config["turnLimit"]
        # For each square: (from, to) for the 8 directions that have a neighbour, in direction order.
        self.pushes: tuple[tuple[tuple[int, int], ...], ...] = tuple(
            tuple(
                (self.neighbour[s * 8 + d], self.beyond[s * 8 + d])
                for d in range(8)
                if self.neighbour[s * 8 + d] >= 0
            )
            for s in range(self.n)
        )

    @classmethod
    def load(cls, path: str | Path = STANDARD, **overrides) -> "Core":
        t = json.loads(Path(path).read_text())
        if overrides:
            t = {**t, "config": {**t["config"], **overrides}}
        return cls(t)


class Pos:
    """A position: the board followed by eight counters, whose turn, and the phase."""

    __slots__ = ("cells", "turn", "turn_number", "phase", "winner", "reason", "options")

    def __init__(self, cells: bytearray, turn: int, turn_number: int, phase: int,
                 winner: int = -1, reason: int = -1, options: list[int] | None = None):
        self.cells = cells
        self.turn = turn
        self.turn_number = turn_number
        self.phase = phase
        self.winner = winner
        self.reason = reason
        self.options = options if options is not None else []

    def copy(self) -> "Pos":
        return Pos(bytearray(self.cells), self.turn, self.turn_number, self.phase, self.winner, self.reason, [])

    def key(self) -> tuple:
        return (bytes(self.cells), self.turn, self.turn_number, self.phase, self.winner, self.reason, tuple(self.options))

    @classmethod
    def from_json(cls, j: dict) -> "Pos":
        return cls(bytearray(j["cells"]), j["turn"], j["turnNumber"], j["phase"], j["winner"], j["reason"], list(j["options"]))

    def to_json(self) -> dict:
        return {
            "cells": list(self.cells), "turn": self.turn, "turnNumber": self.turn_number, "phase": self.phase,
            "winner": self.winner, "reason": self.reason, "options": list(self.options),
        }


def new_game(core: Core, first: int = 0) -> Pos:
    """Mirrors createGame: full supplies of snowballs, every bell in hand, then the first player's turn begins."""
    n = core.n
    cells = bytearray(n + 8)
    for owner in (0, 1):
        cells[n + SUPPLY + owner * 2 + SNOWBALL] = core.pieces
        cells[n + IN_HAND + owner] = core.bells
    pos = Pos(cells, first, 0, PLACE)
    _begin_turn(core, pos)
    return pos


def legal_codes(core: Core, pos: Pos) -> list[int]:
    n = core.n
    if pos.phase == HANG:
        return [2 * n + s for s in pos.options]
    if pos.phase == CHOOSE:
        return list(pos.options)
    if pos.phase == PLACE:
        cells = pos.cells
        base = n + SUPPLY + pos.turn * 2
        balls = cells[base] > 0
        men = cells[base + 1] > 0
        moves: list[int] = []
        for s in core.squares:
            if cells[s]:
                continue
            if balls:
                moves.append(s)
            if men:
                moves.append(n + s)
        return moves
    return []


def play(core: Core, pos: Pos, m: int) -> Pos:
    """The position after move m, which must be legal. The input is not modified."""
    n = core.n
    nxt = pos.copy()
    cells = nxt.cells
    me = pos.turn
    if m < 2 * n:
        kind = SNOWBALL if m < n else SNOWMAN
        at = m if m < n else m - n
        cells[n + SUPPLY + me * 2 + kind] -= 1
        cells[at] = code(me, kind)
        _jostle(core, nxt, at, kind)
        _end_of_placement(core, nxt)
    elif m < 3 * n:
        cells[m - 2 * n] = code(me, BELL)
        cells[n + IN_HAND + me] -= 1
        nxt.phase = PLACE
    elif m < 4 * n:
        cells[m - 3 * n] = 0
        cells[n + SUPPLY + me * 2 + SNOWMAN] += 1
        _end_turn(core, nxt)
    else:
        _build(core, nxt, m - 4 * n)
    return nxt


def _jostle(core: Core, pos: Pos, at: int, pusher_kind: int) -> None:
    n = core.n
    levels = core.levels
    cells = pos.cells
    mover = pos.turn
    for frm, to in core.pushes[at]:
        target = cells[frm]
        if target == 0:
            continue
        kind = (target - 1) % 3
        if pusher_kind == SNOWBALL and kind == SNOWMAN:
            continue
        owner = (target - 1) // 3
        if to < 0:
            cells[frm] = 0
            if kind == BELL:
                if owner != mover:
                    cells[n + CAPTURED + mover] += 1
                else:
                    cells[n + IN_HAND + owner] += 1
            else:
                cells[n + SUPPLY + owner * 2 + kind] += 1
            continue
        if kind == BELL and levels[to] < levels[frm]:
            continue
        occupant = cells[to]
        if occupant == 0:
            cells[to] = target
            cells[frm] = 0
        elif kind == SNOWMAN and (occupant - 1) % 3 == BELL:
            cells[frm] = 0
            cells[to] = 0
            cells[n + SUPPLY + owner * 2 + SNOWMAN] += 1
            bell_owner = (occupant - 1) // 3
            if bell_owner != owner:
                cells[n + CAPTURED + owner] += 1
            else:
                cells[n + IN_HAND + bell_owner] += 1


def _end_of_placement(core: Core, pos: Pos) -> None:
    n = core.n
    cells = pos.cells
    me = pos.turn
    opp = 1 - me
    bells = core.bells > 0
    if bells and cells[n + CAPTURED + me] >= core.bells:
        return _win(pos, me, JINGLE)
    ball = code(me, SNOWBALL)
    man = code(me, SNOWMAN)
    rows: list[int] = []
    parade = False
    for w, window in enumerate(core.windows):
        mine = True
        has_ball = False
        for s in window:
            c = cells[s]
            if c == ball:
                has_ball = True
            elif c != man:
                mine = False
                break
        if not mine:
            continue
        if not has_ball:
            parade = True
            break
        rows.append(4 * n + w)
    if parade:
        return _win(pos, me, PARADE)
    men = 0
    for s in core.squares:
        if cells[s] == man:
            men += 1
    if men >= core.pieces:
        return _win(pos, me, FAMILY)
    if bells and cells[n + CAPTURED + opp] >= core.bells:
        return _win(pos, opp, JINGLE)

    pieces: list[int] = []
    if cells[n + SUPPLY + me * 2] + cells[n + SUPPLY + me * 2 + 1] == 0:
        pieces = [3 * n + s for s in range(n) if cells[s] == ball or cells[s] == man]
    if not rows and not pieces:
        return _end_turn(core, pos)
    if len(rows) == 1 and not pieces:
        return _build(core, pos, rows[0] - 4 * n)
    if not rows and len(pieces) == 1:
        cells[pieces[0] - 3 * n] = 0
        cells[n + SUPPLY + me * 2 + SNOWMAN] += 1
        return _end_turn(core, pos)
    pos.phase = CHOOSE
    pos.options = rows + pieces


def _build(core: Core, pos: Pos, w: int) -> None:
    for s in core.windows[w]:
        pos.cells[s] = 0
    pos.cells[core.n + SUPPLY + pos.turn * 2 + SNOWMAN] += core.line_length
    _end_turn(core, pos)


def _end_turn(core: Core, pos: Pos) -> None:
    pos.turn_number += 1
    pos.turn = 1 - pos.turn
    pos.options = []
    if core.turn_limit > 0 and pos.turn_number >= core.turn_limit:
        return _draw(pos, TURN_LIMIT)
    _begin_turn(core, pos)
    if pos.phase == PLACE and not _can_place(core, pos):
        _draw(pos, SNOWED_IN)


def _begin_turn(core: Core, pos: Pos) -> None:
    n = core.n
    cells = pos.cells
    me = pos.turn
    pos.phase = PLACE
    if core.bells <= 0 or cells[n + IN_HAND + me] <= 0:
        return
    bell = code(me, BELL)
    for s in core.squares:
        if cells[s] == bell:
            return
    for level in core.hang_levels:
        options = [s for s in level if cells[s] == 0]
        if options:
            pos.phase = HANG
            pos.options = options
            return


def _can_place(core: Core, pos: Pos) -> bool:
    n = core.n
    cells = pos.cells
    if cells[n + SUPPLY + pos.turn * 2] + cells[n + SUPPLY + pos.turn * 2 + 1] == 0:
        return False
    return any(cells[s] == 0 for s in core.squares)


def _win(pos: Pos, winner: int, reason: int) -> None:
    pos.turn_number += 1
    pos.phase = OVER
    pos.winner = winner
    pos.reason = reason
    pos.options = []


def _draw(pos: Pos, reason: int) -> None:
    pos.phase = OVER
    pos.winner = -1
    pos.reason = reason
    pos.options = []
