import { geometryFor, isPiece, toIndex } from './board.ts';
import { makeConfig } from './config.ts';
import { PLAYERS, opponent, startOfTurn } from './engine.ts';
import type { Cell, Config, GameState, Player, PlayerState, Supply } from './types.ts';

const PIECES: Readonly<Record<string, Cell>> = Object.freeze({
  o: Object.freeze({ owner: 'frost', kind: 'snowball' }),
  O: Object.freeze({ owner: 'frost', kind: 'snowman' }),
  f: Object.freeze({ owner: 'frost', kind: 'bell' }),
  x: Object.freeze({ owner: 'holly', kind: 'snowball' }),
  X: Object.freeze({ owner: 'holly', kind: 'snowman' }),
  h: Object.freeze({ owner: 'holly', kind: 'bell' }),
});

/** `o`/`O`/`f`: Frost's snowball, snowman and bell. `x`/`X`/`h`: Holly's. */
export function cellGlyph(cell: Cell): string {
  if (cell === null) return '.';
  const glyphs = cell.owner === 'frost' ? 'oOf' : 'xXh';
  return glyphs[cell.kind === 'snowball' ? 0 : cell.kind === 'snowman' ? 1 : 2];
}

/**
 * The board as diagram rows, top rank first: `-` off the tree, `.` an empty
 * tree square, otherwise a piece glyph (see cellGlyph). fromDiagram reads it back.
 */
export function toDiagram(state: GameState): string[] {
  const { size, levels } = geometryFor(state.config);
  const rows: string[] = [];
  for (let row = size - 1; row >= 0; row--) {
    const glyphs: string[] = [];
    for (let col = 0; col < size; col++) {
      const i = toIndex(row, col, size);
      glyphs.push(levels[i] === 0 ? '-' : cellGlyph(state.board[i]));
    }
    rows.push(glyphs.join(' '));
  }
  return rows;
}

export interface DiagramOptions {
  config?: Partial<Config>;
  turn?: Player;
  turnNumber?: number;
  /** Defaults to whatever keeps each player's pieces in play at config.pieces, all snowballs. */
  supply?: Partial<Record<Player, Partial<Supply>>>;
  /** Opposing bells each player has captured. Default 0. */
  captured?: Partial<Record<Player, number>>;
}

/**
 * Build a position from a diagram in the toDiagram format (an empty square may
 * also be written as its level digit). The diagram must match the layout. The
 * position starts at the beginning of `turn`'s turn, so that player hangs a
 * bell first if none of theirs is on the tree.
 */
export function fromDiagram(diagram: string | readonly string[], options: DiagramOptions = {}): GameState {
  const config = makeConfig(options.config);
  const { size, levels } = geometryFor(config);
  const rows = (typeof diagram === 'string' ? diagram.split('\n') : [...diagram])
    .map((row) => row.trim())
    .filter((row) => row.length > 0);
  if (rows.length !== size) throw new RangeError(`The diagram has ${rows.length} rows; the layout has ${size}`);

  const board = new Array<Cell>(size * size).fill(null);
  rows.forEach((text, r) => {
    const glyphs = text.split(/\s+/);
    if (glyphs.length !== size) {
      throw new RangeError(`Diagram row ${r + 1} has ${glyphs.length} squares; expected ${size}`);
    }
    glyphs.forEach((glyph, col) => {
      const i = toIndex(size - 1 - r, col, size);
      const offTree = levels[i] === 0;
      if (glyph === '-' || offTree) {
        if (glyph !== '-' || !offTree) {
          throw new RangeError(`Diagram row ${r + 1}, square ${col + 1}: "-" must mark exactly the squares off the tree`);
        }
        return;
      }
      if (glyph === '.' || /^[1-9]$/.test(glyph)) return;
      if (!Object.hasOwn(PIECES, glyph)) throw new RangeError(`Unknown diagram glyph "${glyph}"`);
      board[i] = PIECES[glyph];
    });
  });

  const players = {} as Record<Player, PlayerState>;
  for (const player of PLAYERS) {
    let onTree = 0;
    let bellsOnTree = 0;
    for (const cell of board) {
      if (!isPiece(cell) || cell.owner !== player) continue;
      if (cell.kind === 'bell') bellsOnTree++;
      else onTree++;
    }
    if (bellsOnTree > 1) throw new RangeError(`${player} has more than one bell on the tree`);
    const lost = options.captured?.[opponent(player)] ?? 0;
    players[player] = {
      supply: {
        snowball: options.supply?.[player]?.snowball ?? Math.max(0, config.pieces - onTree),
        snowman: options.supply?.[player]?.snowman ?? 0,
      },
      bells: Math.max(0, config.bells - bellsOnTree - lost),
      captured: options.captured?.[player] ?? 0,
    };
  }

  return startOfTurn({
    config,
    board,
    players,
    turn: options.turn ?? 'frost',
    turnNumber: options.turnNumber ?? 0,
    phase: { kind: 'place' },
  });
}
