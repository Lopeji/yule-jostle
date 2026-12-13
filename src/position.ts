import { isPiece, squareName, toIndex } from './board.ts';
import { makeConfig } from './config.ts';
import { PLAYERS } from './engine.ts';
import type { Cell, Config, GameState, Player, Supply } from './types.ts';

const GLYPHS: Readonly<Record<string, Cell>> = Object.freeze({
  '.': null,
  '^': 'tree',
  o: Object.freeze({ owner: 'frost', kind: 'snowball' }),
  O: Object.freeze({ owner: 'frost', kind: 'snowman' }),
  x: Object.freeze({ owner: 'holly', kind: 'snowball' }),
  X: Object.freeze({ owner: 'holly', kind: 'snowman' }),
});

export function cellGlyph(cell: Cell): string {
  if (cell === null) return '.';
  if (cell === 'tree') return '^';
  const glyph = cell.owner === 'frost' ? 'o' : 'x';
  return cell.kind === 'snowman' ? glyph.toUpperCase() : glyph;
}

/** The board as diagram rows, top rank first: the format fromDiagram reads. */
export function toDiagram(state: GameState): string[] {
  const { size } = state.config;
  const rows: string[] = [];
  for (let row = size - 1; row >= 0; row--) {
    const glyphs: string[] = [];
    for (let col = 0; col < size; col++) glyphs.push(cellGlyph(state.board[toIndex(row, col, size)]));
    rows.push(glyphs.join(' '));
  }
  return rows;
}

export interface DiagramOptions {
  /** Settings other than size and trees, which come from the diagram. */
  config?: Partial<Omit<Config, 'size' | 'trees'>>;
  turn?: Player;
  turnNumber?: number;
  /** Snowmen built so far. Defaults to the number of that player's snowmen on the board. */
  built?: Partial<Record<Player, number>>;
  /** Defaults to whatever keeps the piece counts consistent with the config. */
  supply?: Partial<Record<Player, Partial<Supply>>>;
}

/**
 * Build a position from a diagram, top rank first, squares separated by spaces:
 * `.` empty, `^` tree, `o`/`O` Frost snowball/snowman, `x`/`X` Holly snowball/snowman.
 */
export function fromDiagram(diagram: string | readonly string[], options: DiagramOptions = {}): GameState {
  const rows = (typeof diagram === 'string' ? diagram.split('\n') : [...diagram])
    .map((row) => row.trim())
    .filter((row) => row.length > 0);
  const size = rows.length;
  const board = new Array<Cell>(size * size).fill(null);
  const trees: string[] = [];

  rows.forEach((text, r) => {
    const glyphs = text.split(/\s+/);
    if (glyphs.length !== size) {
      throw new RangeError(`Diagram row ${r + 1} has ${glyphs.length} squares; expected ${size}`);
    }
    const row = size - 1 - r;
    glyphs.forEach((glyph, col) => {
      if (!Object.hasOwn(GLYPHS, glyph)) throw new RangeError(`Unknown diagram glyph "${glyph}"`);
      const i = toIndex(row, col, size);
      board[i] = GLYPHS[glyph];
      if (glyph === '^') trees.push(squareName(i, size));
    });
  });

  const config = makeConfig({ ...options.config, size, trees });
  const supply = {} as Record<Player, Supply>;
  const built = {} as Record<Player, number>;
  for (const player of PLAYERS) {
    let snowballs = 0;
    let snowmen = 0;
    for (const cell of board) {
      if (!isPiece(cell) || cell.owner !== player) continue;
      if (cell.kind === 'snowball') snowballs++;
      else snowmen++;
    }
    built[player] = options.built?.[player] ?? snowmen;
    supply[player] = {
      snowball: options.supply?.[player]?.snowball
        ?? Math.max(0, config.snowballs - snowballs - config.lineLength * built[player]),
      snowman: options.supply?.[player]?.snowman ?? Math.max(0, built[player] - snowmen),
    };
  }

  return {
    config,
    board,
    supply,
    built,
    turn: options.turn ?? 'frost',
    turnNumber: options.turnNumber ?? 0,
    phase: { kind: 'place' },
  };
}
