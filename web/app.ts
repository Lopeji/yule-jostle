/**
 * The Yule Jostle page: board, controls, game flow against the computer (or
 * pass and play), undo, saving, and the evaluation bar.
 */
import {
  applyMove,
  createGame,
  describeEvent,
  findRows,
  formatMove,
  geometryFor,
  legalMoves,
  opponent,
  resultText,
  squareName,
} from '../src/index.ts';
import type { Analysis, GameState, Move, MoveResult, Placeable, Player } from '../src/index.ts';
import { icon, installArt } from './art.ts';
import { createBoardView, overlayHelpers } from './boardview.ts';
import type { BoardView } from './boardview.ts';
import type { EvalBar, Level } from './contracts.ts';
import { createEngine } from './engine-client.ts';
import { createEvalBar } from './evalbar.ts';

// --- Types and constants ------------------------------------------------------

type Mode = 'computer' | 'two';

interface Settings {
  mode: Mode;
  /** The human's side against the computer. */
  human: Player;
  /** Who moves first in a new game. */
  first: Player;
  level: Level;
  showBest: boolean;
}

/** What the last placement did, for the faint "last move" marks. */
interface Marks {
  at: number;
  pushes: [number, number][];
}

/** One step of the game: the state after `move`, played by `by` in turn `turn`. The first entry has no move. */
interface Entry {
  state: GameState;
  move: Move | null;
  by: Player | null;
  turn: number;
  lines: string[];
  marks: Marks | null;
}

interface Saved {
  history: Entry[];
  settings: Settings;
}

interface Hot {
  data?: unknown;
  ready?: (start: (data: unknown) => void) => void;
  snapshot?: (get: () => unknown) => void;
}

const STORAGE_KEY = 'yule-jostle/v1';
const NAMES: Record<Player, string> = { frost: 'Frost', holly: 'Holly' };
const DEFAULT_SETTINGS: Readonly<Settings> = { mode: 'computer', human: 'frost', first: 'frost', level: 'medium', showBest: false };
/** Pause before and between the computer's moves, so each one can be seen. */
const COMPUTER_PAUSE = 300;
const ANALYSE_MS = 1500;

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));
const isPlayer = (v: unknown): v is Player => v === 'frost' || v === 'holly';
const isLevel = (v: unknown): v is Level => v === 'easy' || v === 'medium' || v === 'hard' || v === 'master';

function byId<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing #${id}`);
  return node as T;
}

function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c] ?? c);
}

function plural(n: number, one: string, many: string): string {
  return `${n} ${n === 1 ? one : many}`;
}

// --- Game state ---------------------------------------------------------------

const engine = createEngine();
const hot = (window as unknown as { claude?: { hot?: Hot } }).claude?.hot;

let settings: Settings = { ...DEFAULT_SETTINGS };
let history: Entry[] = [];
let saved: Saved = { history, settings };
/** Bumped by New game, Undo and Switch sides, so late computer moves are dropped. */
let gen = 0;
let thinking = false;
let analysis: { state: GameState; result: Analysis } | null = null;
let analysisToken = 0;

// UI state that is never saved.
let selectedKind: Placeable = 'snowball';
let hoverSq: number | null = null;
let cursorSq: number | null = null;
let keyboardMode = false;
let boardFocused = false;
let touchPending: number | null = null;
let lastPointer = 'mouse';
let chooseActive: Move | null = null;
let choicesFor: GameState | null = null;
let previewText = '';
let notice = '';
let noticeTimer = 0;
let started = false;

let view: BoardView;
let helpers: ReturnType<typeof overlayHelpers>;
let bar: EvalBar;

hot?.snapshot?.(() => saved);

const current = (): GameState => history[history.length - 1].state;
const isOver = (s: GameState = current()) => s.phase.kind === 'over';
const isComputer = (player: Player) => settings.mode === 'computer' && player !== settings.human;
const canAct = () => !thinking && !isOver() && !isComputer(current().turn);
const orientation = (): Player => (settings.mode === 'computer' ? settings.human : 'frost');
const sizeOf = (s: GameState) => geometryFor(s.config).size;
const sq = (i: number) => squareName(i, sizeOf(current()));

function freshEntry(): Entry {
  return { state: createGame({}, settings.first), move: null, by: null, turn: 0, lines: [], marks: null };
}

function entryFor(before: GameState, move: Move, result: MoveResult): Entry {
  const size = sizeOf(before);
  const lines = result.events.map((e) => describeEvent(e, size)).filter((line) => line !== '');
  if (isOver(result.state)) lines.push(resultText(result.state));
  let marks: Marks | null = null;
  const placed = result.events.find((e) => e.type === 'placed');
  if (placed && placed.type === 'placed') {
    const pushes: [number, number][] = [];
    for (const e of result.events) if (e.type === 'pushed') pushes.push([e.from, e.to]);
    marks = { at: placed.at, pushes };
  }
  return { state: result.state, move, by: before.turn, turn: before.turnNumber + 1, lines, marks };
}

// --- Saving ---------------------------------------------------------------------

function save(): void {
  saved = { history, settings };
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(saved));
  } catch {
    // Storage may be unavailable in a sandboxed frame; the game still works.
  }
}

function readStorage(): unknown {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function parseSettings(raw: unknown): Settings {
  const s = (raw && typeof raw === 'object' ? raw : {}) as Partial<Record<keyof Settings, unknown>>;
  return {
    mode: s.mode === 'two' ? 'two' : 'computer',
    human: isPlayer(s.human) ? s.human : DEFAULT_SETTINGS.human,
    first: isPlayer(s.first) ? s.first : DEFAULT_SETTINGS.first,
    level: isLevel(s.level) ? s.level : DEFAULT_SETTINGS.level,
    showBest: s.showBest === true,
  };
}

function parseMarks(raw: unknown): Marks | null {
  if (!raw || typeof raw !== 'object') return null;
  const m = raw as Partial<Marks>;
  if (typeof m.at !== 'number' || !Array.isArray(m.pushes)) return null;
  const pushes = m.pushes.filter(
    (p): p is [number, number] => Array.isArray(p) && p.length === 2 && typeof p[0] === 'number' && typeof p[1] === 'number',
  );
  return { at: m.at, pushes };
}

function parseSaved(data: unknown): Saved | null {
  try {
    if (!data || typeof data !== 'object') return null;
    const d = data as { history?: unknown; settings?: unknown };
    if (!Array.isArray(d.history) || d.history.length === 0) return null;
    const restored: Entry[] = [];
    for (const raw of d.history) {
      if (!raw || typeof raw !== 'object') return null;
      const e = raw as Partial<Entry>;
      const state = e.state;
      if (!state || typeof state !== 'object' || !Array.isArray(state.board) || !state.players || !state.phase) return null;
      const { size } = geometryFor(state.config);
      if (state.board.length !== size * size || !isPlayer(state.turn)) return null;
      if (!state.players.frost?.supply || !state.players.holly?.supply) return null;
      restored.push({
        state,
        move: e.move && typeof e.move === 'object' ? e.move : null,
        by: isPlayer(e.by) ? e.by : null,
        turn: typeof e.turn === 'number' ? e.turn : 0,
        lines: Array.isArray(e.lines) ? e.lines.filter((l): l is string => typeof l === 'string') : [],
        marks: parseMarks(e.marks),
      });
    }
    legalMoves(restored[restored.length - 1].state); // throws on a malformed phase
    return { history: restored, settings: parseSettings(d.settings) };
  } catch {
    return null;
  }
}

// --- Analysis -------------------------------------------------------------------

function finalAnalysis(s: GameState): Analysis {
  const winner = s.phase.kind === 'over' ? s.phase.winner : null;
  return {
    score: winner === null ? 0 : winner === 'frost' ? 99 : -99,
    win: winner === null ? null : { player: winner, turns: 0 },
    best: null,
    line: [],
    depth: 0,
    nodes: 0,
  };
}

function requestAnalysis(): void {
  const s = current();
  const token = ++analysisToken;
  analysis = null;
  if (isOver(s)) {
    bar.update(finalAnalysis(s));
    return;
  }
  bar.update(null);
  let pending: Promise<Analysis | null>;
  try {
    pending = engine.analyse(s, { timeMs: ANALYSE_MS });
  } catch {
    return;
  }
  pending.then(
    (result) => {
      if (!result || token !== analysisToken || s !== current()) return;
      analysis = { state: s, result };
      bar.update(result);
      if (settings.showBest) updateOverlay();
    },
    () => {
      // Superseded or cancelled.
    },
  );
}

// --- Moves and game flow ------------------------------------------------------------

function availableKind(s: GameState, wanted: Placeable): Placeable {
  const supply = s.players[s.turn].supply;
  if (supply[wanted] > 0) return wanted;
  const other: Placeable = wanted === 'snowball' ? 'snowman' : 'snowball';
  return supply[other] > 0 ? other : wanted;
}

/** Apply a move from either side and show it. Returns false if the engine refused it. */
function commit(move: Move): boolean {
  const before = current();
  let result: MoveResult;
  try {
    result = applyMove(before, move);
  } catch (error) {
    setNotice(error instanceof Error ? error.message : 'That move is not allowed.');
    return false;
  }
  history.push(entryFor(before, move, result));
  chooseActive = null;
  touchPending = null;
  if (move.type === 'place') selectedKind = 'snowball';
  view.setState(result.state, result.events);
  clearNotice();
  renderPanels();
  updateOverlay();
  if (keyboardMode && boardFocused) announceCursor();
  save();
  requestAnalysis();
  return true;
}

function humanMove(move: Move): void {
  if (!canAct()) return;
  if (commit(move)) maybeRunComputer();
}

function maybeRunComputer(): void {
  const s = current();
  if (!thinking && !isOver(s) && isComputer(s.turn)) void runComputer();
}

/** The computer may hang, place and choose in one turn, so keep going until it is the human's turn. */
async function runComputer(): Promise<void> {
  const myGen = gen;
  thinking = true;
  renderPanels();
  updateOverlay();
  try {
    await sleep(COMPUTER_PAUSE);
    while (myGen === gen) {
      const s = current();
      if (isOver(s) || !isComputer(s.turn)) break;
      let move: Move | null = null;
      try {
        move = await engine.bestMove(s, settings.level);
      } catch {
        move = null;
      }
      if (myGen !== gen) return;
      if (!move) {
        setNotice('The computer could not choose a move.');
        break;
      }
      if (!commit(move)) break;
      const next = current();
      if (isOver(next) || !isComputer(next.turn)) break;
      await sleep(COMPUTER_PAUSE);
    }
  } finally {
    if (myGen === gen) {
      thinking = false;
      renderPanels();
      updateOverlay();
    }
  }
}

/** Stop anything in flight: computer moves, analysis, previews. */
function interrupt(): void {
  gen++;
  thinking = false;
  try {
    engine.cancel();
  } catch {
    // Nothing to cancel.
  }
  chooseActive = null;
  touchPending = null;
  choicesFor = null;
  clearNotice();
}

function newGame(): void {
  interrupt();
  history = [freshEntry()];
  selectedKind = 'snowball';
  bar.setOrientation(orientation());
  view.setState(current());
  renderPanels();
  updateOverlay();
  save();
  requestAnalysis();
  maybeRunComputer();
}

/** The history index to go back to: the human's previous decision point. */
function undoTarget(): number | null {
  if (history.length < 2) return null;
  if (settings.mode === 'two') return history.length - 2;
  for (let i = history.length - 2; i >= 0; i--) {
    const s = history[i].state;
    if (!isOver(s) && s.turn === settings.human) return i;
  }
  return null;
}

function undo(): void {
  const target = undoTarget();
  if (target === null) return;
  interrupt();
  history = history.slice(0, target + 1);
  selectedKind = availableKind(current(), 'snowball');
  view.setState(current());
  renderPanels();
  updateOverlay();
  save();
  requestAnalysis();
  maybeRunComputer();
}

function switchSides(): void {
  if (settings.mode !== 'computer') return;
  interrupt();
  settings = { ...settings, human: opponent(settings.human) };
  bar.setOrientation(orientation());
  syncForm();
  renderPanels();
  updateOverlay();
  save();
  requestAnalysis();
  maybeRunComputer();
}

// --- Board interaction ------------------------------------------------------------

function previewSquare(): number | null {
  if (keyboardMode && boardFocused) return cursorSq;
  return hoverSq ?? touchPending;
}

/** In the choose phase, the single option a square stands for, if there is exactly one. */
function chooseOptionAt(s: GameState, at: number | null): Move | null {
  if (at === null || s.phase.kind !== 'choose') return null;
  if (s.phase.pieces.includes(at)) return { type: 'gather', at };
  const rows = s.phase.rows.filter((row) => row.includes(at));
  return rows.length === 1 ? { type: 'build', line: [...rows[0]] } : null;
}

function actOn(at: number, touch: boolean): void {
  if (!canAct()) return;
  const s = current();
  const { phase } = s;
  switch (phase.kind) {
    case 'hang':
      if (phase.options.includes(at)) humanMove({ type: 'hang', at });
      else setNotice('Hang your bell on one of the glowing squares first.');
      break;
    case 'place': {
      if (s.board[at] !== null) {
        setNotice(`${sq(at)} is taken. Choose an empty square.`);
        return;
      }
      if (touch && touchPending !== at) {
        touchPending = at;
        updateOverlay();
        return;
      }
      humanMove({ type: 'place', kind: availableKind(s, selectedKind), at });
      break;
    }
    case 'choose': {
      const move = chooseOptionAt(s, at);
      if (move) humanMove(move);
      else if (phase.rows.some((row) => row.includes(at))) setNotice('That piece is in more than one row. Choose a row from the list.');
      else setNotice('Choose a highlighted piece, or a row from the list.');
      break;
    }
    case 'over':
      break;
  }
}

function defaultCursor(s: GameState): number {
  if (s.phase.kind === 'hang') return s.phase.options[0];
  const { size, squares, levels } = geometryFor(s.config);
  return squares.find((i) => levels[i] === 1) ?? squares[Math.floor(squares.length / 2)] ?? Math.floor((size * size) / 2);
}

function stepCursor(from: number, dRow: number, dCol: number): number {
  const { size, levels } = geometryFor(current().config);
  let row = Math.floor(from / size) + dRow;
  let col = (from % size) + dCol;
  while (row >= 0 && row < size && col >= 0 && col < size) {
    if (levels[row * size + col] > 0) return row * size + col;
    row += dRow;
    col += dCol;
  }
  return from;
}

function describeSquare(at: number): string {
  const s = current();
  const level = geometryFor(s.config).levels[at];
  const cell = s.board[at];
  const what = cell === null ? 'empty' : `${NAMES[cell.owner]} ${cell.kind}`;
  return `${sq(at)}, level ${level}, ${what}`;
}

function wireBoard(svg: SVGSVGElement): void {
  svg.addEventListener('pointerdown', (e) => {
    lastPointer = e.pointerType || 'mouse';
  });
  svg.addEventListener('pointermove', (e) => {
    if (e.pointerType === 'touch') return;
    const at = view.squareAt(e.clientX, e.clientY);
    if (keyboardMode) keyboardMode = false;
    if (at !== hoverSq) {
      hoverSq = at;
      updateOverlay();
    }
  });
  svg.addEventListener('pointerleave', () => {
    if (hoverSq === null) return;
    hoverSq = null;
    updateOverlay();
  });
  svg.addEventListener('click', (e) => {
    const at = view.squareAt(e.clientX, e.clientY);
    const pointer = (e as PointerEvent).pointerType || lastPointer;
    keyboardMode = false;
    if (at === null) {
      if (touchPending !== null) {
        touchPending = null;
        updateOverlay();
      }
      return;
    }
    actOn(at, pointer === 'touch' || pointer === 'pen');
  });
  svg.addEventListener('focus', () => {
    boardFocused = true;
    if (svg.matches(':focus-visible')) {
      keyboardMode = true;
      cursorSq ??= defaultCursor(current());
      announceCursor();
    }
    updateOverlay();
  });
  svg.addEventListener('blur', () => {
    boardFocused = false;
    updateOverlay();
  });
  svg.addEventListener('keydown', (e) => {
    const dirs: Record<string, [number, number]> = {
      ArrowUp: [1, 0],
      ArrowDown: [-1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    const dir = dirs[e.key];
    if (dir) {
      e.preventDefault();
      keyboardMode = true;
      cursorSq = cursorSq === null ? defaultCursor(current()) : stepCursor(cursorSq, dir[0], dir[1]);
      announceCursor();
      updateOverlay();
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      keyboardMode = true;
      if (cursorSq === null) {
        cursorSq = defaultCursor(current());
        announceCursor();
        updateOverlay();
      } else {
        actOn(cursorSq, false);
      }
    } else if (e.key === 'Escape' && touchPending !== null) {
      touchPending = null;
      updateOverlay();
    }
  });
}

function announceCursor(): void {
  if (cursorSq !== null) byId('cursor-info').textContent = describeSquare(cursorSq);
}

// --- Overlay ------------------------------------------------------------------------

function placePreview(s: GameState, at: number): { under: string; over: string; text: string } | null {
  const kind = availableKind(s, selectedKind);
  let result: MoveResult;
  try {
    result = applyMove(s, { type: 'place', kind, at });
  } catch {
    return null;
  }
  const h = helpers;
  const me = s.turn;
  let under = h.square(at, 'preview-square');
  let over = h.sprite(kind, me, at, 'ghost-preview');
  let pushed = 0;
  let off = 0;
  let captured = 0;
  let scoops = 0;
  for (const e of result.events) {
    switch (e.type) {
      case 'pushed':
        pushed++;
        over += h.arrow(e.from, h.at(e.to), 'arrow arrow-push', 'yj-arrow-push');
        break;
      case 'fellOff':
        off++;
        over += h.arrow(e.from, h.beyond(e.from, at), 'arrow arrow-off', 'yj-arrow-off');
        break;
      case 'captured':
        captured++;
        under += h.ring(e.from, 'ring-capture', 44);
        over += h.arrow(e.from, h.beyond(e.from, at), 'arrow arrow-off', 'yj-arrow-off');
        break;
      case 'scooped':
        scoops++;
        under += h.ring(e.at, 'ring-capture', 44);
        over += h.arrow(e.from, h.at(e.at), 'arrow arrow-push', 'yj-arrow-push');
        break;
      default:
        break;
    }
  }
  const parts: string[] = [];
  if (pushed > 0) parts.push(`jostles ${plural(pushed, 'piece', 'pieces')}`);
  if (off > 0) parts.push(`knocks ${off} off the tree`);
  if (captured > 0) parts.push(`captures ${captured === 1 ? 'a bell' : `${captured} bells`}`);
  if (scoops > 0) parts.push(`scoops ${scoops === 1 ? 'a bell' : `${scoops} bells`}`);
  if (parts.length === 0) parts.push('jostles nothing');
  const after = result.state;
  let outcome = '';
  if (after.phase.kind === 'over') {
    if (after.phase.winner === me) outcome = 'wins the game';
    else if (after.phase.winner) outcome = `hands ${NAMES[after.phase.winner]} the win`;
  } else if (result.events.some((e) => e.type === 'built') || (after.phase.kind === 'choose' && after.phase.rows.length > 0)) {
    outcome = 'completes a row';
  }
  let text = parts.join(', ');
  if (outcome) text += ` and ${outcome}`;
  const label = kind === 'snowman' ? 'Snowman' : 'Snowball';
  return { under, over, text: `${label} on ${sq(at)}: ${text}.` };
}

function bestMarkup(s: GameState, best: Move): { under: string; over: string } {
  const h = helpers;
  switch (best.type) {
    case 'hang':
      return { under: h.ring(best.at, 'ring-best', 44), over: h.sprite('bell', s.turn, best.at, 'ghost-best', 0.7) };
    case 'place':
      return { under: h.ring(best.at, 'ring-best', 44), over: h.sprite(best.kind, s.turn, best.at, 'ghost-best', 0.7) };
    case 'build':
      return { under: h.band(best.line, 'band-best'), over: h.outline(best.line, 'outline-best', 46) };
    case 'gather':
      return { under: h.ring(best.at, 'ring-best', 46), over: '' };
  }
}

function describeBest(s: GameState, best: Move): string {
  const text = formatMove(best, sizeOf(s));
  switch (best.type) {
    case 'place':
      return `Suggested move: ${best.kind} on ${sq(best.at)} (${text}).`;
    case 'hang':
      return `Suggested move: hang the bell on ${sq(best.at)}.`;
    default:
      return `Suggested move: ${text}.`;
  }
}

function updateOverlay(): void {
  if (!view) return;
  const s = current();
  const h = helpers;
  let under = '';
  let over = '';
  previewText = '';

  // The last placement, faintly.
  for (let i = history.length - 1; i > 0; i--) {
    const marks = history[i].marks;
    if (!marks) continue;
    for (const [from, to] of marks.pushes) {
      const a = h.at(from);
      const b = h.at(to);
      under += `<line class="trail" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/>` + h.ring(from, 'trail-dot', 7);
    }
    under += h.square(marks.at, 'mark-last');
    break;
  }

  if (s.phase.kind === 'over' && s.phase.winner && s.phase.reason === 'parade') {
    const geometry = geometryFor(s.config);
    for (const line of findRows(s.board, geometry, s.config.lineLength, s.phase.winner, (kinds) => kinds.every((k) => k === 'snowman'))) {
      under += h.band(line, 'band-win');
      over += h.outline(line, 'outline-win');
    }
  }

  if (canAct()) {
    const focus = previewSquare();
    const me = s.turn;
    const { phase } = s;
    if (phase.kind === 'hang') {
      for (const i of phase.options) under += h.ring(i, 'target', 38);
      if (focus !== null && phase.options.includes(focus)) {
        over += h.sprite('bell', me, focus, 'ghost-preview');
        previewText = `Hang your bell on ${sq(focus)}.`;
      }
    } else if (phase.kind === 'place') {
      if (focus !== null && s.board[focus] === null) {
        const preview = placePreview(s, focus);
        if (preview) {
          under += preview.under;
          over += preview.over;
          previewText = preview.text + (touchPending === focus && lastPointer !== 'mouse' ? ' Tap again to place.' : '');
        }
      }
    } else if (phase.kind === 'choose') {
      const candidates = new Set<number>([...phase.pieces, ...phase.rows.flat()]);
      for (const i of candidates) over += h.ring(i, 'cand', 44);
      const active = chooseActive ?? chooseOptionAt(s, focus);
      if (active?.type === 'build') {
        under += h.band(active.line, 'band-pick');
        over += h.outline(active.line, 'outline-pick');
        previewText = `Build ${lineName(active.line)}: three snowmen back to your supply.`;
      } else if (active?.type === 'gather') {
        under += h.ring(active.at, 'ring-pick', 46);
        previewText = `Gather the piece on ${sq(active.at)}: a snowman back to your supply.`;
      }
    }
    if (settings.showBest && analysis && analysis.state === s && analysis.result.best) {
      const best = bestMarkup(s, analysis.result.best);
      under += best.under;
      over += best.over;
      if (!previewText) previewText = describeBest(s, analysis.result.best);
    }
  }

  if (boardFocused && keyboardMode && cursorSq !== null) over += h.square(cursorSq, 'cursor');
  view.setOverlay(under, over);
  renderPreviewLine();
}

function lineName(line: readonly number[]): string {
  const sorted = [...line].sort((a, b) => a - b);
  return `${sq(sorted[0])}–${sq(sorted[sorted.length - 1])}`;
}

// --- Panels ---------------------------------------------------------------------------

function setNotice(text: string): void {
  notice = text;
  window.clearTimeout(noticeTimer);
  noticeTimer = window.setTimeout(() => {
    notice = '';
    renderPreviewLine();
  }, 4000);
  renderPreviewLine();
}

function clearNotice(): void {
  notice = '';
  window.clearTimeout(noticeTimer);
}

function defaultHint(s: GameState): string {
  const touchy = typeof matchMedia === 'function' && matchMedia('(hover: none)').matches;
  switch (s.phase.kind) {
    case 'hang':
      return 'Your bell goes on one of the glowing squares.';
    case 'place':
      return touchy
        ? 'Tap a square to see what it would jostle, then tap it again to place.'
        : 'Point at a square to see what it would jostle. Arrows show each push.';
    case 'choose':
      return s.phase.pieces.length > 0
        ? 'Build one row of three, or gather one piece back to your supply.'
        : 'Choose which row of three to build.';
    case 'over':
      return '';
  }
}

function renderPreviewLine(): void {
  const line = byId('preview');
  const s = current();
  const show = canAct();
  line.hidden = !show && !notice;
  line.classList.toggle('notice', notice !== '');
  line.textContent = notice || previewText || (show ? defaultHint(s) : '');
}

function statusParts(s: GameState): { player: Player | null; text: string } {
  if (s.phase.kind === 'over') return { player: s.phase.winner, text: resultText(s) };
  const who = NAMES[s.turn];
  if (isComputer(s.turn)) {
    return { player: s.turn, text: thinking ? `Computer (${who}) is thinking…` : `${who} (computer) to move` };
  }
  const lead = settings.mode === 'computer' ? `${who}, your move` : `${who} to move`;
  switch (s.phase.kind) {
    case 'hang':
      return { player: s.turn, text: `${lead}: hang a bell first` };
    case 'place':
      return { player: s.turn, text: `${lead}: place a snowball or snowman` };
    case 'choose':
      return { player: s.turn, text: `${lead}: ${s.phase.pieces.length > 0 ? 'build a row or gather a piece' : 'choose a row to build'}` };
  }
}

function renderStatus(): void {
  const s = current();
  const { player, text } = statusParts(s);
  const status = byId('status');
  status.className = `status${player ? ` ${player}` : ''}${isOver(s) ? ' over' : ''}`;
  const sprite = player ? icon(s.phase.kind === 'over' ? 'snowman' : 'snowball', player, 26) : '';
  const turn = isOver(s) ? '' : `<span class="turn-chip">Turn ${s.turnNumber + 1}</span>`;
  status.innerHTML = `${sprite}<span class="status-text">${escapeHtml(text)}</span>${turn}`;
}

function renderActions(): void {
  const s = current();
  const humanTurn = canAct();
  const picker = byId('picker');
  picker.hidden = !(humanTurn && (s.phase.kind === 'place' || s.phase.kind === 'hang'));
  if (!picker.hidden) {
    selectedKind = availableKind(s, selectedKind);
    const supply = s.players[s.turn].supply;
    for (const kind of ['snowball', 'snowman'] as const) {
      const button = byId<HTMLButtonElement>(`pick-${kind}`);
      button.disabled = supply[kind] === 0;
      button.setAttribute('aria-pressed', String(selectedKind === kind));
      button.querySelector('.pick-icon')!.innerHTML = icon(kind, s.turn, 30);
      byId(`count-${kind}`).textContent = String(supply[kind]);
      button.setAttribute('aria-label', `${kind === 'snowball' ? 'Snowball' : 'Snowman'}, ${supply[kind]} left`);
    }
  }

  renderChoices(humanTurn ? s : null);

  byId('thinking').hidden = !thinking;
  if (thinking) byId('thinking-text').textContent = 'Computer is thinking…';
  byId('resume-box').hidden = thinking || isOver(s) || !isComputer(s.turn);

  const result = byId('result');
  result.hidden = !isOver(s);
  if (isOver(s)) {
    result.className = `result ${s.phase.kind === 'over' && s.phase.winner ? s.phase.winner : 'draw'}`;
    let text = resultText(s);
    if (settings.mode === 'computer' && s.phase.kind === 'over' && s.phase.winner) {
      text += s.phase.winner === settings.human ? ' Well played.' : ' Better luck next time.';
    }
    byId('result-text').textContent = text;
  }
  renderPreviewLine();
}

function renderChoices(s: GameState | null): void {
  const box = byId('choices');
  if (!s || s.phase.kind !== 'choose') {
    box.hidden = true;
    if (choicesFor !== null) box.textContent = '';
    choicesFor = null;
    return;
  }
  box.hidden = false;
  if (choicesFor === s) return; // keep the buttons (and focus) while the position is unchanged
  choicesFor = s;
  box.textContent = '';
  for (const move of legalMoves(s)) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `btn choice ${move.type}`;
    button.id = `choice-${formatMove(move, sizeOf(s)).replace(/[^a-z0-9]+/gi, '-')}`;
    if (move.type === 'build') {
      button.innerHTML = `${icon('snowman', s.turn, 24)}<span>Build ${escapeHtml(lineName(move.line))}</span>`;
    } else if (move.type === 'gather') {
      const cell = s.board[move.at];
      const kind = cell && cell.kind !== 'bell' ? cell.kind : 'snowball';
      button.innerHTML = `${icon(kind, s.turn, 24)}<span>Gather ${escapeHtml(sq(move.at))}</span>`;
    }
    const activate = () => {
      chooseActive = move;
      updateOverlay();
    };
    const deactivate = () => {
      if (chooseActive === move) chooseActive = null;
      updateOverlay();
    };
    button.addEventListener('pointerenter', activate);
    button.addEventListener('focus', activate);
    button.addEventListener('pointerleave', deactivate);
    button.addEventListener('blur', deactivate);
    button.addEventListener('click', () => humanMove(move));
    box.append(button);
  }
}

function renderPlayers(): void {
  const s = current();
  const onTree = (p: Player, kind: Placeable) => s.board.filter((c) => c !== null && c.owner === p && c.kind === kind).length;
  byId('players').innerHTML = (['frost', 'holly'] as const)
    .map((p) => {
      const st = s.players[p];
      const role = settings.mode === 'computer' ? (p === settings.human ? 'You' : 'Computer') : '';
      const toMove = !isOver(s) && s.turn === p;
      const total = s.config.bells;
      const hand = st.bells > 0 ? Array.from({ length: st.bells }, () => icon('bell', p, 24)).join('') : '<span class="none">none</span>';
      const captured = Array.from({ length: total }, (_, k) => icon('bell', opponent(p), 24, k < st.captured ? '' : 'faint')).join('');
      return `<div class="player ${p}${toMove ? ' to-move' : ''}">
        <div class="player-head">
          ${icon('snowman', p, 36)}
          <span class="player-name">${NAMES[p]}</span>
          ${role ? `<span class="role">${role}</span>` : ''}
          ${toMove ? '<span class="turn-flag">to move</span>' : ''}
        </div>
        <dl class="stats">
          <div class="stat"><dt>Supply</dt><dd>
            <span class="qty">${icon('snowball', p, 24)}<b>${st.supply.snowball}</b><span class="sr-only"> snowballs,</span></span>
            <span class="qty">${icon('snowman', p, 24)}<b>${st.supply.snowman}</b><span class="sr-only"> snowmen</span></span>
          </dd></div>
          <div class="stat"><dt>Bells in hand</dt><dd>${hand}<span class="sr-only">${st.bells}</span></dd></div>
          <div class="stat"><dt>Captured</dt><dd>${captured}<b>${st.captured}/${total}</b></dd></div>
        </dl>
        <p class="on-tree">On the tree: ${plural(onTree(p, 'snowball'), 'snowball', 'snowballs')}, ${plural(onTree(p, 'snowman'), 'snowman', 'snowmen')}</p>
      </div>`;
    })
    .join('');
}

function renderLog(): void {
  const list = byId('log');
  const groups: { turn: number; by: Player; lines: string[] }[] = [];
  for (const entry of history) {
    if (!entry.by || entry.lines.length === 0) continue;
    const last = groups[groups.length - 1];
    if (last && last.turn === entry.turn && last.by === entry.by) last.lines.push(...entry.lines);
    else groups.push({ turn: entry.turn, by: entry.by, lines: [...entry.lines] });
  }
  if (groups.length === 0) {
    list.innerHTML = '<li class="log-empty">No moves yet.</li>';
  } else {
    list.innerHTML = groups
      .map(
        (g) => `<li class="log-item ${g.by}"><span class="log-turn" aria-label="Turn ${g.turn}">${g.turn}</span>
          <div class="log-lines">${g.lines.map((l) => `<p>${escapeHtml(l)}</p>`).join('')}</div></li>`,
      )
      .join('');
  }
  const wrap = byId('log-wrap');
  wrap.scrollTop = wrap.scrollHeight;
}

function renderControls(): void {
  byId<HTMLButtonElement>('undo').disabled = undoTarget() === null;
  const swap = byId<HTMLButtonElement>('swap');
  swap.hidden = settings.mode !== 'computer';
  swap.disabled = isOver();
  const best = byId<HTMLButtonElement>('best');
  best.setAttribute('aria-pressed', String(settings.showBest));
  best.textContent = settings.showBest ? 'Hide best move' : 'Show best move';
  document.body.classList.toggle('is-thinking', thinking);
  document.body.classList.toggle('can-act', canAct());
}

function renderPanels(): void {
  renderStatus();
  renderActions();
  renderPlayers();
  renderLog();
  renderControls();
}

// --- Picker and setup -----------------------------------------------------------------

function chooseKind(kind: Placeable): void {
  const s = current();
  if (!canAct() || (s.phase.kind !== 'place' && s.phase.kind !== 'hang')) return;
  if (s.players[s.turn].supply[kind] === 0) return;
  selectedKind = kind;
  renderActions();
  updateOverlay();
}

function syncForm(): void {
  const form = byId<HTMLFormElement>('setup');
  const set = (name: string, value: string) => {
    const input = form.querySelector<HTMLInputElement>(`input[name="${name}"][value="${value}"]`);
    if (input) input.checked = true;
  };
  set('mode', settings.mode);
  set('side', settings.human);
  set('first', settings.first);
  set('level', settings.level);
  syncFormEnabled();
}

function syncFormEnabled(): void {
  const form = byId<HTMLFormElement>('setup');
  const two = form.querySelector<HTMLInputElement>('input[name="mode"][value="two"]')?.checked ?? false;
  byId<HTMLFieldSetElement>('fs-side').disabled = two;
  byId<HTMLFieldSetElement>('fs-level').disabled = two;
}

function wireControls(): void {
  byId('pick-snowball').addEventListener('click', () => chooseKind('snowball'));
  byId('pick-snowman').addEventListener('click', () => chooseKind('snowman'));
  byId('undo').addEventListener('click', undo);
  byId('swap').addEventListener('click', switchSides);
  byId('again').addEventListener('click', () => {
    // Same path as the form's button, so the game and the form always agree.
    const form = byId<HTMLFormElement>('setup');
    if (typeof form.requestSubmit === 'function') form.requestSubmit();
    else newGame();
  });
  byId('resume').addEventListener('click', maybeRunComputer);
  byId('best').addEventListener('click', () => {
    settings = { ...settings, showBest: !settings.showBest };
    renderControls();
    updateOverlay();
    save();
  });

  const form = byId<HTMLFormElement>('setup');
  form.addEventListener('change', syncFormEnabled);
  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const data = new FormData(form);
    settings = {
      mode: data.get('mode') === 'two' ? 'two' : 'computer',
      human: isPlayer(data.get('side')) ? (data.get('side') as Player) : settings.human,
      first: isPlayer(data.get('first')) ? (data.get('first') as Player) : settings.first,
      level: isLevel(data.get('level')) ? (data.get('level') as Level) : settings.level,
      showBest: settings.showBest,
    };
    newGame();
    byId('board').focus({ preventScroll: true });
    byId('status').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  });

  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
    const target = e.target as HTMLElement | null;
    if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable)) {
      return;
    }
    const key = e.key.toLowerCase();
    if (key === 't') chooseKind(selectedKind === 'snowball' ? 'snowman' : 'snowball');
    else if (key === '1') chooseKind('snowball');
    else if (key === '2') chooseKind('snowman');
  });
}

// --- Start ------------------------------------------------------------------------------

function start(data: unknown): void {
  if (started) return;
  started = true;
  installArt();
  const restored = parseSaved(data) ?? parseSaved(readStorage());
  settings = restored ? restored.settings : { ...DEFAULT_SETTINGS };
  history = restored ? restored.history : [freshEntry()];
  saved = { history, settings };

  const svg = byId('board') as unknown as SVGSVGElement;
  view = createBoardView(svg, current());
  helpers = overlayHelpers(view);
  bar = createEvalBar(byId('evalbar'));
  bar.setOrientation(orientation());

  wireBoard(svg);
  wireControls();
  syncForm();
  renderPanels();
  updateOverlay();
  save();
  requestAnalysis();
  maybeRunComputer();
}

if (hot?.ready) hot.ready(start);
else start(hot?.data ?? {});
