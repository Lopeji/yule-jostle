/**
 * The trained network and its search, for playing in Node and in the browser.
 *
 * Mirrors the Python training code: the encoding is train/yule/encode.py, the
 * network is train/yule/net.py (with its batch norms folded in by
 * train/yule/export.py), and the search is train/yule/mcts.py without the
 * Gumbel noise, as the training code plays its test matches. The model file
 * is what train/yule/export.py writes; test/net.test.ts checks this port
 * against outputs the Python side recorded.
 */
import { DEFAULT_CONFIG } from './config.ts';
import { CHOOSE, HANG, OVER, PLACE, coreFor, decodeMove, fromState, legalCodes, play } from './core.ts';
import type { Core, Pos } from './core.ts';
import type { Config, GameState, Move, Player } from './types.ts';

const PLANES = 25;
const LEVEL_PLANES = 4;
// Counter offsets after the board, as in core.ts.
const SUPPLY = 0;
const IN_HAND = 4;
const CAPTURED = 6;

interface Header {
  readonly format: string;
  readonly version: number;
  readonly channels: number;
  readonly blocks: number;
  readonly planes: number;
  readonly size: number;
  readonly policyPlanes: number;
  readonly valueChannels: number;
  readonly hidden: number;
  readonly outcomes: readonly string[];
  readonly planeScale: readonly number[];
  readonly tensors: readonly (readonly [string, readonly number[]])[];
  readonly name?: string;
  readonly iteration?: number;
}

/** What the network says about a position, from the side of the player to move. */
export interface NetOutput {
  /** A logit for every move code (illegal ones included; mask them). */
  readonly logits: Float32Array;
  /** Expected result for the player to move, -1 to 1. */
  readonly value: number;
  /** Chances of each ending: parade, family, jingle, draw. */
  readonly outcome: Readonly<Record<string, number>>;
  /** Turns left, as the network guesses them. */
  readonly turnsLeft: number;
}

export interface Network {
  readonly name: string;
  readonly iteration: number;
  /** Whether the network was trained for these rules (the turn limit may differ). */
  supports(config: Readonly<Config>): boolean;
  evaluate(core: Core, pos: Pos): NetOutput;
}

// ---------------------------------------------------------------------------
// Loading

function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * frac * 2 ** -24;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * (1 + frac / 1024) * 2 ** (exp - 15);
}

/** Read a model file written by train/yule/export.py. */
export function loadNetwork(bytes: Uint8Array): Network {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = String.fromCharCode(...bytes.subarray(0, 4));
  if (magic !== 'YNET') throw new RangeError('Not a network file');
  const headerLength = view.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength))) as Header;
  if (header.format !== 'ynet' || header.version !== 1) throw new RangeError(`Unsupported network file version ${header.version}`);
  if (header.planes !== PLANES) throw new RangeError(`The network expects ${header.planes} input planes, not ${PLANES}`);
  const tensors = new Map<string, Float64Array>();
  let offset = 8 + headerLength;
  for (const [name, shape] of header.tensors) {
    const count = shape.reduce((a, b) => a * b, 1);
    if (offset + 2 * count > bytes.byteLength) throw new RangeError('The network file is cut short');
    const values = new Float64Array(count);
    for (let i = 0; i < count; i++) values[i] = halfToFloat(view.getUint16(offset + 2 * i, true));
    tensors.set(name, values);
    offset += 2 * count;
  }
  return new ConvNet(header, tensors);
}

// ---------------------------------------------------------------------------
// The network

class ConvNet implements Network {
  readonly name: string;
  readonly iteration: number;
  private readonly h: Header;
  private readonly t: Map<string, Float64Array>;
  // Work buffers: activations padded with a border of zeros, (size + 2)² per channel.
  private readonly input: Float64Array;
  private readonly a: Float64Array;
  private readonly b: Float64Array;
  private readonly c: Float64Array;
  private readonly conv: ConvBuffers;
  private readonly policy1: Float64Array;
  private readonly policy2: Float64Array;
  private readonly value1: Float64Array;
  private readonly hidden: Float64Array;

  constructor(header: Header, tensors: Map<string, Float64Array>) {
    this.h = header;
    this.t = tensors;
    this.name = header.name ?? 'network';
    this.iteration = header.iteration ?? 0;
    const padded = (header.size + 2) ** 2;
    const n = header.size ** 2;
    this.input = new Float64Array(PLANES * padded);
    this.a = new Float64Array(header.channels * padded);
    this.b = new Float64Array(header.channels * padded);
    this.c = new Float64Array(header.channels * padded);
    this.conv = convBuffers(Math.max(PLANES, header.channels), n);
    this.policy1 = new Float64Array(32 * n);
    this.policy2 = new Float64Array(header.policyPlanes * n);
    this.value1 = new Float64Array(header.valueChannels * n);
    this.hidden = new Float64Array(header.hidden);
  }

  supports(config: Readonly<Config>): boolean {
    const { turnLimit: _a, ...rules } = config;
    const { turnLimit: _b, ...trained } = DEFAULT_CONFIG;
    return JSON.stringify(rules) === JSON.stringify(trained) && coreFor(config).size === this.h.size;
  }

  private tensor(name: string): Float64Array {
    const t = this.t.get(name);
    if (!t) throw new RangeError(`The network file has no tensor "${name}"`);
    return t;
  }

  evaluate(core: Core, pos: Pos): NetOutput {
    if (core.size !== this.h.size) throw new RangeError(`The network plays on a ${this.h.size}×${this.h.size} grid`);
    const { channels, blocks, size } = this.h;
    encode(core, pos, this.input, this.h.planeScale);
    const buf = this.conv;
    conv3(buf, this.input, PLANES, this.a, channels, this.tensor('stem.w'), this.tensor('stem.b'), size, null);
    let h = this.a;
    let spare = this.c;
    for (let i = 0; i < blocks; i++) {
      conv3(buf, h, channels, this.b, channels, this.tensor(`block${i}.w1`), this.tensor(`block${i}.b1`), size, null);
      conv3(buf, this.b, channels, spare, channels, this.tensor(`block${i}.w2`), this.tensor(`block${i}.b2`), size, h);
      [h, spare] = [spare, h];
    }
    return this.heads(core, h);
  }

  private heads(core: Core, h: Float64Array): NetOutput {
    const { size, channels, policyPlanes, valueChannels, hidden: hiddenSize, outcomes } = this.h;
    const n = size * size;
    const p = size + 2;
    // Unpadded index s ↔ padded (r + 1) * p + (c + 1).
    const at = (s: number) => (Math.floor(s / size) + 1) * p + (s % size) + 1;
    const pointwise = (src: Float64Array, srcPadded: boolean, inCh: number, out: Float64Array, outCh: number,
      w: Float64Array, b: Float64Array, relu: boolean) => {
      for (let o = 0; o < outCh; o++) {
        for (let s = 0; s < n; s++) {
          let acc = b[o];
          const idx = srcPadded ? at(s) : s;
          const stride = srcPadded ? p * p : n;
          for (let i = 0; i < inCh; i++) acc += w[o * inCh + i] * src[i * stride + idx];
          out[o * n + s] = relu && acc < 0 ? 0 : acc;
        }
      }
    };
    pointwise(h, true, channels, this.policy1, 32, this.tensor('policy1.w'), this.tensor('policy1.b'), true);
    pointwise(this.policy1, false, 32, this.policy2, policyPlanes, this.tensor('policy2.w'), this.tensor('policy2.b'), false);
    const logits = new Float32Array(core.moveCount);
    logits.set(this.policy2.subarray(0, 4 * n));
    const len = core.lineLength;
    for (let w = 0; w < core.windowCount; w++) {
      let sum = 0;
      for (let k = 0; k < len; k++) sum += this.policy2[4 * n + core.windows[w * len + k]];
      logits[4 * n + w] = sum / len;
    }

    pointwise(h, true, channels, this.value1, valueChannels, this.tensor('value1.w'), this.tensor('value1.b'), true);
    const linear = (x: Float64Array, w: Float64Array, b: Float64Array, out: Float64Array, relu: boolean) => {
      const inSize = x.length;
      for (let o = 0; o < out.length; o++) {
        let acc = b[o];
        for (let i = 0; i < inSize; i++) acc += w[o * inSize + i] * x[i];
        out[o] = relu && acc < 0 ? 0 : acc;
      }
    };
    linear(this.value1, this.tensor('hidden.w'), this.tensor('hidden.b'), this.hidden, true);
    const one = new Float64Array(1);
    linear(this.hidden, this.tensor('value.w'), this.tensor('value.b'), one, false);
    const value = Math.tanh(one[0]);
    const raw = new Float64Array(outcomes.length);
    linear(this.hidden, this.tensor('outcome.w'), this.tensor('outcome.b'), raw, false);
    const top = Math.max(...raw);
    const exps = Array.from(raw, (x) => Math.exp(x - top));
    const total = exps.reduce((a, b) => a + b, 0);
    const outcome = Object.fromEntries(outcomes.map((name, i) => [name, exps[i] / total]));
    linear(this.hidden, this.tensor('turns.w'), this.tensor('turns.b'), one, false);
    const turnsLeft = one[0] > 30 ? one[0] : Math.log1p(Math.exp(one[0]));
    return { logits, value, outcome, turnsLeft: turnsLeft * 100 };
  }
}

interface ConvBuffers {
  /** im2col: for each input channel and tap, the 7×7 window it reads, as one row. */
  readonly cols: Float64Array;
  readonly acc: readonly [Float64Array, Float64Array, Float64Array, Float64Array];
}

function convBuffers(maxChannels: number, n: number): ConvBuffers {
  const row = () => new Float64Array(n);
  return { cols: new Float64Array(maxChannels * 9 * n), acc: [row(), row(), row(), row()] };
}

/**
 * 3×3 convolution with "same" padding over padded buffers, then ReLU. With
 * `residual`, adds it before the ReLU (the end of a residual block).
 * `out`'s border stays zero. Written for V8: the inputs are first copied into
 * rows of 49 (im2col), then four output channels share each pass over a row.
 */
function conv3(buf: ConvBuffers, x: Float64Array, inCh: number, out: Float64Array, outCh: number, w: Float64Array,
  b: Float64Array, size: number, residual: Float64Array | null): void {
  const p = size + 2;
  const plane = p * p;
  const n = size * size;
  const { cols } = buf;
  for (let i = 0; i < inCh; i++) {
    for (let k = 0; k < 9; k++) {
      const shift = i * plane + Math.floor(k / 3) * p + (k % 3);
      const row = (i * 9 + k) * n;
      for (let r = 0; r < size; r++) {
        for (let c = 0; c < size; c++) cols[row + r * size + c] = x[shift + r * p + c];
      }
    }
  }
  const J = inCh * 9;
  const [a0, a1, a2, a3] = buf.acc;
  const store = (o: number, acc: Float64Array) => {
    const base = o * plane;
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        const idx = base + (r + 1) * p + c + 1;
        let v = acc[r * size + c];
        if (residual) v += residual[idx];
        out[idx] = v > 0 ? v : 0;
      }
    }
  };
  let o = 0;
  for (; o + 4 <= outCh; o += 4) {
    a0.fill(b[o]);
    a1.fill(b[o + 1]);
    a2.fill(b[o + 2]);
    a3.fill(b[o + 3]);
    const w0base = o * J;
    for (let j = 0; j < J; j++) {
      const w0 = w[w0base + j];
      const w1 = w[w0base + J + j];
      const w2 = w[w0base + 2 * J + j];
      const w3 = w[w0base + 3 * J + j];
      const row = j * n;
      for (let s = 0; s < n; s++) {
        const v = cols[row + s];
        a0[s] += w0 * v;
        a1[s] += w1 * v;
        a2[s] += w2 * v;
        a3[s] += w3 * v;
      }
    }
    store(o, a0);
    store(o + 1, a1);
    store(o + 2, a2);
    store(o + 3, a3);
  }
  for (; o < outCh; o++) {
    a0.fill(b[o]);
    for (let j = 0; j < J; j++) {
      const wj = w[o * J + j];
      const row = j * n;
      for (let s = 0; s < n; s++) a0[s] += wj * cols[row + s];
    }
    store(o, a0);
  }
}

// ---------------------------------------------------------------------------
// The encoding: train/yule/encode.py, scaled and padded.

/** Planes for `pos` from the mover's side, scaled, into a padded buffer of PLANES × (size + 2)². */
export function encode(core: Core, pos: Pos, out: Float32Array | Float64Array, scale: readonly number[]): void {
  const { n, size } = core;
  if (core.maxLevel > LEVEL_PLANES) throw new RangeError(`The network handles at most ${LEVEL_PLANES} levels`);
  const p = size + 2;
  const plane = p * p;
  out.fill(0);
  const set = (k: number, s: number, v = 1) => {
    out[k * plane + (Math.floor(s / size) + 1) * p + (s % size) + 1] = v * scale[k];
  };
  for (const s of core.squares) {
    set(6, s);
    set(6 + core.levels[s], s);
  }
  const me = pos.turn;
  for (let s = 0; s < n; s++) {
    const v = pos.cells[s];
    if (v <= 0) continue;
    // Piece code 1 + owner * 3 + kind; my pieces go on planes 0-2, the opponent's on 3-5.
    const owner = Math.floor((v - 1) / 3);
    const kind = (v - 1) % 3;
    set(owner === me ? kind : 3 + kind, s);
  }
  const fill = (k: number, v: number) => {
    for (let s = 0; s < n; s++) set(k, s, v);
  };
  if (pos.phase === HANG) {
    fill(11, 1);
    for (const s of pos.options) set(14, s);
  } else if (pos.phase === PLACE) {
    fill(12, 1);
  } else if (pos.phase === CHOOSE) {
    fill(13, 1);
    const len = core.lineLength;
    for (const m of pos.options) {
      if (m >= 4 * n) {
        const w = m - 4 * n;
        for (let k = 0; k < len; k++) set(15, core.windows[w * len + k]);
      } else {
        set(14, m - 3 * n);
      }
    }
  }
  const them = 1 - me;
  const slots = [SUPPLY + me * 2, SUPPLY + me * 2 + 1, SUPPLY + them * 2, SUPPLY + them * 2 + 1,
    IN_HAND + me, IN_HAND + them, CAPTURED + me, CAPTURED + them];
  slots.forEach((slot, i) => fill(16 + i, pos.cells[n + slot]));
  fill(24, Math.min(Math.floor(pos.turnNumber / 2), 255));
}

// ---------------------------------------------------------------------------
// The search: train/yule/mcts.py with no Gumbel noise.

export interface NetSearchSettings {
  /** Network evaluations to spend; the moves considered at the root share them by sequential halving. */
  readonly simulations: number;
  /** At most this many moves are considered at the root. */
  readonly maxConsidered?: number;
  readonly cVisit?: number;
  readonly cScale?: number;
  /**
   * Think for about this long instead: the root's evaluation times the
   * network, and the simulations are cut to fit (but not below
   * `minSimulations`).
   */
  readonly timeMs?: number;
  readonly minSimulations?: number;
}

export interface NetSearchResult {
  readonly move: number;
  /** The legal moves, and the search's improved policy over them. */
  readonly legal: readonly number[];
  readonly policy: readonly number[];
  /** The position's value after search, for the player to move, -1 to 1. */
  readonly value: number;
  /** What the network said about the root before searching. */
  readonly root: NetOutput | null;
  readonly searched: boolean;
  /** How many simulations the search ran (fewer than asked for when `timeMs` cut it short). */
  readonly simulations: number;
}

/** Sequential halving: how many visits the root move chosen at each simulation should already have. */
export function consideredVisits(m: number, sims: number): number[] {
  if (m <= 1) return Array.from({ length: sims }, (_, i) => i);
  const log2m = Math.ceil(Math.log2(m));
  const seq: number[] = [];
  const visits = new Array<number>(m).fill(0);
  let k = m;
  while (seq.length < sims) {
    const extra = Math.max(1, Math.floor(sims / (log2m * k)));
    for (let e = 0; e < extra; e++) {
      for (let i = 0; i < k; i++) seq.push(visits[i]);
      for (let i = 0; i < k; i++) visits[i]++;
    }
    k = Math.max(2, Math.floor(k / 2));
  }
  return seq.slice(0, sims);
}

/** From Frost's side. */
function terminalValue(pos: Pos): number {
  return pos.winner < 0 ? 0 : pos.winner === 0 ? 1 : -1;
}

function argmax(xs: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < xs.length; i++) if (xs[i] > xs[best]) best = i;
  return best;
}

class SearchNode {
  readonly pos: Pos;
  readonly sign: number;
  readonly terminal: boolean;
  value: number;
  legal: number[] = [];
  logits = new Float64Array(0);
  prior = new Float64Array(0);
  N = new Float64Array(0);
  W = new Float64Array(0);
  total = 0;
  maxN = 0;
  children: (SearchNode | null)[] = [];

  constructor(pos: Pos) {
    this.pos = pos;
    this.sign = pos.turn === 0 ? 1 : -1;
    this.terminal = pos.phase === OVER;
    this.value = this.terminal ? terminalValue(pos) : 0;
  }

  expand(core: Core, out: NetOutput, legal: number[] = legalCodes(core, this.pos)): void {
    const k = legal.length;
    this.legal = legal;
    this.logits = new Float64Array(k);
    let top = -Infinity;
    for (let i = 0; i < k; i++) top = Math.max(top, out.logits[legal[i]]);
    let sum = 0;
    this.prior = new Float64Array(k);
    for (let i = 0; i < k; i++) {
      this.logits[i] = out.logits[legal[i]] - top;
      this.prior[i] = Math.exp(this.logits[i]);
      sum += this.prior[i];
    }
    for (let i = 0; i < k; i++) this.prior[i] /= sum;
    this.N = new Float64Array(k);
    this.W = new Float64Array(k);
    this.children = new Array<SearchNode | null>(k).fill(null);
    this.value = this.sign * out.value;
  }

  /** q from this node's mover's side: visited moves use their mean value, the rest a mixed estimate. */
  rawCompletedQ(): Float64Array {
    const k = this.legal.length;
    const vHat = this.sign * this.value;
    const q = new Float64Array(k);
    if (this.total === 0) return q.fill(vHat);
    let pq = 0;
    let pv = 0;
    for (let i = 0; i < k; i++) {
      if (this.N[i] > 0) {
        q[i] = (this.sign * this.W[i]) / this.N[i];
        pq += this.prior[i] * q[i];
        pv += this.prior[i];
      }
    }
    const mixed = (vHat + (this.total * pq) / pv) / (this.total + 1);
    for (let i = 0; i < k; i++) if (this.N[i] === 0) q[i] = mixed;
    return q;
  }

  /** sigma(completed q): rescaled to 0-1 across the moves, then weighted by how much the search has seen. */
  completedQ(cVisit: number, cScale: number): Float64Array {
    const q = this.rawCompletedQ();
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of q) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    const span = hi - lo;
    if (span < 1e-8) return q.fill(0);
    const factor = ((cVisit + this.maxN) * cScale) / span;
    for (let i = 0; i < q.length; i++) q[i] = (q[i] - lo) * factor;
    return q;
  }

  interiorAction(cVisit: number, cScale: number): number {
    const z = this.completedQ(cVisit, cScale);
    let top = -Infinity;
    for (let i = 0; i < z.length; i++) {
      z[i] += this.logits[i];
      top = Math.max(top, z[i]);
    }
    let sum = 0;
    for (let i = 0; i < z.length; i++) {
      z[i] = Math.exp(z[i] - top);
      sum += z[i];
    }
    const inv = 1 / sum;
    const visit = 1 / (1 + this.total);
    for (let i = 0; i < z.length; i++) z[i] = z[i] * inv - this.N[i] * visit;
    return argmax(z);
  }
}

function backup(path: [SearchNode, number][], valueFrost: number): void {
  for (const [node, a] of path) {
    const n = node.N[a] + 1;
    node.N[a] = n;
    node.W[a] += valueFrost;
    node.total += 1;
    if (n > node.maxN) node.maxN = n;
  }
}

/** Search `pos` (which must not be over) with the network. */
export function netSearch(core: Core, pos: Pos, net: Network, settings: NetSearchSettings): NetSearchResult {
  const { maxConsidered = 16, cVisit = 50, cScale = 0.1, timeMs, minSimulations = 16 } = settings;
  let { simulations } = settings;
  const legal = legalCodes(core, pos);
  if (legal.length === 0) throw new RangeError('The game is over: there is no move to make');
  if (legal.length === 1) return { move: legal[0], legal, policy: [1], value: 0, root: null, searched: false, simulations: 0 };
  const root = new SearchNode(pos);
  const started = performance.now();
  const rootOut = net.evaluate(core, pos);
  if (timeMs !== undefined) {
    const each = Math.max(performance.now() - started, 0.01);
    simulations = Math.min(simulations, Math.max(minSimulations, Math.floor((timeMs - each) / each)));
  }
  root.expand(core, rootOut, legal);
  const table = consideredVisits(Math.min(maxConsidered, legal.length), simulations);

  for (let sim = 0; sim < simulations; sim++) {
    let node = root;
    const path: [SearchNode, number][] = [];
    for (;;) {
      let a: number;
      if (node === root) {
        const score = root.completedQ(cVisit, cScale);
        let anyAllowed = false;
        for (let i = 0; i < score.length; i++) if (root.N[i] === table[sim]) anyAllowed = true;
        for (let i = 0; i < score.length; i++) {
          score[i] += root.logits[i];
          if (anyAllowed && root.N[i] !== table[sim]) score[i] = -Infinity;
        }
        a = argmax(score);
      } else {
        a = node.interiorAction(cVisit, cScale);
      }
      path.push([node, a]);
      let child = node.children[a];
      if (!child) {
        child = new SearchNode(play(core, node.pos, node.legal[a]));
        node.children[a] = child;
        if (!child.terminal) child.expand(core, net.evaluate(core, child.pos));
        backup(path, child.value);
        break;
      }
      if (child.terminal) {
        backup(path, child.value);
        break;
      }
      node = child;
    }
  }

  const sq = root.completedQ(cVisit, cScale);
  const score = new Float64Array(sq.length);
  const z = new Float64Array(sq.length);
  let top = -Infinity;
  for (let i = 0; i < sq.length; i++) {
    score[i] = root.N[i] === root.maxN ? root.logits[i] + sq[i] : -Infinity;
    z[i] = root.logits[i] + sq[i];
    top = Math.max(top, z[i]);
  }
  let sum = 0;
  for (let i = 0; i < z.length; i++) {
    z[i] = Math.exp(z[i] - top);
    sum += z[i];
  }
  const policy = Array.from(z, (v) => v / sum);
  const raw = root.rawCompletedQ();
  const value = policy.reduce((acc, p, i) => acc + p * raw[i], 0);
  return { move: legal[argmax(score)], legal, policy, value, root: rootOut, searched: true, simulations };
}

/** What the network makes of a position after searching it: the coach in the browser game. */
export interface NetView {
  /** The player to move. */
  readonly player: Player;
  /** Every legal move, with its share of the search's policy (they add up to 1), highest first. */
  readonly moves: readonly { readonly move: Move; readonly share: number }[];
  /** Each player's chance of winning, and the chance of a draw. They add up to 1. */
  readonly chances: { readonly frost: number; readonly holly: number; readonly draw: number };
  /** How the game is likely to end: parade, family, jingle or draw. */
  readonly endings: Readonly<Record<string, number>>;
  /** About how many more turns the game will last. */
  readonly turnsLeft: number;
  readonly simulations: number;
}

/**
 * Search `state` and report what the network makes of it. The chances
 * combine the searched value (wins minus losses, for the player to move) with
 * the outcome head's chance of a draw.
 */
export function networkView(net: Network, state: GameState, settings: number | NetSearchSettings): NetView {
  const core = coreFor(state.config);
  if (!net.supports(state.config)) throw new RangeError('The network was trained for the standard rules only');
  const pos = fromState(core, state);
  const s = typeof settings === 'number' ? { simulations: settings } : settings;
  const result = netSearch(core, pos, net, s);
  const out = result.root ?? net.evaluate(core, pos);
  const value = result.searched ? result.value : out.value;
  const draw = Math.min(Math.max(out.outcome.draw ?? 0, 0), 1);
  const win = Math.max((1 - draw + value) / 2, 0);
  const loss = Math.max((1 - draw - value) / 2, 0);
  const total = win + loss + draw || 1;
  const mover = state.turn;
  const moves = result.legal
    .map((code, i) => ({ move: decodeMove(core, code), share: result.policy[i] }))
    .sort((a, b) => b.share - a.share);
  return {
    player: mover,
    moves,
    chances: {
      frost: (mover === 'frost' ? win : loss) / total,
      holly: (mover === 'holly' ? win : loss) / total,
      draw: draw / total,
    },
    endings: out.outcome,
    turnsLeft: out.turnsLeft,
    simulations: result.simulations,
  };
}

/** Pick a move for `state` with the network: a number of simulations, or full search settings. */
export function networkMove(net: Network, state: GameState, settings: number | NetSearchSettings): Move {
  const core = coreFor(state.config);
  if (!net.supports(state.config)) throw new RangeError('The network was trained for the standard rules only');
  const s = typeof settings === 'number' ? { simulations: settings } : settings;
  return decodeMove(core, netSearch(core, fromState(core, state), net, s).move);
}
