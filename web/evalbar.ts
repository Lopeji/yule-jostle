/**
 * A chess-site style evaluation bar. The bottom player's colour fills from the
 * bottom (from the left when the bar lies horizontally on narrow screens);
 * the label sits at the leading side's end. With the coach on, it shows the
 * network's chances instead: the fill is each side's expected share of the
 * points, and the label the leader's chance of winning.
 */
import type { Analysis, Player } from '../src/index.ts';
import type { Coaching, EvalBar } from './contracts.ts';

/**
 * Score scale. Tuning found that a score of s wins about 1 / (1 + e^(-s / 1.71))
 * of games between two-turn searchers, and this K makes the fill match that:
 * the bar shows roughly Frost's chance of winning. One captured bell (about
 * 0.9) moves it to about 63/37.
 */
const K = 3.42;
const NAMES: Record<Player, string> = { frost: 'Frost', holly: 'Holly' };

function formatScore(abs: number): string {
  if (abs < 0.05) return '0.0';
  return abs < 9.95 ? `+${abs.toFixed(1)}` : `+${Math.round(abs)}`;
}

export function createEvalBar(container: HTMLElement): EvalBar {
  container.classList.add('evalbar', 'waiting');
  container.innerHTML = `
    <div class="eb-track" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">
      <div class="eb-fill"></div>
      <span class="eb-mid" aria-hidden="true"></span>
      <span class="eb-label" data-end="bottom" aria-hidden="true"></span>
    </div>
    <div class="eb-depth" aria-hidden="true"><span>depth</span> <b>&ndash;</b></div>`;
  const track = container.querySelector<HTMLElement>('.eb-track')!;
  const label = container.querySelector<HTMLElement>('.eb-label')!;
  const depth = container.querySelector<HTMLElement>('.eb-depth b')!;
  const depthName = container.querySelector<HTMLElement>('.eb-depth span')!;

  let bottom: Player = 'frost';
  let last: Analysis | null = null;
  let coaching: Coaching | null = null;
  let waiting = true;

  function paintCoach(c: Coaching, top: Player): void {
    const mine = c.chances[bottom];
    const theirs = c.chances[top];
    const fill = 100 * (mine + c.chances.draw / 2);
    const leader: Player | null = Math.abs(mine - theirs) < 0.01 ? null : mine > theirs ? bottom : top;
    const pct = (p: number) => `${Math.round(100 * p)}%`;
    container.style.setProperty('--eb-fill', fill.toFixed(2));
    label.textContent = pct(leader ? c.chances[leader] : mine);
    label.dataset.end = leader === top ? 'top' : 'bottom';
    depthName.textContent = 'coach';
    depth.textContent = '';
    const spoken = `Frost wins ${pct(c.chances.frost)}, Holly ${pct(c.chances.holly)}, draw ${pct(c.chances.draw)}`;
    track.setAttribute('aria-valuenow', fill.toFixed(0));
    track.setAttribute('aria-label', `Coach: ${spoken}`);
    track.title = `Coach: ${spoken} · ${c.simulations} positions searched`;
  }

  function paint(): void {
    container.dataset.bottom = bottom;
    container.classList.toggle('waiting', waiting);
    container.classList.toggle('coaching', coaching !== null);
    const top: Player = bottom === 'frost' ? 'holly' : 'frost';
    if (coaching) {
      paintCoach(coaching, top);
      return;
    }
    depthName.textContent = 'depth';
    if (!last) {
      container.style.setProperty('--eb-fill', '50');
      label.textContent = '';
      track.setAttribute('aria-valuenow', '50');
      track.setAttribute('aria-label', 'Evaluation: waiting for the engine');
      return;
    }
    const a = last;
    let fill: number;
    let text: string;
    let leader: Player | null;
    let spoken: string;
    if (a.win) {
      leader = a.win.player;
      fill = leader === bottom ? 100 : 0;
      if (a.win.turns > 0) {
        text = `W${a.win.turns}`;
        spoken = `${NAMES[leader]} wins in ${a.win.turns} ${a.win.turns === 1 ? 'turn' : 'turns'}`;
      } else {
        text = 'Won';
        spoken = `${NAMES[leader]} has won`;
      }
    } else if (a.best === null) {
      // No move to make and no winner: the game ended in a draw.
      leader = null;
      fill = 50;
      text = 'Draw';
      spoken = 'Drawn game';
    } else {
      const s = bottom === 'frost' ? a.score : -a.score;
      fill = 50 + 50 * Math.tanh(s / K);
      leader = Math.abs(s) < 0.05 ? null : s > 0 ? bottom : top;
      text = formatScore(Math.abs(s));
      spoken = leader ? `${NAMES[leader]} ahead by ${Math.abs(a.score).toFixed(1)}` : 'Level position';
    }
    container.style.setProperty('--eb-fill', fill.toFixed(2));
    label.textContent = text;
    label.dataset.end = leader === top ? 'top' : 'bottom';
    const deep = a.best === null ? '' : `, depth ${a.depth}`;
    depth.textContent = a.best === null ? '–' : String(a.depth);
    track.setAttribute('aria-valuenow', fill.toFixed(0));
    track.setAttribute('aria-label', `Evaluation: ${spoken}${deep}`);
    track.title = a.best === null ? spoken : `${spoken} · depth ${a.depth} · ${a.nodes.toLocaleString()} positions`;
  }

  paint();
  return {
    update(analysis) {
      if (analysis === null) {
        waiting = true;
      } else {
        waiting = false;
        last = analysis;
        coaching = null;
      }
      paint();
    },
    coach(c) {
      waiting = false;
      coaching = c;
      paint();
    },
    setOrientation(player) {
      bottom = player;
      paint();
    },
  };
}
