/**
 * The page's handle on the search, which runs in Web Workers so the page stays
 * responsive: one worker for the eval bar's analysis and one for the
 * computer's moves, so neither waits for the other.
 *
 * The search is synchronous, so a busy worker can't read new messages. Work is
 * stopped by terminating its worker; the next request starts a fresh one.
 * Where workers aren't allowed, the same code runs on the main thread instead.
 */
import { ANALYSIS_TIME_MS, handleRequest } from './engine-core.ts';
import type { EngineRequest, EngineResponse, WorkerMessage } from './engine-core.ts';
import type { Analysis, Coaching, EngineClient } from './contracts.ts';
import type { Move } from '../src/index.ts';

export function createEngine(): EngineClient {
  const analysisLane = createLane();
  const moveLane = createLane();
  let nextId = 0;

  return {
    analyse(state, options = {}) {
      return new Promise<Analysis | null>((resolve, reject) => {
        analysisLane.run({
          request: { type: 'analyse', id: ++nextId, state, timeMs: options.timeMs ?? ANALYSIS_TIME_MS },
          done: (response) => (response.type === 'analysis' ? resolve(response.analysis) : reject(failure(response))),
          abort: () => resolve(null),
        });
      });
    },
    coach(state, options = {}) {
      return new Promise<Coaching | null>((resolve, reject) => {
        analysisLane.run({
          request: { type: 'coach', id: ++nextId, state, timeMs: options.timeMs ?? ANALYSIS_TIME_MS },
          done: (response) => (response.type === 'coaching' ? resolve(response.coaching) : reject(failure(response))),
          abort: () => resolve(null),
        });
      });
    },
    bestMove(state, level) {
      return new Promise<Move>((resolve, reject) => {
        moveLane.run({
          request: { type: 'bestMove', id: ++nextId, state, level, seed: Math.floor(Math.random() * 2 ** 32) },
          done: (response) => (response.type === 'move' ? resolve(response.move) : reject(failure(response))),
          abort: () => reject(Object.assign(new Error("The computer's move was cancelled"), { name: 'AbortError' })),
        });
      });
    },
    cancel() {
      analysisLane.stop();
      moveLane.stop();
    },
  };
}

function failure(response: EngineResponse): Error {
  return new Error(response.type === 'error' ? response.message : `Unexpected engine response "${response.type}"`);
}

interface Job {
  readonly request: EngineRequest;
  /** Called with the answer, unless the job is stopped first. */
  readonly done: (response: EngineResponse) => void;
  /** Called if the job is superseded or cancelled before it answers. */
  readonly abort: () => void;
}

/** A worker that runs one job at a time. */
interface Lane {
  /** Start `job`. A job still running is aborted and its worker terminated. */
  run(job: Job): void;
  /** Abort the running job, if any, and terminate the worker; the next job starts a fresh one. */
  stop(): void;
}

let workerUrl: string | undefined;

/** Start a worker from the source embedded by scripts/web.ts. Throws where workers aren't allowed. */
function spawnWorker(): Worker {
  workerUrl ??= URL.createObjectURL(new Blob([__WORKER_SOURCE__], { type: 'text/javascript' }));
  return new Worker(workerUrl);
}

function createLane(): Lane {
  let worker: Worker | null = null;
  let current: Job | null = null;
  /** Set once workers turn out not to work here; from then on jobs run on the main thread. */
  let mainThread = false;

  const finish = (job: Job, response: EngineResponse) => {
    if (current !== job) return; // stopped meanwhile
    current = null;
    job.done(response);
  };

  const discardWorker = () => {
    worker?.terminate();
    worker = null;
  };

  const runOnMainThread = (job: Job) => {
    // Give the page a chance to paint first, and skip the search if the job was stopped meanwhile.
    setTimeout(() => {
      if (current === job) finish(job, handleRequest(job.request));
    }, 0);
  };

  const startWorker = (): Worker => {
    const started = spawnWorker();
    let loaded = false;
    started.onmessage = (event: MessageEvent) => {
      if (started !== worker) return;
      const message = event.data as WorkerMessage;
      if (message.type === 'ready') loaded = true;
      else if (current !== null && message.id === current.request.id) finish(current, message);
    };
    started.onerror = (event: ErrorEvent) => {
      if (started !== worker) return;
      event.preventDefault();
      discardWorker();
      const job = current;
      if (!loaded) {
        // The script never ran, e.g. a browser that refuses blob: workers asynchronously.
        mainThread = true;
        if (job) runOnMainThread(job);
      } else if (job) {
        finish(job, { type: 'error', id: job.request.id, message: event.message || 'The engine worker failed' });
      }
    };
    return started;
  };

  const stop = () => {
    const job = current;
    current = null;
    discardWorker();
    job?.abort();
  };

  return {
    run(job) {
      if (current) stop();
      current = job;
      if (!mainThread) {
        try {
          worker ??= startWorker();
          worker.postMessage(job.request);
          return;
        } catch {
          discardWorker();
          mainThread = true;
        }
      }
      runOnMainThread(job);
    },
    stop,
  };
}
