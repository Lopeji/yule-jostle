/**
 * The Web Worker that runs the search, one request at a time. The search is
 * synchronous, so the client stops a request by terminating the worker.
 * Protocol: see EngineRequest and WorkerMessage in web/engine-core.ts.
 */
import { handleRequest } from './engine-core.ts';
import type { EngineRequest, WorkerMessage } from './engine-core.ts';

// tsconfig has the DOM lib, not WebWorker, so describe the little of the worker scope we use.
const scope = self as unknown as {
  onmessage: ((event: MessageEvent) => void) | null;
  postMessage(message: WorkerMessage): void;
};

scope.onmessage = (event) => scope.postMessage(handleRequest(event.data as EngineRequest));
// Tells the client the script loaded, so a later error isn't mistaken for workers being blocked.
scope.postMessage({ type: 'ready' });
