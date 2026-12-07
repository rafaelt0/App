/**
 * Pure optimistic-update helpers for the shared B3Lab session.
 *
 * The provider keeps two snapshots at once:
 *
 * - the authoritative `Session` last returned by the server, which owns `revision`;
 * - the displayed `Session`, painted immediately after a click, which may be one edit ahead.
 *
 * These helpers hold every rule (dedupe, `MAX_SELECTION` clamp, watchlist toggle, rollback) so the
 * behavior is covered by `node --test` without rendering React. Nothing here mutates its inputs.
 */
import type { Session } from "../components/AppProvider";

export type SelectionUpdate = readonly string[] | ((current: readonly string[]) => readonly string[]);

/** Fields that may be painted ahead of the server; omitted fields keep the authoritative value. */
export type PendingSession = { selection?: readonly string[]; watchlist?: readonly string[] };

/** An optimistic edit still waiting for the server to confirm or reject it. */
export type PendingOp =
  | { id: number; kind: "selection"; update: SelectionUpdate }
  | { id: number; kind: "watchlist"; ticker: string };

/** Returns the watchlist with `ticker` toggled, preserving the order of every other entry. */
export function applyOptimisticWatchlist(watchlist: readonly string[], ticker: string): string[] {
  if (!ticker) throw new TypeError("Informe um ticker para favoritar.");
  // Filtering removes every duplicate of the ticker, so the optimistic list stays canonical.
  return watchlist.includes(ticker) ? watchlist.filter(item => item !== ticker) : [...watchlist, ticker];
}

/**
 * Computes the selection to paint before the server answers: runs the update, rejects invalid
 * tickers, removes duplicates while preserving order, and clamps the result to `maxSelection`.
 * Callback errors (such as the full-selection guard) propagate unchanged to the caller.
 */
export function applyOptimisticSelection(selection: readonly string[], update: SelectionUpdate, maxSelection: number): string[] {
  if (!Number.isFinite(maxSelection) || maxSelection < 0) {
    throw new RangeError("O limite da seleção deve ser um número finito e não negativo.");
  }
  const limit = Math.floor(maxSelection);
  const proposed = typeof update === "function" ? update(selection) : update;
  if (!Array.isArray(proposed)) throw new TypeError("A atualização da seleção deve retornar uma lista de tickers.");
  const seen = new Set<string>();
  const next: string[] = [];
  for (const ticker of proposed) {
    if (typeof ticker !== "string" || !ticker) throw new TypeError("Tickers da seleção devem ser textos não vazios.");
    if (seen.has(ticker)) continue;
    seen.add(ticker);
    next.push(ticker);
  }
  return next.slice(0, limit);
}

/**
 * Merges optional pending optimistic fields over an authoritative server session.
 * `revision` always comes from the server payload, so an optimistic edit can never advance or
 * rewind the revision that the next request sends.
 */
export function reconcileSession(server: Session, pending: PendingSession = {}): Session {
  return {
    ...server,
    selection: pending.selection === undefined ? [...server.selection] : [...pending.selection],
    watchlist: pending.watchlist === undefined ? [...server.watchlist] : [...pending.watchlist],
  };
}

/** Restores the last authoritative snapshot after a failed mutation, dropping optimistic fields. */
export function rollbackSession(server: Session | null): Session | null {
  return server ? reconcileSession(server) : null;
}

/**
 * Replays every still-pending optimistic edit over the latest authoritative server snapshot.
 * `revision` always comes from `server`, and an operation whose callback throws on replay is
 * skipped safely so newer valid edits stay painted.
 */
export function replayPendingOps(server: Session, ops: readonly PendingOp[], maxSelection: number): Session {
  let next = reconcileSession(server);
  for (const op of ops) {
    if (op.kind === "selection") {
      try {
        next = { ...next, selection: applyOptimisticSelection(next.selection, op.update, maxSelection) };
      } catch {
        // A guard failure on replay (for example full selection after another tab added assets)
        // leaves earlier confirmed state intact until the queued write runs and rejects cleanly.
      }
    } else {
      try {
        next = { ...next, watchlist: applyOptimisticWatchlist(next.watchlist, op.ticker) };
      } catch {
        // Ignore invalid ticker entries defensively.
      }
    }
  }
  return next;
}
