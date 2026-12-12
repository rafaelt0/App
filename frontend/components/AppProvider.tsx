"use client";

import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { api, ApiError, prefetchPrices } from "../lib/api";
import { applyOptimisticSelection, applyOptimisticWatchlist, reconcileSession, replayPendingOps, type PendingOp } from "../lib/optimistic";
import Shell from "./Shell";
import Tutorial from "./Tutorial";
import Boot, { initialBoot, type BootProgress } from "./Boot";

export type AssetClass = "acao_br" | "fii" | "acao_us" | "reit" | "titulo" | "etf" | "outros";
export type Stock = { ticker: string; company: string; sector: string; liquidity: number | null; heatmap_eligible?: boolean; asset_class?: AssetClass; currency?: string; supports_shares?: boolean; share_step?: number };
export type Session = {
  selection: string[];
  revision: number;
  watchlist: string[];
  portfolio_ready: boolean;
  simulation_ready: boolean;
  portfolio_id?: string | null;
  restored: boolean;
  restoration?: { original_count: number; invalid_count: number; truncated_count: number } | null;
  has_saved_portfolio?: boolean;
};
export type SelectionUpdate = string[] | ((current: readonly string[]) => string[]);
type AppContext = {
  session: Session | null;
  stocks: Stock[];
  loading: boolean;
  selectionPending: boolean;
  error: string | null;
  openTutorial: () => void;
  setSelection: (tickers: SelectionUpdate) => Promise<Session>;
  refreshSession: () => Promise<void>;
  toggleFavorite: (ticker: string) => Promise<void>;
  upsertStocks: (items: Omit<Stock, "liquidity">[]) => void;
};
export const MAX_SELECTION = 20;
export const SELECTION_FULL_MESSAGE = "Seleção cheia: remova um ativo para adicionar outro.";
const Context = createContext<AppContext | null>(null);
let bootstrap: Promise<{ session: Session; stocks: Stock[] }> | null = null;
/** The two requests behind `bootstrap`, kept apart so the boot screen can report each one as it lands. */
let bootParts: { session: Promise<Session>; universe: Promise<{ stocks: Omit<Stock, "liquidity">[] }> } | null = null;
let liquidity: Promise<Record<string, number | null>> | null = null;

function loadLiquidity() {
  if (!liquidity) {
    // Previewed alongside the session so the heatmap's sizes do not wait an extra round trip.
    liquidity = api<{ liquidity: Record<string, number | null> }>("/api/universe/liquidity").then(value => value.liquidity);
    // A failed preview must not be memoized, or the heatmap would stay size-less for the whole visit.
    liquidity.catch(() => { liquidity = null; });
  }
  return liquidity;
}

function initialize() {
  loadLiquidity();
  if (!bootstrap) {
    bootParts = { session: api<Session>("/api/session"), universe: api<{ stocks: Omit<Stock, "liquidity">[] }>("/api/universe") };
    bootstrap = Promise.all([bootParts.session, bootParts.universe]).then(([session, universe]) => {
      return { session, stocks: universe.stocks.map(stock => ({ ...stock, liquidity: null })) };
    }).catch(error => { bootstrap = null; throw error; });
  }
  return bootstrap;
}

/** Reports each bootstrap request separately; returns a canceller so an unmounted provider stops listening. */
function trackBoot(report: (update: Partial<BootProgress>) => void) {
  let active = true;
  const parts = bootParts;
  if (!parts) return () => {};
  parts.session.then(value => { if (active) report({ session: "done", selection: value.selection.length }); }, () => { if (active) report({ session: "failed" }); });
  parts.universe.then(value => { if (active) report({ assets: "done", assetCount: value.stocks.length }); }, () => { if (active) report({ assets: "failed" }); });
  return () => { active = false; };
}

export function useApp() {
  const context = useContext(Context);
  if (!context) throw new Error("B3Lab AppProvider is missing");
  return context;
}

export default function AppProvider({ children }: { children: ReactNode }) {
  const [current, setCurrent] = useState<Session | null>(null);
  const [stocks, setStocks] = useState<Stock[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectionPending, setSelectionPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tutorialOpen, setTutorialOpen] = useState(false);
  const [boot, setBoot] = useState<BootProgress>(initialBoot);
  const reportBoot = useCallback((update: Partial<BootProgress>) => setBoot(current => ({ ...current, ...update })), []);
  /** Authoritative server snapshot: the only source of `revision` and the rollback target. */
  const serverSessionRef = useRef<Session | null>(null);
  /** Snapshot currently painted, derived by replaying `pendingOpsRef` over `serverSessionRef`. */
  const currentRef = useRef<Session | null>(null);
  /** Ordered list of optimistic operations still waiting for server confirmation. */
  const pendingOpsRef = useRef<PendingOp[]>([]);
  const sequence = useRef(0);
  const queue = useRef(Promise.resolve());
  const enqueue = useCallback(<T,>(operation: () => Promise<T>) => {
    const next = queue.current.then(operation);
    queue.current = next.then(() => {}, () => {});
    return next;
  }, []);
  const syncDisplay = useCallback(() => {
    const server = serverSessionRef.current;
    if (!server) return;
    const next = replayPendingOps(server, pendingOpsRef.current, MAX_SELECTION);
    currentRef.current = next;
    setCurrent(next);
    setSelectionPending(pendingOpsRef.current.some(op => op.kind === "selection"));
  }, []);
  const accept = useCallback((value: Session) => {
    serverSessionRef.current = value;
    syncDisplay();
  }, [syncDisplay]);
  const removePending = useCallback((id: number) => {
    pendingOpsRef.current = pendingOpsRef.current.filter(op => op.id !== id);
  }, []);
  const displayed = useCallback(() => currentRef.current ?? serverSessionRef.current, []);
  useEffect(() => {
    let active = true;
    const pending = initialize();
    const untrack = trackBoot(reportBoot);
    pending.then(value => {
      if (active) { accept(value.session); setStocks(value.stocks); setLoading(false); }
    }).catch(reason => { if (active) { setError(reason instanceof Error ? reason.message : String(reason)); setLoading(false); } });
    return () => { active = false; untrack(); };
  }, [accept, reportBoot]);
  useEffect(() => {
    if (loading || error) return;
    let active = true;
    loadLiquidity().then(values => {
      if (active) setStocks(current => current.map(stock => ({ ...stock, liquidity: values[stock.ticker] ?? null })));
    }).catch(() => {});
    return () => { active = false; };
  }, [loading, error]);
  const refreshSession = useCallback(() => enqueue(async () => {
    accept(await api<Session>("/api/session"));
  }), [accept, enqueue]);
  const setSelection = useCallback((update: SelectionUpdate): Promise<Session> => {
    const base = displayed();
    if (!base) return Promise.reject(new Error("A sessão ainda não foi carregada."));
    let optimisticNext: string[];
    try {
      // Validate eagerly against the displayed selection so guards (such as full selection) throw synchronously.
      optimisticNext = applyOptimisticSelection(base.selection, update, MAX_SELECTION);
    } catch (cause) {
      return Promise.reject(cause);
    }
    const added = optimisticNext.filter(ticker => !base.selection.includes(ticker));
    if (added.length) prefetchPrices(added);
    const id = ++sequence.current;
    pendingOpsRef.current = [...pendingOpsRef.current, { id, kind: "selection", update }];
    syncDisplay();
    return enqueue(async () => {
      const state = serverSessionRef.current;
      try {
        if (!state) throw new Error("A sessão ainda não foi carregada.");
        // Always derive the write payload from the latest confirmed server state so a failed earlier edit
        // can never be written back to the server by a subsequent queued edit.
        const tickers = applyOptimisticSelection(state.selection, update, MAX_SELECTION);
        const updated = await api<Session>("/api/session/selection", { tickers, revision: state.revision }, "PUT");
        removePending(id);
        accept(updated);
        return updated;
      } catch (cause) {
        removePending(id);
        if (cause instanceof ApiError && cause.status === 409) {
          try {
            serverSessionRef.current = await api<Session>("/api/session");
          } catch {
            // Keep the last known snapshot if the conflict refresh itself fails.
          }
        }
        syncDisplay();
        throw cause;
      }
    });
  }, [accept, displayed, enqueue, removePending, syncDisplay]);
  const toggleFavorite = useCallback((ticker: string): Promise<void> => {
    const base = displayed();
    if (!base) return Promise.reject(new Error("A sessão ainda não foi carregada."));
    try {
      applyOptimisticWatchlist(base.watchlist, ticker);
    } catch (cause) {
      return Promise.reject(cause);
    }
    if (!base.watchlist.includes(ticker)) prefetchPrices([ticker]);
    const id = ++sequence.current;
    pendingOpsRef.current = [...pendingOpsRef.current, { id, kind: "watchlist", ticker }];
    syncDisplay();
    return enqueue(async () => {
      try {
        const state = serverSessionRef.current;
        if (!state) throw new Error("A sessão ainda não foi carregada.");
        const removing = state.watchlist.includes(ticker);
        const result = await api<{ watchlist: string[] }>(`/api/watchlist/${encodeURIComponent(ticker)}`, undefined, removing ? "DELETE" : "PUT");
        removePending(id);
        const latest = serverSessionRef.current ?? state;
        accept(reconcileSession(latest, { watchlist: result.watchlist }));
      } catch (cause) {
        removePending(id);
        syncDisplay();
        throw cause;
      }
    });
  }, [accept, displayed, enqueue, removePending, syncDisplay]);
  const upsertStocks = useCallback((items: Omit<Stock, "liquidity">[]) => {
    if (!items.length) return;
    setStocks(current => {
      const existing = new Set(current.map(stock => stock.ticker));
      const added = items.filter(item => item.ticker && !existing.has(item.ticker)).map(item => ({ ...item, liquidity: null }));
      return added.length ? [...current, ...added] : current;
    });
  }, []);
  async function retry() {
    setLoading(true); setError(null); setBoot(initialBoot); bootstrap = null;
    try { const pending = initialize(); trackBoot(reportBoot); const value = await pending; accept(value.session); setStocks(value.stocks); }
    catch (reason) { setError(reason instanceof Error ? reason.message : String(reason)); }
    finally { setLoading(false); }
  }
  function dismissTutorial() {
    setTutorialOpen(false);
  }
  let content = children;
  if (loading || error) content = <Boot progress={boot} error={loading ? null : error} onRetry={retry} />;
  return <Context value={{ session: current, stocks, loading, selectionPending, error, openTutorial: () => setTutorialOpen(true), setSelection, refreshSession, toggleFavorite, upsertStocks }}>
    <Shell>{content}</Shell>
    {tutorialOpen && <Tutorial onDismiss={dismissTutorial} />}
  </Context>;
}
