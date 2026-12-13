import type { Strip } from "../components/Shell";

/** What the shell shows for the market strip: the last collected values, the last failure, and manual progress. */
export type MarketState = { strip: Strip | null; error: string | null; refreshing: boolean };

/**
 * Orders automatic and manual strip collections. Only the most recently started request may publish,
 * so an older response or failure never replaces a newer result. Repeated manual refreshes share one
 * request, and automatic loads wait out a manual refresh instead of racing it.
 */
export function createStripLoader(fetchStrip: (manual: boolean) => Promise<Strip>, publish: (state: MarketState) => void) {
  let state: MarketState = { strip: null, error: null, refreshing: false };
  let latest = 0;
  let manual: Promise<void> | null = null;
  const set = (next: Partial<MarketState>) => { state = { ...state, ...next }; publish(state); };
  async function run(isManual: boolean) {
    const id = ++latest;
    try {
      const strip = await fetchStrip(isManual);
      if (id !== latest) return;
      const sameSnapshot = state.strip && strip.updated_at === state.strip.updated_at;
      const keepWarning = !isManual && (strip.stale || sameSnapshot);
      set({ strip, error: keepWarning ? state.error : null });
    } catch (reason) {
      if (id !== latest) return;
      const networkError = reason instanceof TypeError || reason instanceof SyntaxError;
      set({ error: !networkError && reason instanceof Error && reason.message ? reason.message : "Não foi possível atualizar os indicadores." });
    }
  }
  return {
    load: () => manual ?? run(false),
    refresh() {
      if (!manual) {
        set({ refreshing: true });
        manual = run(true).finally(() => { manual = null; set({ refreshing: false }); });
      }
      return manual;
    },
  };
}
