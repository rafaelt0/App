let pending = 0;
const listeners = new Set<(active: boolean) => void>();
function track<T>(work: Promise<T>): Promise<T> {
  pending += 1;
  if (pending === 1) listeners.forEach(listener => listener(true));
  return work.finally(() => {
    pending -= 1;
    if (pending === 0) listeners.forEach(listener => listener(false));
  });
}
/** Reports whether any API request is in flight; the shell uses it for its activity line. */
export function subscribeActivity(listener: (active: boolean) => void): () => void {
  listeners.add(listener);
  listener(pending > 0);
  return () => { listeners.delete(listener); };
}

/**
 * Public, owner-free market reads, mirroring `PUBLIC_ROUTES` in `backend/app.py`.
 * Only these GETs may be coalesced. An owned GET (`/api/session`, `/api/portfolio`, ...)
 * must always reach the server on its own: if it joined a request that started before a
 * selection or portfolio mutation, it would answer with a stale revision.
 */
const COALESCIBLE_GET_PATHS = new Set([
  "/api/universe",
  "/api/universe/search",
  "/api/universe/liquidity",
  "/api/universe/changes",
  "/api/market/strip",
  "/api/market/quotes",
  "/api/stress/presets",
  "/api/screener/config",
]);

/**
 * Coalesces identical concurrent public GETs onto one network request. The entry is removed as
 * soon as the request settles, so a later GET to the same path fetches fresh data normally.
 * Requests with a body, non-GET methods, and owned routes are never coalesced.
 */
const inflightGets = new Map<string, Promise<unknown>>();

function isCoalescibleGet(path: string, body: unknown, method?: string): boolean {
  if (body !== undefined) return false;
  if (method !== undefined && method.toUpperCase() !== "GET") return false;
  // The dedup key keeps the query string, so `?tickers=PETR4` and `?tickers=VALE3`
  // stay separate requests; the allowlist is matched on the path alone.
  return COALESCIBLE_GET_PATHS.has(path.split("?")[0]);
}

export function api<T>(path: string, body?: unknown, method?: string): Promise<T> {
  if (!isCoalescibleGet(path, body, method)) return track(request<T>(path, body, method));
  const existing = inflightGets.get(path);
  if (existing) return existing as Promise<T>;
  // Track the single underlying request, not each caller, so activity counting stays balanced.
  const shared = track(request<T>(path, body, method));
  inflightGets.set(path, shared);
  const cleanup = () => {
    // Only drop the entry if it still belongs to this request; a newer GET may have replaced it.
    if (inflightGets.get(path) === shared) inflightGets.delete(path);
  };
  // `then(cleanup, cleanup)` disposes the entry on success and failure without an unhandled rejection.
  void shared.then(cleanup, cleanup);
  return shared;
}

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, body?: unknown, method?: string): Promise<T> {
  const response = await fetch(path, {
    method: method ?? (body === undefined ? "GET" : "POST"),
    credentials: "same-origin",
    cache: "no-store",
    headers: { "Content-Type": "application/json", "X-B3Lab-Request": "1" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    let message = [502, 503, 504].includes(response.status)
      ? "O serviço está temporariamente indisponível. Tente novamente em instantes."
      : `Não foi possível concluir a solicitação (${response.status}).`;
    try {
      const problem: { detail?: string | { msg: string }[]; message?: string } = await response.json();
      if (typeof problem.detail === "string") message = problem.detail;
      else if (Array.isArray(problem.detail)) message = "Confira os dados informados e tente novamente.";
      else if (problem.message) message = problem.message;
    } catch {}
    if (response.status === 429) {
      const retry = response.headers.get("Retry-After")?.trim() ?? "";
      const seconds = /^\d+$/.test(retry) ? Number(retry) : Math.ceil((Date.parse(retry) - Date.now()) / 1000);
      message = Number.isSafeInteger(seconds) && seconds > 0
        ? `Muitas solicitações. Tente novamente em ${seconds} s.`
        : "Muitas solicitações. Aguarde um momento e tente novamente.";
    }
    throw new ApiError(message, response.status);
  }
  return response.json() as Promise<T>;
}

export function download(path: string): Promise<void> {
  return track(save(path));
}

const PREFETCH_COOLDOWN_MS = 60_000;
const PREFETCH_MAX_TICKERS = 10;
const prefetchedAt = new Map<string, number>();

/**
 * Fire-and-forget speculative price warmup triggered on user intent (ticker add
 * or favorite). Never blocks UI, never flips the activity bar, and never throws.
 */
export function prefetchPrices(tickers: readonly string[], lookbackDays = 730): void {
  if (typeof fetch !== "function" || !tickers.length) return;
  const now = Date.now();
  const fresh: string[] = [];
  for (const raw of tickers) {
    const ticker = raw.trim().toUpperCase();
    if (!ticker || fresh.includes(ticker)) continue;
    const last = prefetchedAt.get(ticker);
    if (last !== undefined && now - last < PREFETCH_COOLDOWN_MS) continue;
    prefetchedAt.set(ticker, now);
    fresh.push(ticker);
    if (fresh.length >= PREFETCH_MAX_TICKERS) break;
  }
  if (!fresh.length) return;
  void fetch("/api/prefetch/prices", {
    method: "POST",
    credentials: "same-origin",
    cache: "no-store",
    headers: { "Content-Type": "application/json", "X-B3Lab-Request": "1" },
    body: JSON.stringify({ tickers: fresh, lookback_days: lookbackDays }),
  }).catch(() => {});
}

async function save(path: string): Promise<void> {
  const response = await fetch(path, { credentials: "same-origin", cache: "no-store" });
  if (!response.ok) {
    const problem: { detail?: string } = await response.json();
    throw new Error(problem.detail ?? "Não foi possível exportar este resultado.");
  }
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = response.headers.get("content-disposition")?.match(/filename="([^"]+)"/)?.[1] ?? "b3lab.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
