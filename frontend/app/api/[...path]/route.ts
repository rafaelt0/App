import type { NextRequest } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

type Context = { params: Promise<{ path: string[] }> };
const domains: Record<string, true> = { session: true, universe: true, watchlist: true, home: true, screener: true, portfolio: true, simulation: true, news: true, fundamentus: true, market: true, prefetch: true, rebalance: true, income: true, stress: true };
const forwarded = ["content-type", "content-disposition", "cache-control", "etag", "retry-after"];

const PUBLIC_GET_PATHS = new Set([
  "universe",
  "universe/changes",
  "market/strip",
  "market/quotes",
  "screener/config",
  "stress/presets",
]);

async function forward(request: NextRequest, context: Context) {
  const { path } = await context.params;
  if (!Object.hasOwn(domains, path[0]) || path.some(segment => !segment || segment === "." || segment === ".." || segment.includes("/"))) {
    return Response.json({ detail: "Rota indisponível." }, { status: 404, headers: { "Cache-Control": "no-store" } });
  }
  const joined = path.join("/");
  const isPublicGet = request.method === "GET" && PUBLIC_GET_PATHS.has(joined);
  const upstream = new URL(`/api/${path.map(encodeURIComponent).join("/")}`, process.env.B3LAB_API_URL ?? "http://127.0.0.1:8000");
  upstream.search = request.nextUrl.search;
  const headers = new Headers();
  for (const name of ["content-type", "cookie", "origin", "x-b3lab-request", "accept", "if-none-match"]) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  const options: RequestInit & { duplex?: "half" } = {
    method: request.method,
    headers,
    cache: "no-store",
    redirect: "manual",
    signal: request.signal,
  };
  if (request.method !== "GET" && request.method !== "HEAD") {
    options.body = request.body;
    options.duplex = "half";
  }
  try {
    const response = await fetch(upstream, options);
    const outgoing = new Headers();
    for (const name of forwarded) {
      const value = response.headers.get(name);
      if (value) outgoing.set(name, value);
    }
    // Owned routes and non-200/304 answers always enforce no-store; only public GET 200/304 may retain shared cache headers.
    if (!isPublicGet || (response.status !== 200 && response.status !== 304) || !outgoing.has("cache-control")) {
      outgoing.set("Cache-Control", "no-store");
    }
    for (const value of response.headers.getSetCookie()) outgoing.append("set-cookie", value);
    return new Response(response.status === 304 ? null : response.body, { status: response.status, headers: outgoing });
  } catch (error) {
    if (request.signal.aborted) return new Response(null, { status: 499, headers: { "Cache-Control": "no-store" } });
    console.error("B3Lab API request failed", error);
    return Response.json(
      { detail: "A API Python está indisponível. Verifique o servidor e tente novamente." },
      { status: 502, headers: { "Cache-Control": "no-store" } },
    );
  }
}

export { forward as GET, forward as POST, forward as PUT, forward as DELETE };
