import type { Config } from "../../lib/screener";
import ScreenerClient from "./ScreenerClient";

// Only the public catalog travels with the page. Queries still use the browser's session.
async function loadCatalog(): Promise<Config | null> {
  try {
    const url = new URL("/api/screener/config", process.env.B3LAB_API_URL ?? "http://127.0.0.1:8000");
    const response = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(2500) });
    if (response.ok) return await response.json();
  } catch {
    // During API startup the client can retry after session initialization.
  }
  return null;
}

export default async function ScreenerPage() {
  return <ScreenerClient catalog={await loadCatalog()} />;
}
