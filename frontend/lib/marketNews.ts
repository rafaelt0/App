import { api } from "./api";
import { safeNewsLink } from "./news";

export type MarketScope = "brazil" | "global";

export type MarketHeadline = {
  id: string;
  title: string;
  link: string | null;
  provider: string;
  published: string;
  importance_label: string;
  scope: MarketScope;
};

export type MarketNewsSection = { ok: boolean; articles: MarketHeadline[] };

export type MarketNews = {
  as_of: string;
  window_hours: number;
  articles: MarketHeadline[];
  sections: { brazil: MarketNewsSection; global: MarketNewsSection };
};

const invalid = () => new Error("Não foi possível ler as notícias de mercado. Tente novamente.");
const isRecord = (value: unknown): value is Record<string, unknown> => !!value && typeof value === "object";

function headline(value: unknown): MarketHeadline {
  if (!isRecord(value)
    || typeof value.id !== "string"
    || typeof value.title !== "string"
    || (value.link !== null && typeof value.link !== "string")
    || typeof value.provider !== "string"
    || typeof value.published !== "string" || !Number.isFinite(Date.parse(value.published))
    || typeof value.importance_label !== "string") throw invalid();
  // Older cached payloads predate the scope split and only carried Brazilian headlines.
  const scope = value.scope ?? "brazil";
  if (scope !== "brazil" && scope !== "global") throw invalid();
  return { id: value.id, title: value.title, link: safeNewsLink(value.link) ?? null,
    provider: value.provider, published: value.published, importance_label: value.importance_label, scope };
}

function section(value: unknown, fallback: MarketHeadline[]): MarketNewsSection {
  if (value === undefined) return { ok: true, articles: fallback };
  if (!isRecord(value) || typeof value.ok !== "boolean" || !Array.isArray(value.articles)) throw invalid();
  return { ok: value.ok, articles: value.articles.map(headline) };
}

export async function loadMarketNews(): Promise<MarketNews> {
  const data = await api<unknown>("/api/news/market", undefined, "POST");
  if (!isRecord(data)
    || typeof data.as_of !== "string" || !Number.isFinite(Date.parse(data.as_of))
    || typeof data.window_hours !== "number"
    || !Array.isArray(data.articles)) throw invalid();
  const articles = data.articles.map(headline);
  const rawSections = data.sections;
  if (rawSections !== undefined && (!isRecord(rawSections) || !("brazil" in rawSections) || !("global" in rawSections))) {
    throw invalid();
  }
  const brazil = section(isRecord(rawSections) ? rawSections.brazil : undefined,
    articles.filter(item => item.scope !== "global"));
  const global = section(isRecord(rawSections) ? rawSections.global : undefined,
    articles.filter(item => item.scope === "global"));
  return { as_of: data.as_of, window_hours: data.window_hours, articles, sections: { brazil, global } };
}
