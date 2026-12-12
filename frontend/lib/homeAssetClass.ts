import type { AssetClass } from "../components/AppProvider";

/** Home asset classes in the one order shared by the quick-list tabs and the heatmap dropdown. */
export const HOME_CLASSES: { key: AssetClass; tab: string; label: string; many: string; one: string; art: "uma" | "um"; pron: "la" | "lo" }[] = [
  { key: "acao_br", tab: "Ações B3", label: "Ações B3", many: "ações B3", one: "ação", art: "uma", pron: "la" },
  { key: "fii", tab: "FIIs", label: "FIIs", many: "fundos", one: "fundo", art: "um", pron: "lo" },
  { key: "acao_us", tab: "Ações EUA", label: "Ações EUA", many: "ações", one: "ação", art: "uma", pron: "la" },
  { key: "reit", tab: "REITs", label: "REITs", many: "fundos", one: "fundo", art: "um", pron: "lo" },
  { key: "titulo", tab: "Títulos e RF", label: "Títulos e Renda Fixa", many: "ativos", one: "ativo", art: "um", pron: "lo" },
  { key: "etf", tab: "ETFs e BDRs", label: "ETFs, BDRs e Fundos", many: "ativos", one: "ativo", art: "um", pron: "lo" },
  { key: "outros", tab: "Outros", label: "Cripto, Commodities e Global", many: "ativos", one: "ativo", art: "um", pron: "lo" },
];

export const HOME_CLASS_STORAGE_KEY = "b3lab.heatmap.class";

type ClassStorage = Pick<Storage, "getItem" | "setItem">;

export function readHomeClass(storage: ClassStorage | null): AssetClass {
  try {
    const value = storage?.getItem(HOME_CLASS_STORAGE_KEY);
    return HOME_CLASSES.find(item => item.key === value)?.key ?? "acao_br";
  } catch { return "acao_br"; }
}

export function saveHomeClass(storage: ClassStorage | null, assetClass: AssetClass): void {
  try { storage?.setItem(HOME_CLASS_STORAGE_KEY, assetClass); } catch { /* storage unavailable: the choice lasts for this visit only */ }
}

export function browserStorage(): Storage | null {
  try { return typeof window === "undefined" ? null : window.localStorage; } catch { return null; }
}
