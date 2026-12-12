"use client";

import { useEffect, useId, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import { assetBadge, normalizeSearch, rankStocks, synthesizeCustomCandidate } from "../lib/tickerSearch";
import { useApp } from "./AppProvider";
import { Icon } from "./Icon";

export type TapeConfigItem = { id: string; label: string; kind: "catalog" | "ticker" };
export type TapeConfig = {
  items: TapeConfigItem[];
  default: string[];
  max: number;
  is_default: boolean;
  catalog: { id: string; label: string; symbol: string; note: string | null }[];
};

/** A raw ticker that is a catalog symbol (USDBRL=X, ^BVSP, BTC-USD) is the catalog item, as on the server. */
const SYMBOL_ALIASES: Record<string, string> = { "USDBRL=X": "BRL=X" };

type Candidate = { id: string; label: string; detail: string };

/** Draft editor for the market tape. Changes reach the server only on "Salvar". */
export default function TapeEditor({ config, unavailable, onClose, onSaved }: {
  config: TapeConfig;
  /** Item ids Yahoo currently returns no data for; they stay in the list, labeled. */
  unavailable: ReadonlySet<string>;
  onClose: () => void;
  onSaved: () => void;
}) {
  const { stocks } = useApp();
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const [draft, setDraft] = useState<TapeConfigItem[]>(config.items);
  const [query, setQuery] = useState("");
  const [message, setMessage] = useState<{ text: string; tone: "info" | "error" } | null>(null);
  const [saving, setSaving] = useState(false);
  const full = draft.length >= config.max;

  // No onClose handler: the effect cleanup's close() (run on React's dev double-invoke too)
  // would fire it and unmount the editor right after opening. Every exit goes through dismiss().
  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => { if (element.open) element.close(); };
  }, []);
  const dismiss = () => { dialog.current?.close(); onClose(); };

  const labels = useMemo(() => new Map([...config.catalog.map(entry => [entry.id, entry.label] as const), ...config.items.map(item => [item.id, item.label] as const)]), [config]);
  const canonicalId = (id: string) => config.catalog.find(entry => entry.symbol === (SYMBOL_ALIASES[id] ?? id))?.id ?? id;
  const taken = useMemo(() => new Set(draft.map(item => item.id)), [draft]);

  const candidates = useMemo<Candidate[]>(() => {
    const needle = normalizeSearch(query.trim());
    if (!needle) return [];
    const curated: Candidate[] = config.catalog
      .filter(entry => normalizeSearch(entry.label).includes(needle) || normalizeSearch(entry.symbol).includes(needle))
      .map(entry => ({ id: entry.id, label: entry.label, detail: entry.note ?? entry.symbol }));
    const listed: Candidate[] = rankStocks(stocks.filter(stock => stock.asset_class !== "titulo"), query, 8).items
      .map(stock => ({ id: stock.ticker, label: stock.ticker, detail: `${stock.company} · ${assetBadge(stock)}` }));
    const typed = synthesizeCustomCandidate(query);
    const custom: Candidate[] = typed && typed.asset_class !== "titulo" && !listed.some(item => item.id === typed.ticker)
      ? [{ id: typed.ticker, label: typed.ticker, detail: "Código digitado · validado ao salvar" }] : [];
    return [...curated, ...listed, ...custom].slice(0, 8);
  }, [query, stocks, config.catalog]);

  function add(raw: Candidate) {
    if (saving) return;
    const id = canonicalId(raw.id);
    const candidate = id === raw.id ? raw : { ...raw, id, label: labels.get(id) ?? raw.label };
    if (taken.has(candidate.id)) { setMessage({ text: `${candidate.label} já está na faixa.`, tone: "error" }); return; }
    if (full) { setMessage({ text: `A faixa aceita no máximo ${config.max} itens. Remova um para adicionar outro.`, tone: "error" }); return; }
    setDraft(current => [...current, { id: candidate.id, label: candidate.label, kind: config.catalog.some(entry => entry.id === candidate.id) ? "catalog" : "ticker" }]);
    setMessage({ text: `${candidate.label} adicionado ao fim da faixa.`, tone: "info" });
    setQuery("");
  }
  const remove = (id: string) => { if (saving) return; setDraft(current => current.filter(item => item.id !== id)); setMessage({ text: `${labels.get(id) ?? id} removido.`, tone: "info" }); };
  const move = (index: number, step: -1 | 1) => saving ? undefined : setDraft(current => {
    const target = index + step;
    if (target < 0 || target >= current.length) return current;
    const next = [...current];
    [next[index], next[target]] = [next[target], next[index]];
    return next;
  });
  const restore = () => {
    if (saving) return;
    setDraft(config.default.map(id => ({ id, label: labels.get(id) ?? id, kind: config.catalog.some(entry => entry.id === id) ? "catalog" : "ticker" })));
    setMessage({ text: "Padrão restaurado. Salve para aplicar.", tone: "info" });
  };

  async function save() {
    setSaving(true);
    setMessage(null);
    try {
      await api("/api/market/tape/config", { items: draft.map(item => item.id) }, "PUT");
      onSaved();
      dismiss();
    } catch (reason) {
      setMessage({ text: reason instanceof Error ? reason.message : "Não foi possível salvar a faixa.", tone: "error" });
      setSaving(false);
    }
  }

  return <dialog ref={dialog} className="tape-editor" aria-labelledby={titleId} onCancel={event => { event.preventDefault(); if (!saving) dismiss(); }}>
    <header className="tape-editor-head">
      <h2 id={titleId}>Personalizar faixa de cotações</h2>
      <button type="button" className="icon-btn" aria-label="Fechar sem salvar" disabled={saving} onClick={dismiss}><Icon name="close" size={16} /></button>
    </header>
    <div className="tape-editor-body">
      <div className="tape-editor-search">
        <label htmlFor={`${titleId}-q`}>Adicionar ativo</label>
        <input id={`${titleId}-q`} type="search" value={query} autoComplete="off" disabled={saving} placeholder="Ticker ou nome: AAPL, MXRF11, Dólar, Brent" onChange={event => setQuery(event.target.value)} />
        {query.trim() && <ul className="tape-editor-results" aria-label="Resultados da busca">
          {candidates.length ? candidates.map(candidate => <li key={candidate.id}>
            <span><b>{candidate.label}</b><small>{candidate.detail}</small></span>
            <button type="button" disabled={saving || taken.has(canonicalId(candidate.id))} aria-label={taken.has(canonicalId(candidate.id)) ? `${candidate.label} já está na faixa` : `Adicionar ${candidate.label}`} onClick={() => add(candidate)}>
              {taken.has(canonicalId(candidate.id)) ? "Na faixa" : <><Icon name="plus" size={13} />Adicionar</>}
            </button>
          </li>) : <li className="tape-editor-none">Nenhum ativo encontrado para essa busca.</li>}
        </ul>}
      </div>
      {draft.length ? <ol className="tape-editor-list" aria-label="Itens da faixa, em ordem">
        {draft.map((item, index) => <li key={item.id}>
          <span className="tape-editor-name"><b>{item.label}</b>{unavailable.has(item.id) && <small> · indisponível no Yahoo</small>}</span>
          <span className="tape-editor-actions">
            <button type="button" disabled={saving || index === 0} aria-label={`Subir ${item.label}`} onClick={() => move(index, -1)}>Subir</button>
            <button type="button" disabled={saving || index === draft.length - 1} aria-label={`Descer ${item.label}`} onClick={() => move(index, 1)}>Descer</button>
            <button type="button" disabled={saving} aria-label={`Remover ${item.label}`} onClick={() => remove(item.id)}>Remover</button>
          </span>
        </li>)}
      </ol> : <p className="tape-editor-empty">A faixa está vazia. Busque um ativo acima ou restaure o padrão.</p>}
    </div>
    <div className="tape-editor-status">
      <p className="tape-editor-count" aria-live="polite">{draft.length} de {config.max} itens{full ? " · faixa cheia: remova um item para adicionar outro" : ""}</p>
      {message && <p className={`tape-editor-message is-${message.tone}`} role={message.tone === "error" ? "alert" : "status"}>{message.tone === "error" ? "! " : ""}{message.text}</p>}
    </div>
    <footer className="tape-editor-foot">
      <button type="button" onClick={restore} disabled={saving}>Restaurar padrão</button>
      <span className="tape-editor-spacer" />
      <button type="button" onClick={dismiss} disabled={saving}>Cancelar</button>
      <button type="button" className="primary" onClick={() => void save()} disabled={saving}>{saving ? "Salvando…" : "Salvar"}</button>
    </footer>
  </dialog>;
}
