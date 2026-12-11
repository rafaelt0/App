"use client";

import { Icon } from "./Icon";
import { useEffect, useId, useRef, useState } from "react";
import { ASSET_CLASS_FILTERS, assetBadge, clampActiveIndex, type PickerFilter } from "../lib/tickerSearch";
import { useAssetPicker } from "../lib/useAssetPicker";
import { MAX_SELECTION, useApp, type Stock } from "./AppProvider";
import StockLogo from "./StockLogo";
import { formatCompactValue } from "./ui";

type Props = {
  selection: readonly string[];
  action: "Analisar" | "Adicionar";
  disabled?: boolean;
  onChoose: (ticker: string) => void;
  onRemove?: (ticker: string) => void;
  onChooseMany?: (tickers: string[]) => void;
};

export default function StockPicker({ selection, action, disabled, onChoose, onRemove, onChooseMany }: Props) {
  const { toggleFavorite, upsertStocks } = useApp();
  const id = useId();
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const [open, setOpen] = useState(false);
  const [index, setIndex] = useState(-1);
  const [favoriteError, setFavoriteError] = useState<string | null>(null);

  const picker = useAssetPicker({ selection, pageSize: 10, enabled: open && !disabled });
  const items = picker.items;
  const settling = picker.settling;
  const hasBatch = Boolean(picker.batch && picker.batch.addable.length > 0 && onChooseMany);
  const optionCount = (hasBatch ? 1 : 0) + items.length;
  const active = clampActiveIndex(index, optionCount);
  const expanded = open && optionCount > 0;

  useEffect(() => {
    function focus() {
      input.current?.focus();
      input.current?.select();
      if (!disabled) setOpen(true);
    }
    window.addEventListener("b3lab:focus-picker", focus);
    return () => window.removeEventListener("b3lab:focus-picker", focus);
  }, [disabled]);

  function move(next: number) {
    if (!optionCount) return;
    const position = Math.max(0, Math.min(next, optionCount - 1));
    setOpen(true);
    setIndex(position);
    list.current?.children[position]?.scrollIntoView({ block: "nearest" });
  }

  function applyFilter(next: PickerFilter) {
    picker.setFilter(next);
    setIndex(-1);
    input.current?.focus();
  }

  function chooseBatch(viaKeyboard = false) {
    if (disabled || !picker.batch || !picker.batch.addable.length || !onChooseMany) return;
    upsertStocks(picker.batch.addable);
    onChooseMany(picker.batch.addable.map(item => item.ticker));
    picker.clearQuery();
    setIndex(-1);
    if (viaKeyboard) input.current?.focus();
  }

  function chooseStock(stock: Stock, viaKeyboard = false) {
    if (disabled) return;
    const selected = selection.includes(stock.ticker);
    if (selected) {
      if (!onRemove) return;
      onRemove(stock.ticker);
    } else {
      if (picker.isFull) return;
      upsertStocks([stock]);
      onChoose(stock.ticker);
    }
    if (viaKeyboard && picker.query) {
      window.requestAnimationFrame(() => input.current?.select());
    }
  }

  function openPicker() {
    if (!disabled) setOpen(true);
  }

  const filterPills: { key: PickerFilter; label: string }[] = [
    ASSET_CLASS_FILTERS[0],
    ...(picker.watchlist.length ? [{ key: "favorites" as const, label: `Favoritos (${picker.watchlist.length})` }] : []),
    ...ASSET_CLASS_FILTERS.slice(1),
  ];

  return (
    <div
      className="stock-picker"
      onBlur={event => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOpen(false);
      }}
    >
      <label htmlFor={id}>{action === "Analisar" ? "Qual ativo você quer analisar?" : "Adicionar ativos"}</label>
      <div className="picker-input-wrap">
        <input
          ref={input}
          id={id}
          type="search"
          role="combobox"
          autoComplete="off"
          spellCheck={false}
          readOnly={disabled}
          aria-disabled={disabled}
          aria-autocomplete="list"
          aria-expanded={expanded}
          aria-controls={expanded ? `${id}-matches` : undefined}
          aria-activedescendant={expanded && active >= 0 ? `${id}-option-${active}` : undefined}
          aria-keyshortcuts="/"
          placeholder="Código, empresa ou lista"
          value={picker.query}
          onFocus={openPicker}
          onClick={openPicker}
          onChange={event => {
            picker.setQuery(event.target.value);
            setOpen(true);
            setIndex(-1);
          }}
          onKeyDown={event => {
            if (event.key === "Escape") {
              event.preventDefault();
              if (open) { setOpen(false); setIndex(-1); }
              else if (picker.query) { picker.clearQuery(); }
              return;
            }
            if (disabled) return;
            if (event.key === "ArrowDown" && optionCount) {
              event.preventDefault();
              move(open ? active + 1 : 0);
            } else if (event.key === "ArrowUp" && optionCount) {
              event.preventDefault();
              move(active < 0 ? optionCount - 1 : active - 1);
            } else if (event.key === "PageDown" && open && picker.page < picker.totalPages) {
              event.preventDefault();
              picker.nextPage();
            } else if (event.key === "PageUp" && open && picker.page > 1) {
              event.preventDefault();
              picker.prevPage();
            } else if (event.key === "Enter" && expanded && (active >= 0 || picker.query.trim())) {
              event.preventDefault();
              if (settling) return;
              const target = Math.max(0, active);
              if (hasBatch && target === 0) {
                chooseBatch(true);
              } else {
                const stock = items[hasBatch ? target - 1 : target];
                if (stock) chooseStock(stock, true);
              }
            }
          }}
        />
        {!disabled && <kbd className="picker-kbd" aria-hidden="true">/</kbd>}
        {picker.query && !disabled && (
          <button
            type="button"
            className="picker-clear"
            aria-label="Limpar busca"
            onMouseDown={event => event.preventDefault()}
            onClick={() => {
              picker.clearQuery();
              setIndex(-1);
              input.current?.focus();
            }}
          >
            <Icon name="close" size={14} />
          </button>
        )}
      </div>

      {open && (
        <div className="stock-picker-dropdown">
          <div className="picker-cats" role="group" aria-label="Filtrar por classe de ativo">
            {filterPills.map(item => (
              <button
                type="button"
                key={item.key || "all"}
                aria-pressed={picker.filter === item.key}
                onMouseDown={event => event.preventDefault()}
                onClick={() => applyFilter(item.key)}
              >
                {item.label}
              </button>
            ))}
          </div>

          {favoriteError && (
            <p className="picker-full-note" role="alert">
              {favoriteError}
            </p>
          )}
          {picker.isFull && (
            <p className="picker-full-note" role="status">
              Seleção cheia ({MAX_SELECTION}/{MAX_SELECTION}) — desmarque um ativo (✓) para adicionar outro.
            </p>
          )}

          {expanded ? (
            <ul ref={list} className="stock-picker-options" id={`${id}-matches`} role="listbox" aria-label="Ativos encontrados" aria-busy={settling || undefined}>
              {hasBatch && picker.batch && (
                <li
                  key="__batch__"
                  id={`${id}-option-0`}
                  role="option"
                  aria-selected={active === 0}
                  className="picker-batch"
                  onMouseMove={() => { if (active !== 0) setIndex(0); }}
                  onMouseDown={event => event.preventDefault()}
                  onClick={() => chooseBatch(false)}
                >
                  <span className="picker-mark" aria-hidden="true">+</span>
                  <span className="stock-picker-company">
                    <b>
                      Adicionar {picker.batch.addable.length} {picker.batch.addable.length === 1 ? "ativo" : "ativos"}
                    </b>
                    <span>
                      {picker.batch.addable.map(s => s.ticker).join(", ")}
                      {picker.batch.truncatedCount > 0 ? ` (+${picker.batch.truncatedCount} acima do limite)` : ""}
                    </span>
                  </span>
                  <span className="stock-picker-action">Adicionar todos</span>
                </li>
              )}

              {items.map((stock, idx) => {
                const position = (hasBatch ? 1 : 0) + idx;
                const selected = selection.includes(stock.ticker);
                const favorite = picker.watchlist.includes(stock.ticker);
                const rowDisabled = Boolean(disabled || (!selected && picker.isFull) || (selected && !onRemove));
                return (
                  <li
                    key={stock.ticker}
                    id={`${id}-option-${position}`}
                    role="option"
                    aria-selected={active === position}
                    aria-disabled={rowDisabled || undefined}
                    className={selected ? "is-selected" : undefined}
                    onMouseMove={() => { if (active !== position) setIndex(position); }}
                    onMouseDown={event => event.preventDefault()}
                    onClick={() => chooseStock(stock, false)}
                  >
                    <StockLogo ticker={stock.ticker} company={stock.company} size={24} />
                    <span className="stock-picker-company">
                      <b>
                        <span className="picker-mark" aria-hidden="true"><Icon name={selected ? "check" : "plus"} size={14} /></span>
                        {stock.ticker} <small className="asset-badge">{assetBadge(stock)}</small>
                      </b>
                      <span>{stock.company || stock.sector || "Ativo"}</span>
                    </span>
                    <span className="stock-picker-meta">
                      <span className="stock-picker-liq" title="Volume financeiro médio diário em 2 meses">
                        {stock.liquidity === null ? stock.currency ?? "—" : formatCompactValue(stock.liquidity, "money", 1)}
                      </span>
                      <span className="stock-picker-action">{selected ? "Remover" : action}</span>
                      <button
                        type="button"
                        className="cmd-star"
                        tabIndex={-1}
                        aria-pressed={favorite}
                        aria-label={favorite ? `Remover ${stock.ticker} dos favoritos` : `Adicionar ${stock.ticker} aos favoritos`}
                        onMouseDown={event => event.preventDefault()}
                        onClick={event => {
                          event.stopPropagation();
                          setFavoriteError(null);
                          void toggleFavorite(stock.ticker).catch(reason => {
                            setFavoriteError(reason instanceof Error ? reason.message : "Não foi possível atualizar favoritos.");
                          });
                        }}
                      >
                        <Icon name="star" filled={favorite} />
                      </button>
                    </span>
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="stock-picker-options stock-picker-empty" role="status">
              {picker.searching || settling ? "Buscando ativos…" : "Nenhum ativo disponível para essa busca."}
            </p>
          )}

          <div className="picker-pager">
            <span className="picker-pager-info">
              {picker.searching ? "Buscando…" : `${picker.total} ${picker.total === 1 ? "ativo" : "ativos"}`}
              {picker.totalPages > 1 ? ` · Pág. ${picker.page}/${picker.totalPages}` : ""}
            </span>
            {picker.totalPages > 1 && (
              <span className="picker-pager-nav">
                <button
                  type="button"
                  disabled={picker.page <= 1}
                  onMouseDown={event => event.preventDefault()}
                  onClick={() => { picker.prevPage(); input.current?.focus(); }}
                >
                  ← Anterior
                </button>
                <button
                  type="button"
                  disabled={picker.page >= picker.totalPages}
                  onMouseDown={event => event.preventDefault()}
                  onClick={() => { picker.nextPage(); input.current?.focus(); }}
                >
                  Próxima →
                </button>
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
