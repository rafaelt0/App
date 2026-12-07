"use client";

import { useCallback, useDeferredValue, useEffect, useMemo, useState } from "react";
import { MAX_SELECTION, useApp, type Stock } from "../components/AppProvider";
import { searchUniverse } from "./home";
import {
  filterAndRankStocks,
  paginateItems,
  parseBatchTickers,
  sortStocks,
  type BatchParseResult,
  type PickerFilter,
} from "./tickerSearch";

type Options = {
  selection: readonly string[];
  pageSize?: number;
  enabled?: boolean;
};

export type AssetPickerState = {
  query: string;
  setQuery: (next: string) => void;
  clearQuery: () => void;
  filter: PickerFilter;
  setFilter: (next: PickerFilter) => void;
  watchlist: readonly string[];
  searching: boolean;
  settling: boolean;
  items: Stock[];
  total: number;
  page: number;
  totalPages: number;
  startIndex: number;
  nextPage: () => void;
  prevPage: () => void;
  setPage: (next: number) => void;
  batch: BatchParseResult<Stock> | null;
  isFull: boolean;
};

export function useAssetPicker({ selection, pageSize = 10, enabled = true }: Options): AssetPickerState {
  const { stocks, session, upsertStocks } = useApp();
  const [query, setQueryRaw] = useState("");
  const [filter, setFilterRaw] = useState<PickerFilter>("");
  const [page, setPageRaw] = useState(1);
  const [remote, setRemote] = useState<Stock[]>([]);
  const [searching, setSearching] = useState(false);

  const watchlist = useMemo(() => session?.watchlist ?? [], [session?.watchlist]);
  const ordered = useMemo(() => sortStocks(stocks, "liquidity"), [stocks]);

  // If the user unstars their last favorite while viewing Favoritos, fall back to Todos cleanly.
  const effectiveFilter: PickerFilter = filter === "favorites" && watchlist.length === 0 ? "" : filter;

  const batch = useMemo(
    () => parseBatchTickers(query, ordered, selection, MAX_SELECTION),
    [query, ordered, selection],
  );

  useEffect(() => {
    const trimmed = query.trim();
    if (!enabled || trimmed.length < 2 || batch || effectiveFilter === "favorites") {
      setRemote([]);
      setSearching(false);
      return;
    }
    let active = true;
    setSearching(true);
    const assetClass = effectiveFilter === "" ? "" : effectiveFilter;
    const timer = window.setTimeout(() => {
      searchUniverse(trimmed, assetClass)
        .then(response => {
          if (!active) return;
          upsertStocks(response.items);
          setRemote(response.items.map(item => ({ ...item, liquidity: null })));
        })
        .catch(() => {
          if (active) setRemote([]);
        })
        .finally(() => {
          if (active) setSearching(false);
        });
    }, 220);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [query, effectiveFilter, enabled, batch, upsertStocks]);

  const deferredQuery = useDeferredValue(query);
  const allMatches = useMemo(
    () => filterAndRankStocks(ordered, deferredQuery, effectiveFilter, watchlist, remote),
    [ordered, deferredQuery, effectiveFilter, watchlist, remote],
  );

  const slice = useMemo(
    () => paginateItems(allMatches, page, pageSize),
    [allMatches, page, pageSize],
  );

  const setQuery = useCallback((next: string) => {
    setQueryRaw(next);
    setPageRaw(1);
  }, []);

  const clearQuery = useCallback(() => {
    setQueryRaw("");
    setPageRaw(1);
  }, []);

  const setFilter = useCallback((next: PickerFilter) => {
    setFilterRaw(next);
    setPageRaw(1);
  }, []);

  const setPage = useCallback((next: number) => {
    setPageRaw(Math.max(1, Math.min(next, slice.totalPages)));
  }, [slice.totalPages]);

  const nextPage = useCallback(() => {
    setPageRaw(current => Math.min(current + 1, slice.totalPages));
  }, [slice.totalPages]);

  const prevPage = useCallback(() => {
    setPageRaw(current => Math.max(1, current - 1));
  }, []);

  return {
    query,
    setQuery,
    clearQuery,
    filter: effectiveFilter,
    setFilter,
    watchlist,
    searching,
    settling: query !== deferredQuery,
    items: slice.items,
    total: slice.total,
    page: slice.page,
    totalPages: slice.totalPages,
    startIndex: slice.startIndex,
    nextPage,
    prevPage,
    setPage,
    batch,
    isFull: selection.length >= MAX_SELECTION,
  };
}
