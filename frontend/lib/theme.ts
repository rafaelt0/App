"use client";

import { useSyncExternalStore } from "react";
import { DEFAULT_THEME, STORAGE_KEY, THEME_EVENT as EVENT, themeIds as ids, type ThemeId } from "./themes";

export { THEMES, DEFAULT_THEME, type ThemeId } from "./themes";

function current(): ThemeId {
  const value = document.documentElement.dataset.theme;
  return value && ids.has(value) ? value as ThemeId : DEFAULT_THEME;
}

export function setTheme(id: ThemeId): void {
  const root = document.documentElement;
  if (id === DEFAULT_THEME) delete root.dataset.theme;
  else root.dataset.theme = id;
  try { localStorage.setItem(STORAGE_KEY, id); } catch { /* private mode: the choice lasts this page view */ }
  colorCache = null;
  window.dispatchEvent(new Event(EVENT));
}

function subscribe(onChange: () => void): () => void {
  const onStorage = (event: StorageEvent) => {
    if (event.key !== STORAGE_KEY) return;
    const next = event.newValue && ids.has(event.newValue) ? event.newValue as ThemeId : DEFAULT_THEME;
    if (next !== current()) setTheme(next);
  };
  window.addEventListener(EVENT, onChange);
  window.addEventListener("storage", onStorage);
  return () => { window.removeEventListener(EVENT, onChange); window.removeEventListener("storage", onStorage); };
}

export function useTheme(): ThemeId {
  return useSyncExternalStore(subscribe, current, () => DEFAULT_THEME);
}

/*
 * Plotly draws SVG and cannot read CSS variables. Server figures carry the default
 * (Clássico) hex values from utils/charts.py; each maps to the token it copies, so a
 * figure follows the active theme. Alpha is kept, so rgba fills keep their weight.
 */
const DEFAULT_TO_TOKEN: Record<string, string> = {
  "106,160,255": "--brand-primary",
  "56,189,248": "--brand-secondary",
  "245,158,11": "--brand-accent",
  "240,82,82": "--brand-danger",
  "167,139,250": "--brand-info",
  "34,197,94": "--brand-positive",
  "250,250,250": "--text-primary",
  "212,212,216": "--text-secondary",
  "161,161,170": "--text-muted",
  "107,107,118": "--border-strong",
  "56,56,63": "--line-2",
  "9,9,11": "--surface-app",
  "17,17,20": "--surface-canvas",
  "24,24,28": "--surface-panel",
  "42,42,49": "--surface-raised",
  "159,194,254": "--brand-300",
  "20,40,75": "--brand-950",
  "76,126,214": "--brand-600",
  "222,234,255": "--brand-100",
};

let colorCache: Map<string, string> | null = null;
let probe: HTMLSpanElement | null = null;

/** Resolves any CSS color (var(), color-mix(), hex) to the rgb() string the browser computes. */
function computeColor(value: string): string | null {
  if (!probe) {
    probe = document.createElement("span");
    probe.style.display = "none";
    document.body.appendChild(probe);
  }
  probe.style.color = "";
  probe.style.color = value;
  if (!probe.style.color) return null;
  return getComputedStyle(probe).color;
}

function rgbTriple(value: string): [string, number] | null {
  const hex = /^#([0-9a-f]{6})$/i.exec(value);
  if (hex) {
    const n = parseInt(hex[1], 16);
    return [`${n >> 16},${(n >> 8) & 255},${n & 255}`, 1];
  }
  const rgb = /^rgba?\(\s*(\d+)\s*,?\s*(\d+)\s*,?\s*(\d+)\s*(?:[,/]\s*([\d.]+%?))?\s*\)$/i.exec(value);
  if (!rgb) return null;
  const alpha = rgb[4] === undefined ? 1 : rgb[4].endsWith("%") ? parseFloat(rgb[4]) / 100 : parseFloat(rgb[4]);
  return [`${rgb[1]},${rgb[2]},${rgb[3]}`, alpha];
}

function themedColor(value: string): string {
  if (!colorCache) colorCache = new Map();
  const cached = colorCache.get(value);
  if (cached !== undefined) return cached;
  let result = value;
  if (value.includes("var(")) {
    result = computeColor(value) ?? value;
  } else {
    const parsed = rgbTriple(value.trim());
    const token = parsed && DEFAULT_TO_TOKEN[parsed[0]];
    if (parsed && token) {
      const resolved = computeColor(`var(${token})`);
      const triple = resolved && rgbTriple(resolved);
      if (triple) result = parsed[1] >= 1 ? `rgb(${triple[0]})` : `rgba(${triple[0]},${parsed[1]})`;
    }
  }
  colorCache.set(value, result);
  return result;
}

const colorLike = /^(#[0-9a-f]{6}$|rgba?\(|var\()/i;

/** Returns a deep copy with every palette color swapped for the active theme's value. */
export function themeColors<T>(value: T): T {
  if (typeof document === "undefined") return value;
  const walk = (node: unknown): unknown => {
    if (typeof node === "string") return colorLike.test(node) ? themedColor(node) : node;
    if (Array.isArray(node)) {
      if (node.length && typeof node[0] === "number") return node;
      return node.map(walk);
    }
    if (node && typeof node === "object" && !ArrayBuffer.isView(node)) {
      return Object.fromEntries(Object.entries(node).map(([key, child]) => [key, walk(child)]));
    }
    return node;
  };
  return walk(value) as T;
}
