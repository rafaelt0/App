"use client";

import { useEffect, useId, useRef, useState } from "react";
import { setTheme, THEMES, useTheme, type ThemeId } from "../lib/theme";

/** Status-bar palette picker. The choice is saved in this browser only. */
export default function ThemeSwitcher() {
  const theme = useTheme();
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLSpanElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const id = useId();
  const active = THEMES.find(item => item.id === theme) ?? THEMES[0];

  // The tab icon follows the palette; layout metadata serves the Clássico file by default.
  useEffect(() => {
    const href = theme === "classico" ? "/favicon.svg" : `/favicon-${theme}.svg`;
    document.querySelectorAll<HTMLLinkElement>('link[rel~="icon"]').forEach(link => { link.href = href; });
  }, [theme]);

  useEffect(() => {
    if (!open) return;
    const onPointer = (event: PointerEvent) => { if (!root.current?.contains(event.target as Node)) setOpen(false); };
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setOpen(false);
      button.current?.focus();
    };
    document.addEventListener("pointerdown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("pointerdown", onPointer); document.removeEventListener("keydown", onKey); };
  }, [open]);

  return <span className="theme-switch" ref={root}>
    <button ref={button} type="button" className="status-link theme-trigger" aria-expanded={open} aria-controls={id} onClick={() => setOpen(value => !value)}>
      Tema: {active.label}
    </button>
    {open && <fieldset className="theme-pop" id={id}>
      <legend>Paleta de cores</legend>
      {THEMES.map(item => <label key={item.id} className="theme-option">
        <input type="radio" name={`${id}-theme`} value={item.id} checked={item.id === theme} onChange={() => setTheme(item.id as ThemeId)} />
        <span className="theme-chips" aria-hidden="true">{item.swatches.map(color => <i key={color} style={{ background: color }} />)}</span>
        <span className="theme-text"><b>{item.label}</b><small>{item.description}</small></span>
      </label>)}
      <p className="theme-note">Salvo neste navegador. Alta e queda seguem verde e vermelho, sempre com ▲ ou ▼.</p>
    </fieldset>}
  </span>;
}
