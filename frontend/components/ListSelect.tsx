"use client";

import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import { jumpByLetter, moveIndex } from "../lib/listSelect";

type Option = { value: string; label: string };

/** Self-drawn single-select list: the native popup does not show long lists in some Chromium/Wayland setups. */
export default function ListSelect({ label, value, options, onChange }: { label: string; value: string; options: Option[]; onChange: (value: string) => void }) {
  const id = useId();
  const root = useRef<HTMLSpanElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const selected = Math.max(0, options.findIndex(option => option.value === value));
  const [active, setActive] = useState(selected);
  const [place, setPlace] = useState({ up: false, right: false, left: 0, maxWidth: 320, maxHeight: 320 });
  const list = useRef<HTMLUListElement>(null);
  const optionId = (index: number) => `${id}-${index}`;

  useEffect(() => {
    if (!open) return;
    const close = (event: PointerEvent) => { if (!root.current?.contains(event.target as Node)) setOpen(false); };
    // Placement is measured on open, so a viewport change (resize, rotation) closes the list.
    const dismiss = () => setOpen(false);
    document.addEventListener("pointerdown", close);
    window.addEventListener("resize", dismiss);
    return () => { document.removeEventListener("pointerdown", close); window.removeEventListener("resize", dismiss); };
  }, [open]);

  const signature = options.map(option => option.value).join("\n");
  useEffect(() => { setOpen(false); }, [signature]);
  // Keep the active option visible by scrolling the list itself, never the page.
  const reveal = (index: number) => {
    const box = list.current, item = box?.children[index] as HTMLElement | undefined;
    if (!box || !item) return;
    if (item.offsetTop < box.scrollTop) box.scrollTop = item.offsetTop;
    else if (item.offsetTop + item.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = item.offsetTop + item.offsetHeight - box.clientHeight;
  };
  useEffect(() => { reveal(active); }, [open, active]);
  // A keypress that keeps the same option (End twice after scrolling away) still brings it back into view.
  const navigate = (next: number) => { if (next === active) reveal(next); else setActive(next); };

  const show = () => {
    const rect = button.current?.getBoundingClientRect();
    if (rect) {
      // Open downward when the full list fits below, else toward the roomier side, capped to that side's room
      // (4px gap + 8px margin). Align to the control's left edge when 320px fits; otherwise to its right edge.
      const full = Math.min(320, window.innerHeight * 0.6), below = window.innerHeight - rect.bottom - 12, above = rect.top - 12;
      const up = below < full && above > below;
      const right = window.innerWidth - rect.left - 8 < 320;
      setPlace({ up, right, left: button.current?.offsetLeft ?? 0, maxWidth: right ? Math.max(rect.width, Math.min(320, rect.right - 8)) : 320, maxHeight: Math.max(0, Math.min(full, up ? above : below)) });
    }
    // Safari does not focus a clicked button; the keyboard keeps working after a mouse open.
    button.current?.focus({ preventScroll: true });
    setActive(selected); setOpen(true);
  };
  const pick = (index: number) => { setOpen(false); button.current?.focus(); if (options[index] && options[index].value !== value) onChange(options[index].value); };

  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    const { key } = event;
    if (!open) {
      if (key === "Enter" || key === " " || key === "ArrowDown" || key === "ArrowUp") { event.preventDefault(); show(); }
      return;
    }
    if (key === "Escape") { event.preventDefault(); setOpen(false); }
    else if (key === "Tab") setOpen(false);
    else if (key === "Enter" || key === " ") { event.preventDefault(); pick(active); }
    else if (["ArrowDown", "ArrowUp", "Home", "End"].includes(key)) { event.preventDefault(); navigate(moveIndex(active, key, options.length)); }
    else if (key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey) { event.preventDefault(); navigate(jumpByLetter(options.map(option => option.label), active, key)); }
  };

  return <span className="list-select" ref={root} onBlur={event => { if (!root.current?.contains(event.relatedTarget as Node | null)) setOpen(false); }}>
    <span className="list-select-label">{label}</span>
    <button ref={button} type="button" role="combobox" aria-haspopup="listbox" aria-expanded={open} aria-label={label} aria-controls={open ? `${id}-list` : undefined}
      aria-activedescendant={open ? optionId(active) : undefined} onClick={() => (open ? setOpen(false) : show())} onKeyDown={onKeyDown}>
      <span>{options[selected]?.label}</span>
    </button>
    {open && <ul ref={list} id={`${id}-list`} role="listbox" aria-label={label} data-up={place.up || undefined} data-right={place.right || undefined} style={{ maxWidth: place.maxWidth, maxHeight: place.maxHeight, left: place.right ? undefined : place.left }} onMouseDown={event => event.preventDefault()}>
      {options.map((option, index) => <li key={option.value} id={optionId(index)} role="option" aria-selected={index === selected}
        data-active={index === active || undefined} onPointerMove={event => { if (event.pointerType !== "touch" && (event.movementX || event.movementY)) setActive(index); }} onClick={() => pick(index)}>
        <span className="list-select-check" aria-hidden="true">{index === selected ? "✓" : ""}</span>{option.label}
      </li>)}
    </ul>}
  </span>;
}
