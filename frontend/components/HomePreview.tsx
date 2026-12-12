"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { createContext, useLayoutEffect } from "react";

const designs = [
  { id: "atlas", name: "Atlas" },
  { id: "caderno", name: "Caderno" },
] as const;

export type Preview = typeof designs[number]["id"];
export const PreviewContext = createContext<Preview | undefined>(undefined);

// Keep the query reader inside a small Suspense boundary so the desk can still prerender.
export function HomePreview({ onChange }: { onChange: (value?: Preview) => void }) {
  const query = useSearchParams();
  const current = designs.find(item => item.id === query.get("preview"));
  useLayoutEffect(() => onChange(current?.id), [current, onChange]);
  if (!current) return null;

  return <nav className="preview-switch" aria-label="Protótipos da página inicial">
    <span>Prévia</span>
    {designs.map(({ id, name }) => <Link key={id} href={`/?preview=${id}`}
      aria-current={id === current.id ? "page" : undefined}>{name}</Link>)}
    <Link href="/">Original</Link>
  </nav>;
}
