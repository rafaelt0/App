"use client";

import { useEffect, useState } from "react";
import type { PreviewSlots } from "./types";
import "./caderno.css";

const sheetDate = new Intl.DateTimeFormat("pt-BR", { weekday: "long", day: "numeric", month: "long", year: "numeric", timeZone: "America/Sao_Paulo" });
const isoDate = new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo" });

/**
 * Caderno de Pesquisa: a pale research notebook. Search is the first entry on the sheet,
 * market notes sit in the margin, findings take the full width once a selection exists
 * and the sector map closes the page as an appendix. Every slot renders exactly once.
 */
export default function Caderno({ monitor, result, sectors, macro, headlines, hasSelection }: PreviewSlots) {
  // The date is read after mount so server and client markup always match.
  const [today, setToday] = useState<Date | null>(null);
  useEffect(() => setToday(new Date()), []);

  return <div className="caderno" data-state={hasSelection ? "estudo" : "branco"}>
    <p className="caderno-folio">
      {today && <time dateTime={isoDate.format(today)}>{sheetDate.format(today)}</time>}
      <span>{hasSelection ? "Seleção em estudo" : "Comece buscando um código, empresa ou setor"}</span>
    </p>
    <section className="caderno-entry" aria-label="Busca e seleção de ativos">{monitor}</section>
    <aside className="caderno-margin" aria-label="Notas de mercado">{macro}{headlines}</aside>
    {result ? <section className="caderno-findings" aria-label="Resultados da análise">{result}</section> : null}
    <section className="caderno-appendix" aria-label="Mapa setorial">{sectors}</section>
  </div>;
}
