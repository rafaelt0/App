"use client";

import type { ReactNode } from "react";
import { Icon } from "./Icon";
import { BrandMark } from "./Shell";

export type BootStatus = "pending" | "done" | "failed";
/** Real progress of the two bootstrap requests; nothing here is estimated or timed. */
export type BootProgress = { session: BootStatus; selection: number; assets: BootStatus; assetCount: number };
export const initialBoot: BootProgress = { session: "pending", selection: 0, assets: "pending", assetCount: 0 };

const count = (value: number) => value.toLocaleString("pt-BR");

function Step({ label, status, done }: { label: string; status: BootStatus; done: ReactNode }) {
  return <li className="boot-step" data-state={status}>
    {status === "pending" ? <span className="loading-ring" aria-hidden="true" />
      : <span className="boot-glyph" aria-hidden="true"><Icon name={status === "done" ? "check" : "error"} size={14} /></span>}
    <span className="boot-label">{label}</span>
    <span className="boot-detail">{status === "pending" ? "Carregando…" : status === "done" ? done : "Não carregou"}</span>
  </li>;
}

/** First paint of every visit: the mark's blocks fill in by weight while the session and the asset list load, each with its own status. */
export default function Boot({ progress, error, onRetry }: { progress: BootProgress; error: string | null; onRetry: () => void }) {
  const selection = progress.selection
    ? <><span className="num">{count(progress.selection)}</span> {progress.selection === 1 ? "ativo" : "ativos"} na seleção</>
    : "Pronta";
  return <section className="boot" aria-labelledby="boot-title" aria-busy={!error}>
    <div className="boot-inner">
      <BrandMark className="boot-mark" />
      <h1 id="boot-title" className="boot-word"><b>B3</b>Lab</h1>
      <p className="boot-lede">Pesquise ações da B3, compare empresas e explore cenários para sua carteira.</p>
      <ol className="boot-steps" aria-label="Preparação" aria-live="polite">
        <Step label="Sessão" status={progress.session} done={selection} />
        <Step label="Lista de ativos" status={progress.assets} done={<><span className="num">{count(progress.assetCount)}</span> ativos</>} />
      </ol>
      {error && <div className="boot-error" role="alert">
        <p><strong>Não foi possível abrir o B3Lab.</strong> {error}</p>
        <button type="button" onClick={onRetry}><Icon name="refresh" />Tentar novamente</button>
      </div>}
    </div>
  </section>;
}
