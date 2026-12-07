"use client";

/**
 * Last resort for a failure in the root layout itself, where the app shell is unavailable.
 * It must render its own document, so the styles here stay inline and dependency-free.
 * Colors mirror the DESIGN.md tokens so the crash surface still looks like B3Lab.
 */
export default function GlobalError({ error }: { error: Error & { digest?: string } }) {
  return (
    <html lang="pt-BR">
      <body style={{ margin: 0, minHeight: "100dvh", display: "grid", placeItems: "center", background: "#0A0B0F", color: "#F3F5F9", font: "13.5px/1.6 system-ui, -apple-system, 'Segoe UI', Roboto, Arial, sans-serif", fontVariantNumeric: "tabular-nums lining-nums slashed-zero" }}>
        <main style={{ maxWidth: "34rem", padding: "2rem" }}>
          <h1 style={{ margin: "0 0 .5rem", fontSize: "1.25rem", fontWeight: 600, letterSpacing: "-.012em" }}>O B3Lab não conseguiu carregar</h1>
          <p style={{ margin: "0 0 1.25rem", color: "#C5CAD6" }}>
            A estrutura da página falhou ao iniciar. Nenhum dado salvo na sua sessão foi perdido.
          </p>
          <button type="button" onClick={() => window.location.reload()} style={{ padding: ".6rem 1rem", border: 0, borderRadius: 8, background: "#8B93FF", color: "#0E1015", font: "inherit", fontWeight: 600, cursor: "pointer" }}>
            Recarregar a página
          </button>
          {error.digest && <p style={{ margin: "1.25rem 0 0", color: "#9AA2B4", fontSize: 12 }}>Referência do erro: {error.digest}</p>}
        </main>
      </body>
    </html>
  );
}
