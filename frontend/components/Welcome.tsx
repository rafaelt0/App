"use client";

import { Icon, PageIcon } from "./Icon";
import Link from "next/link";
import { useApp } from "./AppProvider";
import { views } from "./Shell";

const overview = [
  { href: "/screener", title: "Screener", detail: "Encontre ações por dividendos, rentabilidade, preço ou liquidez." },
  { href: "/portfolio", title: "Carteira", detail: "Escolha ações, calcule a distribuição dos pesos e avalie o desempenho histórico." },
  { href: "/simulacao", title: "Simulação", detail: "Explore cenários futuros para uma carteira calculada." },
  { href: "/noticias", title: "Notícias", detail: "Leia as matérias recentes sobre os ativos da carteira e veja o tom da cobertura." },
] as const;

const shortcut = (href: string) => views.find(view => view.href === href)?.key;

/** The /guia overview: what each tool does and the key that opens it. The boot screen owns loading. */
export default function Welcome() {
  const { openTutorial } = useApp();

  return <section className="welcome" aria-labelledby="welcome-title">
    <div className="welcome-content">
      <header className="welcome-head">
        <h1 id="welcome-title">Boas-vindas ao B3Lab</h1>
        <p>Pesquise ações da B3, compare empresas e explore cenários para sua carteira.</p>
        <div className="onboarding-actions">
          <Link className="button-link primary" href="/">Analisar ações <Icon name="arrow" /></Link>
          <button type="button" onClick={openTutorial}><Icon name="tutorial" />Ver tutorial interativo</button>
        </div>
      </header>
      <nav aria-labelledby="welcome-tools">
        <h2 id="welcome-tools" className="welcome-tools-title">Ferramentas</h2>
        <ul className="welcome-steps">
          {overview.map(item => <li key={item.href}>
            <Link href={item.href} aria-keyshortcuts={shortcut(item.href)}>
              <PageIcon href={item.href} />
              <strong>{item.title}{shortcut(item.href) && <kbd aria-hidden="true">{shortcut(item.href)}</kbd>}</strong>
              <p>{item.detail}</p>
              <Icon name="arrow" />
            </Link>
          </li>)}
        </ul>
      </nav>
    </div>
  </section>;
}
