import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import type { ReactNode } from "react";
import AppProvider from "../components/AppProvider";
import { themeBootScript } from "../lib/themes";
import "./globals.css";

const ibmPlexSans = localFont({
  src: "./fonts/ibm-plex-sans-latin.woff2",
  weight: "400 700",
  style: "normal",
  display: "swap",
  variable: "--font-ibm-plex-sans",
});

const ibmPlexMono = localFont({
  src: [
    { path: "./fonts/ibm-plex-mono-latin-400.woff2", weight: "400", style: "normal" },
    { path: "./fonts/ibm-plex-mono-latin-500.woff2", weight: "500", style: "normal" },
    { path: "./fonts/ibm-plex-mono-latin-600.woff2", weight: "600", style: "normal" },
  ],
  display: "swap",
  variable: "--font-ibm-plex-mono",
});

export const metadata: Metadata = {
  title: { default: "B3Lab | Análise quantitativa de ações", template: "%s | B3Lab" },
  description: "Fundamentos, portfólio, simulação, notícias e screener da B3.",
  icons: { icon: "/favicon.svg" },
};

/** viewport-fit=cover lets the bottom tab bar and drawers pad themselves with env(safe-area-inset-*). */
export const viewport: Viewport = { width: "device-width", initialScale: 1, viewportFit: "cover" };

export default function RootLayout({ children }: { children: ReactNode }) {
  // The boot script applies a saved palette before first paint; the DOM attribute wins over the server default.
  return <html lang="pt-BR" className={`${ibmPlexSans.variable} ${ibmPlexMono.variable}`} suppressHydrationWarning><head><script dangerouslySetInnerHTML={{ __html: themeBootScript }} /></head><body><AppProvider>{children}</AppProvider></body></html>;
}
