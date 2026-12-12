/* Palette list and pre-paint script. No React here: the root layout (a Server Component) imports it. */
/** Palettes defined in globals.css as :root[data-theme] blocks; "classico" is the unmarked default (:root). */
export const THEMES = [
  { id: "classico", label: "Clássico", description: "Preto neutro com azul, o padrão do B3Lab.", swatches: ["#111114", "#6AA0FF", "#F59E0B", "#38BDF8"] },
  { id: "ipe", label: "Ipê", description: "Sombra de folhagem com ipê-roxo e ipê-amarelo.", swatches: ["#121813", "#F08BC6", "#F4C542", "#6CC4E4"] },
  { id: "cedulas", label: "Cédulas", description: "Tintas do Real: azul da nota de 100 e laranja da de 20.", swatches: ["#0D1320", "#FF9F55", "#E6C579", "#66B6F5"] },
] as const;

export type ThemeId = (typeof THEMES)[number]["id"];
export const DEFAULT_THEME: ThemeId = "classico";
export const STORAGE_KEY = "b3lab-theme";
export const THEME_EVENT = "b3lab-theme";
export const themeIds = new Set<string>(THEMES.map(theme => theme.id));

/** Runs in <head> before first paint so a saved theme never flashes the default. */
export const themeBootScript = `try{var t=localStorage.getItem("${STORAGE_KEY}");if(t&&t!=="${DEFAULT_THEME}"&&${JSON.stringify([...themeIds])}.indexOf(t)>=0)document.documentElement.dataset.theme=t}catch(e){}`;
