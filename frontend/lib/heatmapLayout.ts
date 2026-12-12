/** Where a heatmap block draws its logo: stacked above the text, inline beside the ticker, or not at all. */
export type LogoLayout = { size: number; placement: "stack" | "inline" | "none" };

const INLINE_SIZE = 14;
const INLINE_GAP = 4;
const BODY_PADDING = 6;
/** Rough width of one ticker glyph relative to its font size. */
const GLYPH_WIDTH = 0.62;

/** Logo for a block of `w`×`h` px showing a ticker of `tickerLength` characters at `font` px; text always keeps its room. */
export function logoLayout(w: number, h: number, tickerLength: number, font: number): LogoLayout {
  if (w >= 64 && h >= 64) {
    const size = Math.round(Math.min(24, Math.max(16, Math.min(w, h) / 3.6)));
    // Logo, ticker line, change line, gaps and padding must all fit in the height.
    if (h >= size + font * 1.75 + 10) return { size, placement: "stack" };
  }
  if (w >= 43 && h >= 30 && w >= tickerLength * font * GLYPH_WIDTH + INLINE_SIZE + INLINE_GAP + BODY_PADDING) {
    return { size: INLINE_SIZE, placement: "inline" };
  }
  return { size: 0, placement: "none" };
}
