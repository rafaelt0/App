import "./atlas.css";
import type { PreviewSlots } from "./types";

/** Atlas Setorial: the sector map leads the page, research follows it, and market context closes it. */
export default function Atlas({ monitor, result, sectors, macro, headlines, hasSelection }: PreviewSlots) {
  return <div className="atlas" data-selection={hasSelection ? "true" : "false"}>
    <div className="atlas-map">{sectors}</div>
    <div className="atlas-desk">
      {monitor}
      {result}
    </div>
    <div className="atlas-annex">
      {macro}
      {headlines}
    </div>
  </div>;
}
