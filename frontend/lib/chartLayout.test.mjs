import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { chartBand, computeChartMetrics } from "./chartLayout.ts";

const lineChart = {
  baseHeight: 420,
  isHorizontalBar: false,
  horizontalRows: 0,
  hasLastValueTags: true,
  hasLegend: true,
};

describe("desktop layout", () => {
  it("preserves the existing height, margins and tags at 900px", () => {
    const metrics = computeChartMetrics({ ...lineChart, width: 900 });
    assert.equal(metrics.height, 420);
    assert.equal(metrics.showLastValueTags, true);
    assert.deepEqual(metrics.margin, { l: 8, r: 68, b: 36, t: 30, pad: 2 });
    assert.equal(metrics.legendY, 1);
  });

  it("leaves the right margin plain when there are no last-value tags", () => {
    const metrics = computeChartMetrics({ ...lineChart, width: 900, hasLastValueTags: false });
    assert.equal(metrics.margin.r, 8);
    assert.equal(metrics.showLastValueTags, false);
  });

  it("keeps a tall server top margin and ignores small ones", () => {
    assert.equal(computeChartMetrics({ ...lineChart, width: 900, baseTopMargin: 140 }).margin.t, 84);
    assert.equal(computeChartMetrics({ ...lineChart, width: 900, baseTopMargin: 12 }).margin.t, 30);
  });

  it("leaves horizontal bar heights to the figure on wide containers", () => {
    const metrics = computeChartMetrics({ ...lineChart, width: 900, isHorizontalBar: true, horizontalRows: 20 });
    assert.equal(metrics.height, 420);
  });

  it("drops the legend band when no legend is drawn", () => {
    assert.equal(computeChartMetrics({ ...lineChart, width: 900, hasLegend: false }).margin.t, 10);
  });
});

describe("narrow layout (460px)", () => {
  it("scales tall heights down and tightens the margins", () => {
    const metrics = computeChartMetrics({ ...lineChart, width: 460 });
    assert.equal(metrics.height, 331);
    assert.equal(metrics.showLastValueTags, true);
    assert.deepEqual(metrics.margin, { l: 4, r: 68, b: 28, t: 28, pad: 2 });
  });

  it("sizes horizontal bars by row count", () => {
    assert.equal(computeChartMetrics({ ...lineChart, width: 460, isHorizontalBar: true, horizontalRows: 6 }).height, 288);
    assert.equal(computeChartMetrics({ ...lineChart, width: 460, isHorizontalBar: true, horizontalRows: 1 }).height, 240);
  });

  it("never grows a chart the figure sized smaller", () => {
    assert.equal(computeChartMetrics({ ...lineChart, width: 460, baseHeight: 200 }).height, 200);
  });

  it("drops the right margin when there are no tags", () => {
    assert.equal(computeChartMetrics({ ...lineChart, width: 460, hasLastValueTags: false }).margin.r, 8);
  });

  it("never shrinks below the 240px floor", () => {
    assert.equal(computeChartMetrics({ ...lineChart, width: 320, baseHeight: 420 }).height, 240);
  });
});

describe("very narrow layout (375px)", () => {
  it("suppresses last-value tags so the plot keeps its width", () => {
    const metrics = computeChartMetrics({ ...lineChart, width: 375 });
    assert.equal(metrics.showLastValueTags, false);
    assert.equal(metrics.height, 270);
    assert.deepEqual(metrics.margin, { l: 4, r: 8, b: 28, t: 28, pad: 2 });
  });

  it("caps horizontal bars at the row-based height", () => {
    const metrics = computeChartMetrics({ ...lineChart, width: 375, isHorizontalBar: true, horizontalRows: 3 });
    assert.equal(metrics.height, 240);
    assert.equal(metrics.margin.r, 8);
  });

  it("treats 419px as very narrow and 420px as narrow", () => {
    assert.equal(computeChartMetrics({ ...lineChart, width: 419 }).showLastValueTags, false);
    assert.equal(computeChartMetrics({ ...lineChart, width: 420 }).showLastValueTags, true);
  });
});

describe("missing measurements", () => {
  it("falls back to desktop metrics before the container is measured", () => {
    const metrics = computeChartMetrics({ ...lineChart, width: 0 });
    assert.equal(metrics.height, 420);
    assert.equal(metrics.showLastValueTags, true);
    assert.deepEqual(metrics.margin, { l: 8, r: 68, b: 36, t: 30, pad: 2 });
    assert.deepEqual(computeChartMetrics({ ...lineChart, width: Number.NaN }).margin, metrics.margin);
  });

  it("returns no height when the figure never fixed one", () => {
    assert.equal(computeChartMetrics({ ...lineChart, width: 375, baseHeight: undefined }).height, undefined);
    assert.equal(computeChartMetrics({ ...lineChart, width: 900, baseHeight: undefined }).height, undefined);
  });

  it("bands widths at the responsive thresholds", () => {
    assert.equal(chartBand(0), 2);
    assert.equal(chartBand(375), 0);
    assert.equal(chartBand(419), 0);
    assert.equal(chartBand(420), 1);
    assert.equal(chartBand(519), 1);
    assert.equal(chartBand(520), 2);
    assert.equal(chartBand(2560), 2);
  });
});
