import assert from "node:assert/strict";
import test from "node:test";
import { logoLayout } from "./heatmapLayout.ts";

test("large blocks stack a logo scaled to the block and clamped to 16..24", () => {
  assert.deepEqual(logoLayout(64, 70, 5, 12), { size: 18, placement: "stack" });
  assert.deepEqual(logoLayout(400, 300, 5, 22), { size: 24, placement: "stack" });
});

test("blocks too short for a stack fall back to an inline logo when the ticker fits", () => {
  assert.deepEqual(logoLayout(120, 56, 5, 14), { size: 14, placement: "inline" });
});

test("medium blocks get an inline logo only when ticker, logo and padding fit", () => {
  assert.deepEqual(logoLayout(70, 35, 5, 11), { size: 14, placement: "inline" });
  assert.deepEqual(logoLayout(50, 32, 6, 11), { size: 0, placement: "none" });
});

test("small blocks never show a logo", () => {
  assert.deepEqual(logoLayout(40, 40, 4, 11), { size: 0, placement: "none" });
  assert.deepEqual(logoLayout(100, 20, 4, 11), { size: 0, placement: "none" });
});
