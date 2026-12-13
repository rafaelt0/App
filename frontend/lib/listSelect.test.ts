import assert from "node:assert/strict";
import test from "node:test";
import { jumpByLetter, moveIndex } from "./listSelect.ts";

test("moveIndex steps and clamps without wrapping", () => {
  assert.equal(moveIndex(2, "ArrowDown", 5), 3);
  assert.equal(moveIndex(2, "ArrowUp", 5), 1);
  assert.equal(moveIndex(4, "ArrowDown", 5), 4);
  assert.equal(moveIndex(0, "ArrowUp", 5), 0);
  assert.equal(moveIndex(2, "Home", 5), 0);
  assert.equal(moveIndex(2, "End", 5), 4);
});

test("moveIndex ignores other keys and empty lists", () => {
  assert.equal(moveIndex(2, "x", 5), 2);
  assert.equal(moveIndex(0, "ArrowDown", 0), 0);
});

const labels = ["Todos os setores", "Água e Saneamento", "Bancos", "Energia Elétrica", "Alimentos", "Álcool"];

test("jumpByLetter matches the first letter ignoring accents and case", () => {
  assert.equal(jumpByLetter(labels, 0, "a"), 1);
  assert.equal(jumpByLetter(labels, 0, "A"), 1);
  assert.equal(jumpByLetter(labels, 3, "b"), 2);
});

test("jumpByLetter moves to the next match after the current and wraps", () => {
  assert.equal(jumpByLetter(labels, 1, "a"), 4);
  assert.equal(jumpByLetter(labels, 4, "a"), 5);
  assert.equal(jumpByLetter(labels, 5, "a"), 1);
});

test("jumpByLetter returns the current index when nothing matches", () => {
  assert.equal(jumpByLetter(labels, 2, "z"), 2);
});
