export function moveIndex(current: number, key: string, count: number): number {
  if (count <= 0) return current;
  const last = count - 1;
  if (key === "ArrowDown") return Math.min(current + 1, last);
  if (key === "ArrowUp") return Math.max(current - 1, 0);
  if (key === "Home") return 0;
  if (key === "End") return last;
  return current;
}

const initial = (text: string) => text.normalize("NFD").replace(/\p{M}/gu, "").charAt(0).toLocaleLowerCase("pt-BR");

/** Next option after `current` (wrapping) whose label starts with `char`, ignoring accents and case. */
export function jumpByLetter(labels: string[], current: number, char: string): number {
  const wanted = initial(char);
  for (let step = 1; step <= labels.length; step++) {
    const index = (current + step) % labels.length;
    if (initial(labels[index]) === wanted) return index;
  }
  return current;
}
