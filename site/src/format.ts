export function nats(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "n/a";
  const text = value.toFixed(digits);
  return Number(text) === 0 ? text.replace("-", "") : text;
}

export function percent(share: number | null | undefined, digits = 0): string {
  if (share === null || share === undefined || !Number.isFinite(share)) return "n/a";
  const text = (100 * share).toFixed(digits);
  return `${Number(text) === 0 ? text.replace("-", "") : text}%`;
}

export function interval(lo: number, hi: number, digits = 2): string {
  return `${nats(lo, digits)} to ${nats(hi, digits)}`;
}

export function count(value: number): string {
  return value.toLocaleString("en-US");
}

/** A token's text with its whitespace made visible, for labels and tables. */
export function visible(text: string): string {
  if (text === "") return "∅";
  return text.replace(/ /g, "␣").replace(/\n/g, "↵").replace(/\t/g, "⇥").replace(/\r/g, "␍");
}

export const CONDITION_NOTES: Record<string, string> = {
  native: "the receiver's own states: the ceiling",
  mean: "the receiver's mean state at every position: the floor",
  tokonly: "the receiver's mean state for the current token: what token identity alone recovers",
  global: "one rotation fit on web text",
  pooled: "one rotation fit on every class",
  local: "a rotation fit on this class",
  flex: "a ridge regression fit on this class",
  randrot: "a random rotation in place of the fitted one: chance for a rotation",
  otherdoc: "the translation of the next document: the right map on the wrong content",
  selfmap: "the receiver's own states written back: it must reproduce native",
};

export const LEDGER_NOTES: Record<string, string> = {
  coverage: "recovered by showing the map this kind of content",
  curvature: "recovered only by a rotation of the class's own",
  shape: "recovered only by leaving rotations",
  residual: "not recovered by any map tested",
};
