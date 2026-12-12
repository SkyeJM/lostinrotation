import { describe, expect, it } from "vitest";
import { predictionsOf, rowsOf, segmentsOf, tokensOf, type PassageFile } from "./data";
import { interval, nats, percent, visible } from "./format";
import { formatHash, parseHash } from "./route";
import { KL_EDGES, klBin, klBinLabels, niceTicks } from "./scale";

const FILE: PassageFile = {
  schema: 1,
  class: "toy",
  conditions: ["native", "global"],
  token_classes: ["word", "symbol"],
  available: 1,
  strings: ["", " b", "c", "!", "x"],
  passages: [
    {
      doc_id: "toy-0",
      text: "a bc! z",
      credit: { label: "Toy", source: "toy/source", row: 3, licence: "CC0 1.0" },
      directions: {
        A2B: {
          pos: [1, 2, 3],
          start: [1, 2, 4],
          end: [3, 4, 5],
          token_class: [0, 0, 1],
          freq_bin: [5, 0, 2],
          exact: [1, 0, 1],
          word_start: [1, 0, 0],
          target: [2, 3, 0],
          loss: { native: [0.5, 1, 2], global: [1.5, 3, 2] },
          kl: { native: [0, 0, 0], global: [0.25, 9, 0.05] },
          top: { native: [2, 90, 3, 5, 4, 1, 3, 60, 2, 30, 4, 0, 0, 40, 4, 30, 2, 20], global: [4, 50, 2, 25, 3, 10] },
        },
      },
    },
  ],
};

describe("the data contract", () => {
  it("turns a table into rows keyed by column", () => {
    expect(rowsOf({ columns: ["class", "nats"], rows: [["web", 1.5], ["code", null]] })).toEqual([
      { class: "web", nats: 1.5 },
      { class: "code", nats: null },
    ]);
  });

  it("reads a token's text from its character span", () => {
    const tokens = tokensOf(FILE, FILE.passages[0], "A2B");
    expect(tokens.map((token) => token.text)).toEqual([" b", "bc", "!"]);
    expect(tokens.map((token) => token.target)).toEqual(["c", "!", ""]);
    expect(tokens.map((token) => token.exact)).toEqual([true, false, true]);
    expect(tokens[2].tokenClass).toBe("symbol");
    expect(tokensOf(FILE, FILE.passages[0], "B2A")).toEqual([]);
  });

  it("reads the three predictions of one token under one condition", () => {
    const columns = FILE.passages[0].directions.A2B;
    expect(predictionsOf(FILE, columns, "native", 1)).toEqual([
      { text: "!", percent: 60 },
      { text: "c", percent: 30 },
      { text: "x", percent: 0 },
    ]);
    expect(predictionsOf(FILE, columns, "global", 0)).toHaveLength(3);
    expect(predictionsOf(FILE, columns, "global", 1)).toEqual([]);
    expect(predictionsOf(FILE, columns, "missing", 0)).toEqual([]);
  });

  it("covers the whole passage once, with unscored text kept apart", () => {
    const passage = FILE.passages[0];
    const segments = segmentsOf(passage.text, tokensOf(FILE, passage, "A2B"));
    expect(segments.map((segment) => segment.text).join("")).toBe(passage.text);
    expect(segments).toEqual([
      { text: "a", token: null },
      { text: " b", token: 0 },
      { text: "c", token: 1 },
      { text: "!", token: 2 },
      { text: " z", token: null },
    ]);
  });
});

describe("the colour scale", () => {
  it("puts a value in the step whose lower edge it has reached", () => {
    expect(klBin(0)).toBe(0);
    expect(klBin(0.0999)).toBe(0);
    KL_EDGES.forEach((edge, k) => expect(klBin(edge)).toBe(k + 1));
    expect(klBin(100)).toBe(KL_EDGES.length);
  });

  it("names every step", () => {
    const labels = klBinLabels();
    expect(labels).toHaveLength(KL_EDGES.length + 1);
    expect(labels[0]).toBe("under 0.1");
    expect(labels.at(-1)).toBe("8 or more");
  });

  it("makes round ticks inside the range", () => {
    expect(niceTicks(0, 3.77)).toEqual([0, 1, 2, 3]);
    expect(niceTicks(-0.2, 0.9)).toEqual([0, 0.25, 0.5, 0.75]);
    expect(niceTicks(1, 1)).toEqual([1]);
  });
});

describe("formatting", () => {
  it("never prints a negative zero", () => {
    expect(nats(-0.001)).toBe("0.00");
    expect(percent(-0.0004, 1)).toBe("0.0%");
    expect(nats(-0.012, 3)).toBe("-0.012");
  });

  it("says when a number is missing", () => {
    expect(nats(Number.NaN)).toBe("n/a");
    expect(nats(null)).toBe("n/a");
    expect(percent(undefined)).toBe("n/a");
    expect(interval(0.1, 0.25)).toBe("0.10 to 0.25");
  });

  it("makes whitespace visible", () => {
    expect(visible(" the")).toBe("␣the");
    expect(visible("\n\n")).toBe("↵↵");
    expect(visible("")).toBe("∅");
  });
});

describe("routes", () => {
  it("round-trips a view and its settings through the address", () => {
    const route = parseHash("#/passage?class=math&p=2&c=flex");
    expect(route).toEqual({ view: "passage", params: { class: "math", p: "2", c: "flex" } });
    expect(parseHash(formatHash(route))).toEqual(route);
  });

  it("opens the ledger for an address it does not know", () => {
    expect(parseHash("").view).toBe("ledger");
    expect(parseHash("#/nowhere?d=B2A")).toEqual({ view: "ledger", params: { d: "B2A" } });
  });
});
